#!/usr/bin/env python3
"""Inspect local JSON/JSONL(.gz), CSV, and TSV datasets without executing data.

Uses Python's standard library only. Writes a JSON summary to BOXZ_DATA/reports.
Parquet is reported as unsupported unless a separate safe reader is installed.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sqlite3
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = {".jsonl", ".json", ".csv", ".tsv", ".txt"}
RISK_PATTERNS = {
    "process_or_shell": re.compile(r"\b(subprocess|os\.system|Popen|shell=True)\b", re.I),
    "dynamic_execution": re.compile(r"\b(eval|exec|compile)\s*\(", re.I),
    "network_or_download": re.compile(r"\b(requests\.(get|post)|urlopen|socket|curl|wget)\b", re.I),
    "encoded_payload_hint": re.compile(r"\b(base64|powershell|certutil)\b", re.I),
}


def open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.name.endswith(".gz") else path.open("r", encoding="utf-8", errors="replace", newline="")


def rows_from_file(path: Path):
    suffix = ".jsonl" if path.name.endswith(".jsonl.gz") else path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        with open_text(path) as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    yield line_no, json.loads(line), None
                except json.JSONDecodeError as exc:
                    yield line_no, None, str(exc)
    elif suffix == ".json":
        with open_text(path) as f:
            try:
                payload = json.load(f)
            except json.JSONDecodeError as exc:
                yield 1, None, str(exc)
                return
        if isinstance(payload, list):
            for i, row in enumerate(payload, 1):
                yield i, row, None
        elif isinstance(payload, dict) and isinstance(payload.get("data"), list):
            for i, row in enumerate(payload["data"], 1):
                yield i, row, None
        else:
            yield 1, payload, None
    elif suffix == ".txt":
        with open_text(path) as f:
            yield 1, {"text": f.read()}, None
    elif suffix in {".csv", ".tsv"}:
        with open_text(path) as f:
            reader = csv.DictReader(f, delimiter="\t" if suffix == ".tsv" else ",")
            for row in reader:
                yield reader.line_num, row, None


def has_content(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict)):
        return any(has_content(v) for v in (value.values() if isinstance(value, dict) else value))
    return True


def dataset_key(rel: Path):
    return rel.parent.as_posix() if rel.parent.as_posix() != "." else rel.stem


def split_name(rel: Path):
    parts = {p.lower() for p in rel.parts}
    if parts & {"evaluation", "eval", "test", "validation", "valid"}:
        return "evaluation"
    if parts & {"training", "train"}:
        return "training"
    return "unspecified"


def language_of(row, dataset_id=""):
    if "humaneval" in dataset_id.lower() or "/python/" in f"/{dataset_id.lower()}/":
        return "python"
    if not isinstance(row, dict):
        return "unspecified"
    for key in ("language", "lang", "programming_language", "locale"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return "unspecified"


def schema_issues(dataset_id, row):
    issues = []
    if dataset_id.lower().endswith("humaneval") or "humaneval" in dataset_id.lower():
        if isinstance(row, dict):
            required = {"task_id", "prompt", "canonical_solution", "test", "entry_point"}
            missing = sorted(required - row.keys())
            if missing:
                issues.append("missing required fields: " + ", ".join(missing))
        else:
            issues.append("expected an object record")
    if isinstance(row, dict) and "messages" in row:
        messages = row["messages"]
        if not isinstance(messages, list):
            issues.append("messages is not a list")
        else:
            for i, message in enumerate(messages):
                if not isinstance(message, dict) or not (message.get("role") or message.get("from")):
                    issues.append(f"messages[{i}] missing role/from")
                    break
                if not (message.get("content") or message.get("text") or message.get("value")):
                    issues.append(f"messages[{i}] missing text/content/value")
                    break
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=ROOT, help="dataset file or directory (default: BOXZ_DATA)")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "inspection_report.json")
    args = parser.parse_args()
    target = args.path.resolve()
    files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
    files = [p for p in files if p.suffix.lower() in SUPPORTED or p.name.endswith(".jsonl.gz") or p.suffix.lower() == ".parquet"]
    if target.is_dir():
        files = [p for p in files if not ({part.lower() for part in p.relative_to(target).parts} & {"metadata", "reports"}) and p.name.lower() not in {"metadata.json"} and not p.name.lower().endswith(".manifest.json")]

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(target),
        "note": "Inspection only: no dataset code was executed. Risk matches are heuristic flags, not malware verdicts.",
        "files": [],
        "totals": {"files": 0, "bytes": 0, "records": 0, "malformed_records": 0, "empty_records": 0, "duplicate_records": 0, "evaluation_train_exact_leaks": 0},
    }
    with tempfile.TemporaryDirectory(prefix="boxz-dataset-audit-") as tmp:
        db = sqlite3.connect(str(Path(tmp) / "seen.sqlite"))
        db.execute("CREATE TABLE seen(dataset TEXT, digest TEXT, split TEXT, PRIMARY KEY(dataset,digest))")
        db.execute("CREATE TABLE seen_global(digest TEXT PRIMARY KEY, split TEXT)")
        for path in files:
            try:
                rel = path.resolve().relative_to(ROOT.resolve())
            except ValueError:
                rel = Path(path.name)
            item = {
                "path": str(rel), "bytes": path.stat().st_size,
                "format": "parquet" if path.suffix.lower() == ".parquet" else ("jsonl.gz" if path.name.endswith(".jsonl.gz") else path.suffix.lower().lstrip(".")),
                "dataset": dataset_key(rel), "split": split_name(rel), "records": 0,
                "malformed_records": 0, "empty_records": 0, "exact_duplicate_records": 0,
                "missing_or_invalid_fields": 0, "language_counts": {}, "field_counts": {},
                "risk_indicator_counts": {}, "sample_errors": [], "status": "ok",
            }
            if path.suffix.lower() == ".parquet":
                item["status"] = "not inspected: install a trusted parquet reader to inspect this format"
                result["files"].append(item)
                result["totals"]["files"] += 1
                result["totals"]["bytes"] += item["bytes"]
                continue
            languages, fields, risk_counts = Counter(), Counter(), Counter()
            try:
                for line_no, row, error in rows_from_file(path):
                    if error:
                        item["malformed_records"] += 1
                        if len(item["sample_errors"]) < 20:
                            item["sample_errors"].append({"line_or_row": line_no, "error": error})
                        continue
                    item["records"] += 1
                    if not has_content(row):
                        item["empty_records"] += 1
                    languages[language_of(row, item["dataset"])] += 1
                    if isinstance(row, dict):
                        fields.update(row.keys())
                    issues = schema_issues(item["dataset"], row)
                    if issues:
                        item["missing_or_invalid_fields"] += 1
                        if len(item["sample_errors"]) < 20:
                            item["sample_errors"].append({"line_or_row": line_no, "error": "; ".join(issues)})
                    serialized = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
                    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
                    global_cursor = db.execute("SELECT split FROM seen_global WHERE digest=?", (digest,))
                    global_previous = global_cursor.fetchone()
                    if global_previous and {global_previous[0], item["split"]} == {"training", "evaluation"}:
                        result["totals"]["evaluation_train_exact_leaks"] += 1
                    db.execute("INSERT OR IGNORE INTO seen_global VALUES(?,?)", (digest, item["split"]))
                    cursor = db.execute("SELECT split FROM seen WHERE dataset=? AND digest=?", (item["dataset"], digest))
                    previous = cursor.fetchone()
                    if previous:
                        item["exact_duplicate_records"] += 1
                    else:
                        db.execute("INSERT INTO seen VALUES(?,?,?)", (item["dataset"], digest, item["split"]))
                    if isinstance(row, dict):
                        text = "\n".join(v for v in row.values() if isinstance(v, str))
                    elif isinstance(row, str):
                        text = row
                    else:
                        text = ""
                    for label, pattern in RISK_PATTERNS.items():
                        risk_counts[label] += len(pattern.findall(text))
            except (OSError, UnicodeError, csv.Error) as exc:
                item["status"] = f"read error: {exc}"
            item["language_counts"] = dict(languages.most_common())
            item["field_counts"] = dict(fields.most_common())
            item["risk_indicator_counts"] = dict(risk_counts)
            result["files"].append(item)
            for key in ("files", "bytes", "records", "malformed_records", "empty_records", "duplicate_records"):
                item_key = {"files":"files", "bytes":"bytes", "records":"records", "malformed_records":"malformed_records", "empty_records":"empty_records", "duplicate_records":"exact_duplicate_records"}[key]
                result["totals"][key] += 1 if key == "files" else item[item_key]
        db.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Inspected {result['totals']['files']} files: {result['totals']['records']} records, {result['totals']['malformed_records']} malformed, {result['totals']['duplicate_records']} exact duplicates.")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
