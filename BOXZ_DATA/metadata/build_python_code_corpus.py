#!/usr/bin/env python3
"""Build a deterministic, text-only corpus from TheAlgorithms/Python source.

This script reads source files as text; it never imports or executes downloaded code.
It excludes test paths and test-named files. The original ZIP and upstream license
are preserved separately beside the derived corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ZIP = Path(__file__).resolve().parents[1] / "programming/python/training/thealgorithms-python/source.zip"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "programming/python/training/thealgorithms-python/python-code-corpus.txt"
UPSTREAM = "https://github.com/TheAlgorithms/Python"
REVISION = "9059f70e80e3be3c987b9e7c20d63f5053b0d440"
ARCHIVE_SHA256 = "0e4228ffd8887e7429b93d2905bbcb6b148e9783af750f566027f829e6d9c0d9"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    archive_bytes = args.zip.read_bytes()
    actual_archive_sha = sha256(archive_bytes)
    if actual_archive_sha != ARCHIVE_SHA256:
        raise SystemExit(f"Archive SHA-256 mismatch: {actual_archive_sha}")

    selected = []
    with zipfile.ZipFile(args.zip) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.endswith(".py"):
                continue
            path = Path(info.filename)
            parts = {p.lower() for p in path.parts}
            name = path.name.lower()
            if "tests" in parts or "test" in name or name.startswith("test_"):
                continue
            raw = zf.read(info)
            text = raw.decode("utf-8", errors="replace")
            rel = Path(*path.parts[1:]).as_posix()
            selected.append((rel, raw, text))

    selected.sort(key=lambda item: item[0])
    output_parts = []
    manifest_files = []
    for rel, raw, text in selected:
        # A visible boundary prevents the character model from joining files silently.
        output_parts.append(f"\n# --- source file: {rel} ---\n")
        output_parts.append(text)
        if not text.endswith("\n"):
            output_parts.append("\n")
        manifest_files.append({"path": rel, "bytes": len(raw), "sha256": sha256(raw)})

    corpus = "".join(output_parts).encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(corpus)
    manifest = {
        "dataset": "TheAlgorithms/Python",
        "upstream": UPSTREAM,
        "revision": REVISION,
        "archive": str(args.zip.name),
        "archive_bytes": len(archive_bytes),
        "archive_sha256": actual_archive_sha,
        "upstream_license": "MIT; original LICENSE.md preserved in this folder",
        "selection": "Python source files only; excluded every path component named tests and every filename containing 'test' (case-insensitive). No files imported or executed.",
        "records": len(selected),
        "source_bytes": sum(len(raw) for _, raw, _ in selected),
        "derived_corpus": args.output.name,
        "derived_bytes": len(corpus),
        "derived_sha256": sha256(corpus),
        "boundary_note": "Derived corpus inserts comment-style path markers between original files; it is for next-character training, not a verbatim replica. Original archive is preserved.",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": manifest_files,
    }
    manifest_path = args.output.with_name("python-code-corpus.manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Selected {len(selected)} files / {manifest['source_bytes']:,} source bytes")
    print(f"Corpus {len(corpus):,} bytes; sha256 {manifest['derived_sha256']}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
