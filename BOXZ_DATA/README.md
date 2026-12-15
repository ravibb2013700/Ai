# BOXZ_DATA

Dataset research/collection workspace. Original downloaded files and their upstream notices are preserved; no normalization has been applied to source data.

## Layout

- `conversations/`, `language_understanding/`, `instruction_following/`: candidate locations for cleared conversational/SFT corpora.
- `programming/{python,javascript,html_css,cpp,java,sql}/`: code corpora, grouped by language.
- `coding_agents/`, `debugging/`, `reasoning/`, `tool_usage/`: candidate locations for task/trajectory data.
- `evaluation/humaneval/`: the only dataset collected in this pass. It is an evaluation set, not training data.
- `metadata/`: dataset inspection script and catalog.
- `reports/`: generated quality-control output and the research report.

Only HumanEval is downloaded. Other candidates are documented but not copied because of unresolved source-specific licensing, gated or very large access, evaluation-only status, or lack of a permitted/verified download source in this pass. The `BOXZ_DATASET_RESEARCH_REPORT.md` records the reasons and links.

## Inspect local data

The inspection tool uses Python's standard library. It parses JSON/JSONL (including gzip), CSV, and TSV; reports counts, malformed/empty rows, exact duplicates, field/language distributions, train/eval exact-match overlap, and heuristic risk indicators. It never executes code. Parquet is recognized but skipped unless a separate reader is installed.

```bash
python BOXZ_DATA/metadata/inspect_datasets.py
```

The report is written to `BOXZ_DATA/reports/inspection_report.json`. Risk indicators are only lexical heuristics and need human review. Do not run dataset-provided code or benchmark solutions directly on a host machine.
