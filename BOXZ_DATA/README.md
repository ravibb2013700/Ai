# BOXZ_DATA

Dataset research/collection workspace. Original downloaded files and their upstream notices are preserved; no normalization has been applied to source data.

## Layout

- `conversations/`, `language_understanding/`, `instruction_following/`: candidate locations for cleared conversational/SFT corpora.
- `programming/{python,javascript,html_css,cpp,java,sql}/`: code corpora, grouped by language. The Python training folder contains the original TheAlgorithms/Python ZIP, MIT license, filtered derived corpus and source-hash manifest.
- `coding_agents/`, `debugging/`, `reasoning/`, `tool_usage/`: candidate locations for task/trajectory data.
- `programming/python/training/thealgorithms-python/`: a small MIT-licensed, code-only training experiment corpus. It is not instruction/SFT data.
- `evaluation/humaneval/`: HumanEval, kept strictly separate as evaluation data, never training data.
- `metadata/`: dataset inspection script and catalog.
- `reports/`: generated quality-control output and the research report.

Two small datasets were collected: the MIT-licensed TheAlgorithms/Python source for an explicitly limited code-only experiment, and MIT-licensed HumanEval kept exclusively for evaluation. Other candidates are documented but not copied because of unresolved source-specific licensing, gated or very large access, evaluation-only status, or lack of a permitted/verified download source in this pass. The `BOXZ_DATASET_RESEARCH_REPORT.md` records the reasons and links.

## Inspect local data

The inspection tool uses Python's standard library. It parses JSON/JSONL (including gzip), CSV, TSV, and UTF-8 text; reports counts, malformed/empty rows, exact duplicates, field/language distributions, cross-split exact-record overlap, and heuristic risk indicators. It never executes code. Parquet is recognized but skipped unless a separate reader is installed.

```bash
python BOXZ_DATA/metadata/inspect_datasets.py
```

The report is written to `BOXZ_DATA/reports/inspection_report.json`. Risk indicators are only lexical heuristics and need human review. Do not run dataset-provided code or benchmark solutions directly on a host machine.
