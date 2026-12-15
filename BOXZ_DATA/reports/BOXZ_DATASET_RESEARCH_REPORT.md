# BOXZ AI Dataset Research Report

**Research date:** 2026-12-15 (UTC)  
**Scope:** Publicly documented text, code, instruction, agent, debugging and evaluation datasets.  
**Collection status:** Two small datasets were collected and verified: a filtered MIT-licensed Python code corpus for a limited training experiment, plus a separate MIT-licensed HumanEval evaluation set. No bulk or multi-GB dataset was downloaded.

> **Rights note:** This is a technical screening, not legal advice. A dataset's repository license may cover its code but not the underlying examples. Before commercial training or redistribution, verify dataset-specific terms, source-content licenses, attribution/share-alike duties, opt-out/removal rules, and the laws relevant to BOXZ's intended use.

## Executive summary

The best practical starting mix is **a rights-cleared slice of Super-NaturalInstructions for broad instruction/task coverage**, **OASST1 for human-written multi-turn conversation**, **Dolly-15k for a small clearly licensed human-written instruction set**, and **a repository-license-filtered CodeSearchNet subset for docstring/code alignment**. These are complementary, not interchangeable: none alone teaches robust project-level coding-agent behavior.

For code agents, keep **SWE-bench and HumanEval/MBPP in evaluation only**. Their public fixes/solutions are leakage risks; benchmark data rights are not the same thing as the harness license. For actual agent trajectories, prefer collecting opt-in BOXZ tasks in repositories whose licenses are known, recording user request, repo state, patch, tests and tool observations, then review/redact them before training. Do not train on hidden chain-of-thought; store concise plans and observable actions/results instead.

**Do not bulk-download The Stack v2.** The official card reports 67.5 TB full and 32.1 TB deduplicated, requires a Software Heritage/Inria bulk-access agreement, and says source-file licenses must be honored. **Do not use Magicoder, Glaive Function Calling v2, OpenHermes, or ToolBench for commercial training without resolving the licensing/provenance caveats** documented below.

### Ranked recommendations

| Rank | Dataset | Fit for BOXZ | Decision |
|---:|---|---|---|
| 1 | Super-NaturalInstructions | Broad natural-language task definitions, demonstrations, multilinguality | High-value SFT candidate after per-task source-license allowlisting |
| 2 | OASST1 | Human-written multi-turn conversation, ranked alternatives and moderation labels | Recommended conversation SFT/preference candidate; inspect/filter language and safety labels |
| 3 | Dolly-15k | Human-written, explicit instruction-following categories | Best small, manageable SFT seed here; preserve CC BY-SA attribution/share-alike obligations |
| 4 | CodeSearchNet | Natural-language descriptions paired with functions; six languages and repository splits | Useful retrieval/code-text pretraining after per-file license filtering; not an agent dataset |
| 5 | TheAlgorithms/Python filtered source corpus | Small permissively licensed Python-only source corpus | Collected for a toy next-character code experiment; not SFT |
| 6 | BOXZ-owned repository tasks | Real project edits, tests and tool workflows under known permissions | Build this as the primary coding-agent trajectory source; maintain provenance and redaction |
| — | HumanEval, MBPP, SWE-bench, AgentBench | Objective coding/agent evaluation | Evaluation only; prevent train/eval contamination |

## Research method and selection policy

I checked official dataset cards/repositories, papers where useful, published row counts, schemas, repository/source licenses, and documented limitations. Where a data card had no explicit license, or a collection combined heterogeneous sources, I marked commercial use **unclear** rather than assuming permission. I did not execute any downloaded code. I did not download large datasets, gated corpora, data with unclear terms, or content served from sources not collected in this pass.

The machine-readable, field-by-field inventory is [`metadata/dataset_catalog.json`](../metadata/dataset_catalog.json). It records official URLs, approximate counts/sizes, formats, language coverage, license/commercial-use status, pros/cons, recommendation and collection decision for every dataset below.

## Dataset assessments

### A. Conversation, language understanding and instruction following

#### 1. OpenAssistant Conversations (OASST1) — recommended candidate

- **Official source:** [Hugging Face dataset card](https://huggingface.co/datasets/OpenAssistant/oasst1); [project repository](https://github.com/LAION-AI/Open-Assistant). The card describes a human-created message-tree dataset with parent links, roles, labels and quality rankings. The full release reports 161,443 messages in 66,497 trees and 35 languages; the current ready-for-export table shows 88,838 rows (84,437 train / 4,401 validation). [1](https://huggingface.co/datasets/OpenAssistant/oasst1) [2](https://huggingface.co/datasets/OpenAssistant/oasst1/blob/main/README.md)
- **Format/size:** JSONL tree/message exports and a Parquet view. A reliable total download size was not established from the official page inspected.
- **License:** Dataset card reports Apache-2.0. The card's license is the relevant data license; preserve notices and re-check the exact revision.
- **Use:** SFT, response ranking/preference research, multilingual conversation. Preserve tree IDs and use the upstream train/validation split; do not flatten away context or preference labels without recording the transformation.
- **Quality/limits:** Human-generated/annotated and genuinely multi-turn. Still crowd-sourced, uneven by language, and not a guaranteed factual ground-truth corpus. Apply its safety, PII and quality labels deliberately.
- **Collection:** Not downloaded in this pass; documented as a preferred candidate.

#### 2. Databricks Dolly-15k — recommended small SFT candidate

- **Official source:** [Hugging Face dataset](https://huggingface.co/datasets/databricks/databricks-dolly-15k); [official GitHub project](https://github.com/databrickslabs/dolly). The official card reports 15,011 records and 13.1 MB, English, in JSON/CSV; prompts cover brainstorming, classification, QA, generation, extraction and summarization. [1](https://huggingface.co/datasets/databricks/databricks-dolly-15k) [3](https://github.com/databrickslabs/dolly/tree/master/data)
- **License/commercial use:** CC BY-SA 3.0 Unported. The card expressly allows academic or commercial use under that license; attribution and share-alike obligations still matter. Some examples incorporate Wikipedia context under the same license.
- **Use:** A manageable instruction-following SFT seed/baseline, not a large pretraining corpus.
- **Quality/limits:** Employee-authored and non-synthetic according to the project, but English-only, mainly single-turn, potentially dated, and subject to annotator/Wikipedia biases. Review its contexts and citations.
- **Collection:** Not downloaded. The project's current data README directs users to the Hub-hosted dataset rather than storing the data in GitHub.

#### 3. Super-NaturalInstructions — high-value, license-filtered candidate

- **Official source:** [AllenAI repository](https://github.com/allenai/natural-instructions); [paper](https://arxiv.org/abs/2204.07705). The paper reports 1,616 tasks, about 5 million instances, 76 task types and 55 languages, with definitions and positive/negative demonstrations. [1](https://github.com/allenai/natural-instructions) [2](https://arxiv.org/html/2204.07705v3)
- **Format/size:** JSON task files; total size depends on the selected tasks and is not represented by one stable figure in the inspected repository.
- **License/commercial use:** Repository code/metadata is Apache-2.0, **but task instances retain the source dataset's license** and the repository exposes an `Instance License` field. Apache-2.0 does not clear every example. [1](https://github.com/allenai/natural-instructions)
- **Use:** Instruction tuning and held-out-task generalization tests, after building an explicit source-license allowlist and keeping task-level evaluation tasks out of training.
- **Quality/limits:** Expert-written task instructions and broad task/language coverage; not naturally multi-turn chat, and its heterogeneous sources/templates can cause repeated phrasing.
- **Collection:** Not downloaded; only use an audited subset.

#### 4. Google FLAN / FLAN Collection — recipe, not blanket-cleared corpus

- **Official source:** [Google Research repository](https://github.com/google-research/FLAN); [paper](https://arxiv.org/abs/2301.13688). The repository provides original FLAN and FLAN Collection task/mixture code. [2](https://github.com/google-research/FLAN)
- **Format/size/languages:** SeqIO mixtures or generated text-to-text tasks; exact counts, storage and languages depend on the chosen mixture.
- **License/commercial use:** The recipe code is Apache-2.0; source tasks retain their own terms. Do not assume the entire mixture is Apache-2.0.
- **Use:** Selectively create instruction-tuning mixes after task-level rights and evaluation decontamination checks.
- **Limits/collection:** Broad and established, but templating may create artifacts/repetition, and one single data file/license cannot be asserted. No bulk download.

### B. Programming and code understanding

#### 5. CodeSearchNet — useful after per-file license filtering

- **Official source:** [GitHub repository](https://github.com/github/CodeSearchNet); [dataset card](https://huggingface.co/datasets/code_search_net). The official README describes about 2 million comment/function pairs in Python, JavaScript, Ruby, Go, Java and PHP, with repository-separated train/validation/test splits. The documented per-language downloads total about 3.5 GB compressed. [1](https://github.com/github/CodeSearchNet) [2](https://huggingface.co/datasets/code_search_net/blob/main/README.md)
- **Format:** Per-language compressed archives with structured records for repository/path/function/docstring/language/split; licensing metadata is supplied alongside the data.
- **License/commercial use:** The repo/harness is MIT, but each code example is governed by its originating repository's license; this is not blanket MIT data. Preserve attribution/provenance and filter by allowed SPDX terms.
- **Use:** Docstring-to-function learning, code retrieval and retrieval-augmented reference indices; source code pretraining only after filtering and deduplication.
- **Limits:** Old, may contain repeated/stale patterns, six-language scope, and does not encode project-level issue-to-patch/tool workflows.
- **Collection:** Not downloaded due multi-GB size and the need for per-example license auditing.

#### Additional collected code corpus: TheAlgorithms/Python

- **Official source:** [TheAlgorithms/Python GitHub repository](https://github.com/TheAlgorithms/Python). Its repository page declares MIT. The archived revision is `9059f70e80e3be3c987b9e7c20d63f5053b0d440`; the source ZIP is 9,100,504 bytes and is preserved with `LICENSE.md`. [1](https://github.com/TheAlgorithms/Python)
- **Selection:** 1,566 non-test `.py` source files from 1,608 Python files, 4,504,774 original source bytes. Test paths and filenames containing “test” were excluded; each retained path and SHA-256 is recorded in `BOXZ_DATA/programming/python/training/thealgorithms-python/python-code-corpus.manifest.json`.
- **Derived format:** UTF-8 text corpus (4,596,411 bytes) with file-boundary comments for the existing character-RNN trainer. The unchanged source ZIP remains beside it; the derived concatenation is documented as a training representation, not an exact copy.
- **License/commercial use:** MIT, with upstream notice preserved. Retain the notice with any redistribution.
- **Use/quality:** Code-only next-character training experiment. It contains algorithm implementations, not user instructions, assistant responses, project issues or agent tool traces. Source quality is mixed across a community contribution repo; no code was executed or unit-tested during collection.
- **Decision:** Downloaded as a small, license-clear Python corpus to test the existing NumPy toy model. This is not enough data or model capacity for reliable 100-line scripts.

#### 6. The Stack v2 — reject bulk download for this workspace

- **Official source:** [BigCode dataset card](https://huggingface.co/datasets/bigcode/the-stack-v2). The current card describes 3B+ files across 658 languages; its full corpus is 67.5 TB, deduplicated corpus 32.1 TB, and full train-scale estimate about 900B tokens. It says data access requires accepting terms, bulk content download requires an agreement with Software Heritage/Inria, and source licenses must be honored. [1](https://huggingface.co/datasets/bigcode/the-stack-v2) [2](https://huggingface.co/datasets/bigcode/the-stack-v2/blob/main/README.md)
- **Format:** Parquet metadata/SWHIDs; file contents must be fetched separately from Software Heritage. Variants include deduplicated, full-ID and 17-language smol-ID subsets.
- **License/commercial use:** Mixed per-source licensing, not one dataset license. License detection/provenance is provided but may be imperfect; removal requests and SWH training principles matter.
- **Use/limits:** Potential pretraining at institutional scale with a data-governance program; it is not an appropriate download for BOXZ's present small collection. No files downloaded.

#### 7. Magicoder OSS-Instruct-75K — hold for rights clarification

- **Official sources:** [project](https://github.com/ise-uiuc/magicoder); [dataset](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K). The card shows about 75.2K JSON rows with `lang`, `seed`, `problem`, `solution` and provenance/index fields; nine language labels are indicated. [1](https://github.com/ise-uiuc/magicoder) [2](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K)
- **License/commercial use:** The accessed dataset card did not show an explicit data license. The project's MIT license covers project code, not automatically the dataset; the seed code and generated outputs need separate terms/provenance review.
- **Use/quality:** Promising code-instruction SFT shape with language/source labels, but synthetic solutions can be wrong and source-code obligations carry through.
- **Decision:** Do not ingest until dataset and source-code rights are explicit.

#### 8. Magicoder Evol-Instruct-110K — hold for rights clarification

- **Official sources:** [project](https://github.com/ise-uiuc/magicoder); [dataset](https://huggingface.co/datasets/ise-uiuc/Magicoder-Evol-Instruct-110K). The card shows about 111K JSON instruction/response rows. [1](https://github.com/ise-uiuc/magicoder) [2](https://huggingface.co/datasets/ise-uiuc/Magicoder-Evol-Instruct-110K)
- **License/commercial use:** No explicit dataset license appeared on the page inspected. It is derived from another Evol-Instruct dataset, so upstream licensing/provenance must be resolved.
- **Quality/limits:** Direct instruction/response and code-edit examples, but synthetic/noisy outputs are visible in the preview; no reliable language distribution or download size was established.
- **Decision:** No download or training use until rights are clarified.

### C. Agent/tool use and real software engineering

#### 9. SWE-bench / SWE-bench Verified — evaluation only

- **Official sources:** [SWE-bench repository](https://github.com/SWE-bench/SWE-bench); [Verified dataset card](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified). Full SWE-bench contains 2,294 issue/PR tasks from 12 Python repositories; Verified is a 500-task engineer-reviewed subset; Lite has 300. Tasks include issues, historical repository state, gold patches, test patches and evaluation metadata. [1](https://github.com/swe-bench/swe-bench) [2](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified)
- **License/commercial use:** The harness repository states MIT. That does **not** automatically license issue text, patches, tests, or repository snapshots; the dataset card did not establish one blanket license for all content. Audit source repository licenses/data terms before any training use.
- **Use:** Held-out coding-agent evaluation only; patch proposals and tests must run in an isolated container. Official setup documentation warns evaluation is resource intensive and recommends roughly 120 GB free storage for local setup. [1](https://github.com/swe-bench/SWE-bench)
- **Limits:** Python-centric, public solutions may contaminate training, tests can be incomplete/underspecified, and local evaluation requires Docker/resources.
- **Decision:** No download; use only as a separate evaluation project after rights/resource review.

#### 10. ToolBench / ToolLLM — research-only / rights ambiguity

- **Official source:** [OpenBMB repository](https://github.com/OpenBMB/ToolBench). Maintainers report 126,486 instances across 3,451 tools and 16,464 RapidAPI APIs, with single/multi-tool instructions and trajectory annotations. [1](https://github.com/OpenBMB/ToolBench)
- **Format/size:** JSON instruction/answer/solution-path data plus tool/API environment files; one aggregate download size was not stated in the README inspected.
- **License/commercial use:** Repository says Apache-2.0, but the same data section says the dataset is intended solely for research and educational purposes. API descriptions/results also depend on RapidAPI terms. Treat commercial permission as **unresolved/restricted** until the maintainer clarifies the apparent conflict.
- **Use/limits:** Potential research SFT/evaluation for function selection/arguments/results, but generated with ChatGPT, may be stale or API-specific, and includes reasoning traces. Do not train internal hidden reasoning; retain only approved, observable action/tool/result/final-answer fields.
- **Decision:** No download for production training.

#### 11. Glaive Function Calling v2 — no license shown on inspected card

- **Official source:** [Hugging Face dataset card](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2). It lists 113K English JSON rows with system and serialized chat fields, including function calls and responses. [1](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2)
- **License/commercial use:** No explicit license was displayed in the card inspected. Do not infer permission from accessibility or format.
- **Use/limits:** Could be a tool-call schema experiment after rights review; much of the content is generated/simulated and may contain stale/fictitious API behavior. Preserve the original transcript and convert only in a derived copy.
- **Decision:** Hold; no download.

#### 12. AgentBench — evaluation reference, not one SFT corpus

- **Official source:** [THUDM repository](https://github.com/THUDM/AgentBench). Original benchmark spans OS interaction, database, knowledge graph, digital card game, lateral thinking, ALFWorld, WebShop and web browsing; current branch also documents function-calling tasks. [1](https://github.com/THUDM/AgentBench)
- **Format/size:** Multiple environment-specific task sets, containers, services and third-party data; there is no single comparable row count or bundle size in the main README.
- **License/commercial use:** The repository LICENSE is Apache-2.0, but bundled task environments and external datasets can have separate licenses; Apache-2.0 for the harness does not clear the full data bundle. No blanket commercial permission was established across all components. [2](https://github.com/THUDM/AgentBench/blob/main/LICENSE)
- **Use/limits:** Agent evaluation in isolated environments; setup is operationally heavy (Docker, services, and external task data). Not a ready-to-use general SFT dump.
- **Decision:** No download.

### D. Code-generation evaluation and excluded conversation mixture

#### 13. OpenAI HumanEval — downloaded, evaluation-only

- **Official source:** [repository](https://github.com/openai/human-eval), [data file](https://github.com/openai/human-eval/blob/master/data/HumanEval.jsonl.gz), [license](https://github.com/openai/human-eval/blob/master/LICENSE). It contains 164 hand-written Python function-completion tasks with prompt, canonical solution, tests and entry point. The official repository is MIT-licensed but deprecated/unmaintained and explicitly warns not to run generated code outside a robust sandbox. [1](https://github.com/openai/human-eval) [2](https://github.com/openai/human-eval/blob/master/LICENSE) [3](https://github.com/openai/human-eval/blob/master/data/HumanEval.jsonl.gz)
- **Collected files:** `BOXZ_DATA/evaluation/humaneval/HumanEval.jsonl.gz` (44,877 bytes), upstream `LICENSE`, upstream README and `metadata.json`. Downloaded from the official GitHub codeload archive at revision `b9453e8f1865df0a0057a1383767caa400acfbcf`.
- **Verification:** SHA-256 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`; 164 records, five expected fields per record, 0 malformed, 0 empty, 0 exact duplicates. Approximate decompressed record payload is 214,315 bytes.
- **Use/limits:** Keep only for Python code-generation evaluation, not SFT/training, because it is small and public/contamination-prone. The static inspector found one `eval(` lexical indicator in `HumanEval/160`'s reference solution; **no dataset code was executed**. This is a safety flag, not a malware verdict.

#### 14. MBPP — evaluation candidate

- **Official source:** [Google Research Datasets card](https://huggingface.co/datasets/google-research-datasets/mbpp); [paper](https://arxiv.org/abs/2108.07732). Card shows 974 full Python tasks and a 427-task sanitized version, each with natural-language task text, code and tests. [1](https://huggingface.co/datasets/google-research-datasets/mbpp) [2](https://huggingface.co/datasets/Muennighoff/mbpp)
- **License/commercial use:** Card identifies CC BY 4.0; preserve attribution and confirm exact mirror/version before reuse.
- **Use/limits:** Evaluation only; beginner-oriented, Python-only, small, and answers are public. Execute any solutions/tests only in a sandbox.
- **Decision:** Not downloaded; HumanEval is enough to verify the inspection pipeline in this pass.

#### 15. OpenHermes-2.5 — rejected pending source rights

- **Official source:** [Hugging Face dataset card](https://huggingface.co/datasets/teknium/OpenHermes-2.5). Card describes about 1M JSON ShareGPT-style records, mostly synthetic/compiled across multiple sources, with conversation/source/category metadata. [1](https://huggingface.co/datasets/teknium/OpenHermes-2.5)
- **License/commercial use:** No single explicit dataset license on the inspected card; a maintainer discussion says component datasets have differing licenses. [4](https://huggingface.co/datasets/teknium/OpenHermes-2.5/discussions/9)
- **Quality/limits:** Broad coverage and useful source labels, but synthetic/distilled, large, likely heterogeneous/duplicative, and not cleared by a single blanket license.
- **Decision:** Reject for now; no download.

## Downloaded collection and QC results

Two datasets were collected. **TheAlgorithms/Python** is stored under `BOXZ_DATA/programming/python/training/thealgorithms-python/` with its upstream MIT license, original source ZIP, filtered text corpus and per-file provenance manifest; this code-only corpus was used for the toy training run below. **OpenAI HumanEval** is stored under `BOXZ_DATA/evaluation/humaneval/` with its upstream license and README and remains strictly evaluation-only. No Hugging Face, S3, Google Drive, multi-terabyte, or gated data was copied. No downloaded code or benchmark tests were executed.

Run the inspector:

```bash
python BOXZ_DATA/metadata/inspect_datasets.py
```

Latest output is [`inspection_report.json`](inspection_report.json):

- Payload files inspected: 2 (HumanEval gzip JSONL and the filtered Python code text corpus)
- Records: 165 (164 HumanEval task rows plus one concatenated text-corpus document representing 1,566 source files)
- Malformed / empty: 0 / 0; exact duplicate records: 0
- Required HumanEval fields present: all 164 records
- Cross-split exact record matches: 0; code corpus is marked training and HumanEval evaluation
- Heuristic lexical indicators: HumanEval has one `eval(` match; the code corpus has 9 process/shell, 4 dynamic-execution, 16 network/download and 25 encoding-related matches. These are broad lexical flags and need manual review; **no downloaded source or generated code was executed**.

The inspector uses Python's standard library, handles JSON/JSONL (including gzip), CSV, TSV and UTF-8 text, reports language/field distributions, exact duplicates and cross-split record overlap, and performs only lexical risk checks. It never evaluates a dataset record. Parquet is reported but skipped unless a reader is installed. Heuristic risk matches can be false positives and do not constitute malware analysis.

## NumPy code-training experiment and actual result

A 5,000-step run was performed using only the filtered TheAlgorithms/Python corpus, with a 128-unit vanilla character RNN (68,683 trainable parameters, 203-character vocabulary, 96-character context). A fixed evaluation over 200 random windows measured **1.94 mean training loss** and **2.02 mean held-out loss**. The generated sample is 142 lines, but static `ast.parse` reported a syntax error at line 2 (`unexpected indent`). It is saved as `build-nanogpt-master/runs/python-code-sample.txt` so it cannot be mistaken for executable `.py` output. The separate checkpoint is `build-nanogpt-master/runs/numpy-python-code-rnn.npz`. The output was not executed. This run does **not** meet the requested “valid 100-line Python script” goal; it empirically confirms that more training on this tiny character model is not a substitute for an instruction-tuned code model.

## Directory layout created

```text
BOXZ_DATA/
├── conversations/
├── language_understanding/
├── instruction_following/
├── programming/
│   ├── python/
│   │   └── training/thealgorithms-python/  # MIT source archive, filtered corpus, manifest
│   ├── javascript/
│   ├── html_css/
│   ├── cpp/
│   ├── java/
│   └── sql/
├── coding_agents/
├── debugging/
├── reasoning/
├── tool_usage/
├── evaluation/
│   └── humaneval/   # raw upstream archive + LICENSE + README + provenance
├── metadata/        # inspector and dataset_catalog.json
└── reports/         # QC JSON and this report
```

## Storage estimate and collection decisions

- **Collected now:** TheAlgorithms/Python original ZIP (9,100,504 bytes), filtered corpus (4,596,411 bytes), per-file manifest and license; plus HumanEval's 44,877-byte compressed evaluation payload and small license/readme/metadata files. Total checked-in collection is about 14 MB, excluding report/code overhead. Decompressed HumanEval JSON records are about 214 KB.
- **Small candidate:** Dolly reports 13.1 MB, but requires preserving CC BY-SA attribution/share-alike requirements.
- **Medium candidate:** OASST1's row count is verified, but this pass did not establish a reliable total file size from its official card. Measure an exact pinned file before downloading.
- **Large candidate:** CodeSearchNet's documented per-language downloads total about 3.5 GB compressed; allow additional working space for archives, filtered outputs, indexes and deduplication. Start with a single language and a strict source-license allowlist.
- **Very large:** The Stack v2 is 67.5 TB full / 32.1 TB deduplicated. Do not fetch without formal access and a data governance/storage plan.
- **Agent evaluation:** SWE-bench's official harness documentation warns of roughly 120 GB free storage for local Docker setup. Do not download/build this automatically.
- **Unquantified mixtures:** Super-NaturalInstructions, FLAN, ToolBench, Magicoder and OpenHermes have source/subset-dependent file sizes or license scope. No bulk storage estimate should be treated as reliable until exact files/revisions are chosen.

## Datasets rejected or held, with reasons

| Dataset | Status | Reason |
|---|---|---|
| The Stack v2 | Rejected for this collection | 67.5 TB full; access agreement and per-file license duties |
| Magicoder OSS-Instruct-75K | Hold | Data license absent on accessed card; seed-code provenance obligations |
| Magicoder Evol-Instruct-110K | Hold | No explicit dataset license; inherited source terms not cleared |
| Glaive Function Calling v2 | Hold | No explicit license shown; synthetic/API behavior may be stale |
| ToolBench | Research-only / hold | Apache notice plus research-only statement; RapidAPI terms also apply |
| SWE-bench | Evaluation-only | Dataset rights differ from MIT harness; public gold patches contaminate training; Docker-heavy |
| HumanEval | Evaluation-only | Public test set and reference solutions; already segregated |
| MBPP | Evaluation-only | Public solutions/tests; Python beginner benchmark and leakage risk |
| AgentBench | Evaluation-only | Mixed environment/source terms and costly runtime; not a unified training dump |
| OpenHermes-2.5 | Rejected pending rights | One-million-row multi-source mixture with no single explicit license |
| FLAN Collection | Selective only | Recipe is Apache-2.0; source task licenses differ |
| CodeSearchNet | Hold for filtering | Per-repository licenses; multi-GB download and no blanket data license |
| Dolly-15k | Candidate, not rejected | Commercial use expressly stated but CC BY-SA duties need compliance plan |
| OASST1 | Candidate, not rejected | Apache-2.0 card; human multi-turn data still needs safety/quality filtering |
| Super-NaturalInstructions | Candidate, not rejected | High value, but each task's source license must be allowlisted |

## Recommended next steps

1. Decide whether BOXZ is research-only or commercial; this changes which corpora are usable.
2. Pin dataset revisions and store a manifest with source URL, retrieval time, per-file SHA-256, license, split and transformation history.
3. Build a strict allowlist: begin with Dolly under CC BY-SA compliance; use OASST1 under Apache-2.0 after checking its data card/revision; select only Super-NaturalInstructions tasks with an allowed `Instance License`.
4. For code, pilot one CodeSearchNet language and retain repository/license/commit provenance per example. Exclude files with unknown, non-permissive, or incompatible terms. Keep train/validation/test repository-separated.
5. Keep HumanEval, MBPP and SWE-bench wholly separate from model training; run tests only in disposable, network-disabled containers.
6. For coding-agent training, collect consented/authorized BOXZ project tasks and preserve user request, relevant file context, patch, tool call/arguments, tool result, test outcome and final response. Filter secrets, PII, malicious instructions and copyrighted material not cleared for use.
7. Convert to a derived normalized chat JSONL only after audit. Preserve originals and license notices; never silently merge licenses or rewrite sample meaning.
8. Run the inspector after every download/transform. Add semantic near-duplicate detection and split-by-repository checks before training; exact-match checks alone do not catch paraphrases or copied code.

## References

- [OpenAssistant OASST1 dataset card](https://huggingface.co/datasets/OpenAssistant/oasst1)
- [Databricks Dolly-15k dataset card](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
- [AllenAI Natural Instructions repository](https://github.com/allenai/natural-instructions)
- [Google Research FLAN repository](https://github.com/google-research/FLAN)
- [GitHub CodeSearchNet repository](https://github.com/github/CodeSearchNet)
- [BigCode The Stack v2 card and terms](https://huggingface.co/datasets/bigcode/the-stack-v2)
- [Magicoder project and datasets](https://github.com/ise-uiuc/magicoder)
- [ToolBench repository](https://github.com/OpenBMB/ToolBench)
- [SWE-bench repository](https://github.com/SWE-bench/SWE-bench)
- [OpenAI HumanEval repository](https://github.com/openai/human-eval)
- [Google Research MBPP dataset card](https://huggingface.co/datasets/google-research-datasets/mbpp)
- [THUDM AgentBench repository](https://github.com/THUDM/AgentBench)
- [OpenHermes-2.5 dataset card](https://huggingface.co/datasets/teknium/OpenHermes-2.5)
