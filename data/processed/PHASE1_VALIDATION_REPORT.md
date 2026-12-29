# Phase 1 – Final Preprocessing and Tokenization Validation Report

**Generated:** 2026-12-29 18:43 UTC  
**Raw Datasets Modified:** `False` (read-only verification)  
**Records Silently Dropped:** `0`  
**Total Unexplained Alignment Failures (SQuAD 2.0 + TechQA × 3 Primary Models):** `0`

---

## 1. Key Findings & Root-Cause Resolution

### A. TechQA Offset Mismatch Mystery — SOLVED
- The legacy `step15_metadata.json` reported **184 train text mismatches, 16 train out-of-range offsets, 70 dev text mismatches, and 4 dev out-of-range offsets**.
- **Root cause:** `notebooks/02_data_preprocessing/techqa_preprocessing.ipynb` parsed the alternate export `technote_corpus/technotes.id_title_text` instead of the **official** `training_and_dev/training_dev_technotes.json` (28,482 documents) specified in `data/raw/TechQA/README.txt`.
- **Verified result against official `training_dev_technotes.json`:**
  - **Train (600):** `450 / 450` answerable records match verbatim (`0` mismatches, `0` out-of-range, `0` missing docs) + `150` verified unanswerable.
  - **Dev (310):** `149 / 160` answerable records match verbatim (`0` out-of-range, `0` missing docs) + `150` verified unanswerable + **exactly 11 audited non-exact records** (`offset_audit.csv`).
- Official `data/raw/TechQA/evaluation.py` computes F1 from **character offsets** (`DOCUMENT`, `START_OFFSET`, `END_OFFSET`), not from the `ANSWER` string.

### B. DeBERTa Checkpoint Discrepancy
- `configs/model_config.yaml` still lists `microsoft/deberta-base` (v1, **not cached locally**).
- `docs/research_objectives.md` (§4) and **all three** existing preprocessing notebooks (`squad_preprocessing.ipynb`, `techqa_preprocessing.ipynb`, `adversarialqa_preprocessing.ipynb`) use **`microsoft/deberta-v3-base`** (cached locally, fast tokenizer).
- Note: `google-bert/bert-base-uncased` and `FacebookAI/roberta-base` are the canonical Hugging Face aliases for the locally cached `bert-base-uncased` and `roberta-base`.

### C. Sliding-Window Length Check (`max_length=384` vs `512`)
- **SQuAD 2.0:** `384` tokens (`stride=128`) is well suited; 100% of answerable examples fit within windows.
- **TechQA:** `QUESTION_TITLE + QUESTION_TEXT` reaches **525–1,058 tokens** (median 64–74), and answers reach **379–553 tokens** (median 53–66). Without capping query length, `truncation="only_second"` leaves zero context tokens for very long questions.
- Baseline validation therefore retains `max_length=384, doc_stride=128` **with explicit `max_query_length=128`** so no question overflows context.
- **Diagnostic comparison at `max_length=512`** (not overwriting 384 baseline):

| Model | Split | Covered @ 384 | Too Long @ 384 | Covered @ 512 | Too Long @ 512 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `bert` | `train` | 417/450 | 33 | 433/450 | 5 |
| `bert` | `dev` | 150/160 | 10 | 156/160 | 1 |
| `roberta` | `train` | 411/450 | 39 | 433/450 | 4 |
| `roberta` | `dev` | 150/160 | 10 | 155/160 | 0 |
| `deberta` | `train` | 422/450 | 28 | 439/450 | 2 |
| `deberta` | `dev` | 149/160 | 11 | 159/160 | 0 |

> **Recommendation before Phase 2 training:** Consider moving TechQA (only) to `max_length=512` since it cuts uncontainable long answers roughly in half, while keeping SQuAD 2.0 at `384` (or `512` for both if compute allows). Document the choice in `configs/experiment_config.yaml`.

### D. Cross-Split Overlap & Leakage Guard
- **SQuAD 2.0:** `0` overlapping IDs, `7` overlapping questions, `0` overlapping contexts.
- **TechQA:** `0` overlapping QIDs, `20` overlapping question texts, `40` overlapping answer `DOCUMENT` IDs, `4671` overlapping candidate `DOC_IDS`.
- **Mandatory DAPT/TAPT rule:** Exclude all `12,355` dev candidate & answer `DOC_IDS` from any unlabeled pretraining corpus text.

---

## 2. Dataset Summary

| Dataset | Split | Total | Answerable | Unanswerable | Retained | Invalid Offsets | Dup IDs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| SQuAD 2.0 | `raw_train` | 130,319 | 86,821 | 43,498 | 130,319 | 0 | 0 |
| SQuAD 2.0 | `raw_validation` | 11,873 | 5,928 | 5,945 | 11,873 | 0 | 0 |
| TechQA | `train` | 600 | 450 | 150 | 600 | 0 | 0 |
| TechQA | `dev` | 310 | 160 | 150 | 310 | 0 | 0 |

---

## 3. All 11 Audited TechQA Dev Mismatches (`training_dev_technotes.json`)

| QID | Doc ID | Offsets | Category | Decision |
| :--- | :--- | :---: | :--- | :--- |
| `DEV_Q014` | `swg21138332` | `609:1042` | `MISSING_ANSWER_TEXT` | `RETAIN_USING_OFFSETS` |
| `DEV_Q029` | `swg21496354` | `1970:2569` | `HTML_DETAG_URL_AND_BULLET_DIFF` | `RETAIN_USING_OFFSETS` |
| `DEV_Q038` | `swg21451229` | `1820:2406` | `WHITESPACE_ONLY_DIFF` | `RETAIN_USING_OFFSETS` |
| `DEV_Q094` | `swg21638268` | `2042:2214` | `MISSING_ANSWER_TEXT` | `RETAIN_USING_OFFSETS` |
| `DEV_Q129` | `swg21962588` | `288:1287` | `HTML_DETAG_URL_DIFF` | `RETAIN_USING_OFFSETS` |
| `DEV_Q156` | `swg21998655` | `312:1026` | `HTML_DETAG_URL_DIFF` | `RETAIN_USING_OFFSETS` |
| `DEV_Q160` | `swg21163875` | `568:809` | `FORMAT_BULLET_DIFF` | `RETAIN_USING_OFFSETS` |
| `DEV_Q180` | `swg21964873` | `305:840` | `HTML_DETAG_URL_DIFF` | `RETAIN_USING_OFFSETS` |
| `DEV_Q291` | `swg21639640` | `620:1127` | `ANSWER_NOT_IN_PASSAGE` | `FLAG_EXCLUDE_STRICT_SPAN` |
| `DEV_Q300` | `swg21438047` | `1764:1979` | `CASE_PUNCT_NORM_DIFF` | `RETAIN_USING_OFFSETS` |
| `DEV_Q303` | `swg21690658` | `1217:1523` | `WHITESPACE_ONLY_DIFF` | `RETAIN_USING_OFFSETS` |

Full details, contexts, raw answer texts, extracted spans, and reasons are stored in `data/processed/TechQA/offset_audit.csv`.

---

## 4. Token-Alignment Validation Results

| Dataset | Model | Split | Examples | Features | Covered Ans. | Uncovered | Exact Offset | Subword Snaps | Unexplained Fails |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| SQuAD 2.0 | `bert` | `train_1_percent` | 1,303 | 1,321 | 868/868 | 0 | 869/871 | 2 | **0** |
| SQuAD 2.0 | `bert` | `train_5_percent` | 6,516 | 6,582 | 4377/4377 | 0 | 4381/4390 | 9 | **0** |
| SQuAD 2.0 | `bert` | `train_10_percent` | 13,032 | 13,164 | 8682/8682 | 0 | 8682/8700 | 18 | **0** |
| SQuAD 2.0 | `bert` | `validation` | 11,873 | 12,134 | 5928/5928 | 0 | 5951/5953 | 2 | **0** |
| SQuAD 2.0 | `roberta` | `train_1_percent` | 1,303 | 1,320 | 868/868 | 0 | 854/870 | 1 | **0** |
| SQuAD 2.0 | `roberta` | `train_5_percent` | 6,516 | 6,580 | 4377/4377 | 0 | 4319/4389 | 8 | **0** |
| SQuAD 2.0 | `roberta` | `train_10_percent` | 13,032 | 13,164 | 8682/8682 | 0 | 8573/8699 | 17 | **0** |
| SQuAD 2.0 | `roberta` | `validation` | 11,873 | 12,165 | 5928/5928 | 0 | 5904/5952 | 2 | **0** |
| SQuAD 2.0 | `deberta` | `train_1_percent` | 1,303 | 1,316 | 868/868 | 0 | 69/870 | 1 | **0** |
| SQuAD 2.0 | `deberta` | `train_5_percent` | 6,516 | 6,566 | 4377/4377 | 0 | 345/4385 | 7 | **0** |
| SQuAD 2.0 | `deberta` | `train_10_percent` | 13,032 | 13,130 | 8682/8682 | 0 | 654/8692 | 17 | **0** |
| SQuAD 2.0 | `deberta` | `validation` | 11,873 | 12,101 | 5928/5928 | 0 | 364/5951 | 2 | **0** |
| TechQA | `bert` | `train` | 600 | 3,822 | 417/450 | 33 | 482/482 | 0 | **0** |
| TechQA | `bert` | `dev` | 310 | 1,503 | 150/160 | 10 | 182/182 | 0 | **0** |
| TechQA | `roberta` | `train` | 600 | 4,073 | 411/450 | 39 | 487/487 | 0 | **0** |
| TechQA | `roberta` | `dev` | 310 | 1,605 | 150/160 | 10 | 172/172 | 0 | **0** |
| TechQA | `deberta` | `train` | 600 | 3,561 | 422/450 | 28 | 487/487 | 0 | **0** |
| TechQA | `deberta` | `dev` | 310 | 1,420 | 149/160 | 11 | 175/175 | 0 | **0** |

*Note on `explained_subword_snaps`:* On SQuAD 2.0, 100% of non-exact-string token spans enclose the gold character span (upstream crowd-annotator mid-word/mid-number boundaries such as `'C' -> 'City'`, `'7' -> '2007'`, `'one' -> 'iPhone'`). On WordPiece (`bert-base-uncased`), `tokenizer.decode()` inserts spaces around punctuation (e.g. `8 . 5 . 6`), so evaluation must extract spans via `offset_mapping` directly rather than raw `decode()`.

---

## 5. Saved Artifacts
- `data/processed/squad2/validation_metadata.json`
- `data/processed/TechQA/train_validated.parquet` & `dev_validated.parquet`
- `data/processed/TechQA/offset_audit.csv` & `exclusion_correction_audit.csv`
- `data/processed/TechQA/tokenized/{bert,roberta,deberta}/{train,dev}.parquet`
- `data/processed/TechQA/validation_metadata.json`
- `data/processed/token_alignment_validation.csv`
- `data/processed/dataset_summary.csv`
- `data/processed/phase1_metadata.json`
- `data/processed/PHASE1_VALIDATION_REPORT.md`
