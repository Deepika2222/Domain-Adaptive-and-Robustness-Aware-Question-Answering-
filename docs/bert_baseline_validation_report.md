# Shared BERT Baseline Validation Report

## Scope and evidence

This audit covers the shared BERT SQuAD 2.0 baseline only. No training was run
during this audit. Evidence was read from the executed
[`03_baseline_experiments.ipynb`](../notebooks/03_baseline_experiments.ipynb),
the metric implementation and its tests, the checked-in SQuAD 2.0 parquet
annotations and metadata, the local checkpoint, and
[`sample_validation_eval_1pct.json`](../results/baseline/bert/sample_validation_eval_1pct.json).
The notebook is an executed **1% training-data run**; the full-data baseline
remains pending.

## 1. Implementation and execution inventory

- `src/evaluation/squad_metrics.py` contains answer normalization, EM, token
  F1, multi-reference maximum scoring, answerability breakdowns, span
  decoding, and a validation-threshold scan.
- `tests/test_squad_metrics.py` has 10 focused cases. All 10 passed in this
  audit.
- `src/training/train_bert_squad2.py` contains a separate full-data runner
  that would write a full checkpoint, config, log, metrics, and predictions.
  Those outputs are absent, so the script is implementation evidence, not
  evidence of an executed full-data run.
- The executed notebook trains from
  `data/processed/squad2/train_1_percent.parquet` and validates against all
  11,873 rows in `data/processed/squad2/validation.parquet`.
- The existing checkpoint is `models/bert_squad2_baseline/`; it was saved by
  the notebook's 1% run. No `models/bert_squad2_full/` directory, full-run
  training log, full-run metrics, or full validation predictions are present.
- The only saved evaluation output is a 40-question, stratified 1% run sample.
  It is not a full-validation prediction artifact.

## 2. Evaluation implementation review

`normalize_answer` lowercases, strips ASCII punctuation, removes English
articles (`a`, `an`, `the`), and collapses whitespace. `compute_exact` compares
the normalized strings. `compute_f1` tokenizes the normalized strings, uses
multiset overlap (so repeated tokens are counted correctly), computes
precision/recall/F1, and returns 1 for two normalized-empty answers and 0 when
only one side is empty. `compute_max_score` chooses the best score across all
references, and uses an empty reference for an empty reference list.

The unit tests cover normalization, exact/partial/incorrect answers, empty
answers, multi-reference scoring, answerability aggregates, malformed
annotations, and span/no-answer decoding. The focused run completed with
`Ran 10 tests ... OK`.

The evaluator derives unanswerability from the SQuAD 2.0 answer annotation
when `is_impossible` is absent, as it is in the actual validation parquet.
The evaluation reports missing and extra IDs; strict mode raises for missing
prediction IDs. For the saved 40-question sample, all IDs matched their
references. These checks do **not** establish prediction coverage of the
entire 11,873-question validation set.

## 3. SQuAD 2.0 answerability and metric audit

The actual validation annotations contain 11,873 questions: 5,928 answerable
and 5,945 unanswerable. The saved evaluation contains 20 answerable and 20
unanswerable examples, and all 40 IDs occur in the official validation split.

Recomputing from those actual annotations and the saved raw predictions
reproduces the saved **threshold-zero** metrics exactly:

| Scope | Count | EM | F1 / accuracy |
|---|---:|---:|---:|
| Saved sample overall | 40 | 50.0 | 50.0 F1 |
| Answerable in saved sample | 20 | 0.0 | 0.0 F1 |
| Unanswerable in saved sample | 20 | 100.0 | 100.0 F1; 100.0 accuracy |

These are sample-only results, not full-validation BERT metrics. Every saved
raw prediction is empty. Thus the 20 answerable examples score zero and the 20
unanswerable examples score one; empty predictions are correctly scored for
genuinely unanswerable records.

The saved JSON also claims a validation-tuned threshold of
`1.1049566268920898` and 52.5 overall EM/F1. That claim cannot be reproduced
from its exported per-example predictions: re-running the threshold scan over
the saved raw predictions and null-score differences selects `0.0` and returns
50.0. Since all exported raw predictions are empty, changing the threshold
cannot improve their scores. The tuned aggregate is therefore internally
inconsistent with the exported prediction data and must not be reported as a
validated result.

The threshold helper searches validation null-score differences and the
training script calls it on validation references. No test split was used by
this implementation. However, the saved sample's tuned threshold was selected
and evaluated on the same 40 validation examples, so even a consistent value
would be a sample/validation result, not an independent test estimate. The
full validation prediction-ID check cannot be completed because only 40
predictions were saved.

## 4. Saved prediction inspection

[`prediction_samples.csv`](../results/baseline/bert/prediction_samples.csv)
contains all 40 saved cases enriched with the actual question, context, gold
answers, annotation-derived answerability, threshold-zero effective
prediction, EM, and F1.

- Fully correct predictions: 20; all are correct empty predictions for
  unanswerable questions.
- Partially correct predictions: none.
- Incorrect answerable predictions: 20; each is an empty prediction against
  a non-empty reference answer.
- Incorrect non-empty answers to unanswerable questions: none in the saved
  sample.

Consequently, the saved sample has no non-empty answer spans to inspect for
answer extraction or post-processing quality. Its zero-threshold behavior
rejects every example, including all answerable ones. This is a material
baseline limitation, not evidence that span extraction works. A separate
one-example smoke inference against the saved checkpoint did produce a
non-empty span (`Carolingian-based cultures of West Francia`) for a question
whose gold answer is `France`; this confirms model execution but is an
incorrect answer and is not part of the saved 40-example metric artifact.

## 5. Existing BERT run, checkpoint, and logs

The executed notebook records:

| Setting | Evidence |
|---|---|
| Checkpoint name | `bert-base-uncased` in the notebook; the training script defines the canonical alias `google-bert/bert-base-uncased` |
| Training data | SQuAD 2.0 `train_1_percent.parquet`, 1,303 examples |
| Training split label counts | 868 answerable, 435 unanswerable |
| Validation data | SQuAD 2.0 validation, 11,873 examples (5,928 answerable, 5,945 unanswerable) |
| Epochs | 2 |
| Seed | 42 (set in the notebook before training, but after loading/initializing the QA model) |
| Batch size | 8 |
| Learning rate | 3e-5 |
| Max sequence length / stride | 384 / 128 |
| Device | MPS |
| Best-checkpoint rule | Lowest validation loss |

Recorded epoch logs:

| Epoch | Training loss | Validation loss | Saved as best? |
|---:|---:|---:|---|
| 1 | 3.8750 | 2.6844 | Yes |
| 2 | 2.6475 | 2.4848 | Yes; lower validation loss |

No elapsed time/duration is recorded in the notebook outputs or a separate
training log. The separate sample evaluation JSON reports validation loss
2.166706 on its 40-question sample; this is a different measurement and does
not replace the notebook's epoch-level full-validation losses.

The local checkpoint contains BERT QA config, safetensors weights, and
tokenizer files. It loaded successfully offline as
`BertForQuestionAnswering` with a fast tokenizer; inference on one actual
validation example returned finite start/end logits and a decoded span.
This only verifies the **1% checkpoint**, not a full-data checkpoint.

## 6. Reproducibility and remaining work

Verified:

- The processed SQuAD subset metadata records seed 42, nested subsets, and
  split audits; raw train/validation sizes and answerability counts agree
  with the annotations.
- The notebook records model identifier, split paths, seed, batch size,
  learning rate, epochs, sequence length, stride, and device.
- Checkpoint loading and inference work locally.
- The saved threshold-zero sample metrics reproduce from the saved
  predictions and actual reference annotations.

Limitations:

- The QA model is loaded before the notebook seeds Python/NumPy/PyTorch, so
  random QA-head initialization is not controlled by the recorded training
  seed. The seed does precede the training loop.
- Run settings and epoch losses are in notebook cells/outputs, not an
  immutable per-run config and structured training log; duration is absent.
- The saved 40 predictions are insufficient to reproduce metrics over the
  full validation split, and their tuned aggregate is inconsistent with their
  raw predictions.
- A **full-data** SQuAD 2.0 BERT baseline, full validation predictions and
  metrics, and a run-specific reproducibility bundle remain pending. No
  expensive rerun is recommended or launched as part of this audit.

## Completion status

| Responsibility | Status |
|---|---|
| Inspect existing implementation and artifacts | Complete |
| Review and verify EM/F1 implementation | Complete; existing code retained |
| Check answerable/unanswerable evaluation | Complete for saved 40-example sample; full validation predictions absent |
| Inspect saved validation predictions | Complete for all saved 40; other requested error categories are absent |
| Verify existing checkpoint and training logs | Complete for the 1% run; full baseline still pending |
| Confirm reproducibility | Partial; inference and threshold-zero metrics reproduce, exact training/full evaluation do not |
