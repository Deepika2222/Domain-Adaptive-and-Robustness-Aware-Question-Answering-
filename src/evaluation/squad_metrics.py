"""Official-style SQuAD 2.0 extractive QA evaluation metrics and span decoding."""

from __future__ import annotations

import collections
import re
import string
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


def normalize_answer(text: str) -> str:
    """Lowercase text and remove punctuation, English articles, and extra whitespace."""
    if text is None:
        return ""
    if not isinstance(text, str):
        raise TypeError(f"Expected string answer, got {type(text).__name__}: {text!r}")

    def remove_articles(s: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", s)

    def white_space_fix(s: str) -> str:
        return " ".join(s.split())

    def remove_punc(s: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in s if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def get_tokens(text: str) -> List[str]:
    if not text:
        return []
    return normalize_answer(text).split()


def compute_exact(gold: str, prediction: str) -> int:
    """Binary Exact Match after SQuAD 2.0 normalization (1 or 0)."""
    return int(normalize_answer(gold) == normalize_answer(prediction))


def compute_f1(gold: str, prediction: str) -> float:
    """Token-level F1 after SQuAD 2.0 normalization (0.0 to 1.0)."""
    gold_toks = get_tokens(gold)
    pred_toks = get_tokens(prediction)
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())

    if len(gold_toks) == 0 or len(pred_toks) == 0:
        # Both empty -> 1.0 (correct no-answer); exactly one empty -> 0.0
        return float(int(gold_toks == pred_toks))
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return (2.0 * precision * recall) / (precision + recall)


def compute_max_score(
    metric_fn: Callable[[str, str], Union[int, float]],
    gold_answers: Sequence[str],
    prediction: str,
) -> float:
    """Return the maximum metric score across all valid reference answers."""
    if not gold_answers:
        refs = [""]
    else:
        refs = list(gold_answers)
    return float(max(metric_fn(g, prediction) for g in refs))


def _validate_reference_record(rec: Mapping) -> Tuple[str, List[str], bool]:
    """Validate one SQuAD 2.0 reference record strictly without inventing labels."""
    if not isinstance(rec, Mapping):
        raise ValueError(f"Reference record must be a mapping, got {type(rec).__name__}")
    qid = rec.get("id")
    if qid is None or str(qid).strip() == "":
        raise ValueError(f"Missing or empty reference 'id' in record: {rec!r}")
    qid = str(qid)

    if "answers" not in rec or rec["answers"] is None:
        raise ValueError(f"Missing 'answers' annotation for question id={qid}")

    ans_obj = rec["answers"]
    if not isinstance(ans_obj, Mapping) or "text" not in ans_obj:
        raise ValueError(f"Malformed 'answers' structure for question id={qid}: {ans_obj!r}")

    raw_texts = ans_obj["text"]
    if raw_texts is None:
        raise ValueError(f"Null 'answers.text' for question id={qid}")
    if isinstance(raw_texts, str):
        raise ValueError(f"'answers.text' must be a sequence, not bare string, for id={qid}")

    texts = list(raw_texts)
    if "answer_start" in ans_obj and ans_obj["answer_start"] is not None:
        starts = list(ans_obj["answer_start"])
        if len(starts) != len(texts):
            raise ValueError(
                f"Mismatched lengths between answers.text ({len(texts)}) and "
                f"answers.answer_start ({len(starts)}) for id={qid}"
            )

    for t in texts:
        if t is None or not isinstance(t, str):
            raise ValueError(f"Invalid answer text entry {t!r} for id={qid}")

    # Determine unanswerable strictly from actual annotation (never invent labels)
    if "is_impossible" in rec and rec["is_impossible"] is not None:
        is_impossible = bool(rec["is_impossible"])
        if is_impossible and any(t.strip() != "" for t in texts):
            raise ValueError(
                f"Conflicting annotation for id={qid}: is_impossible=True but non-empty answer text={texts!r}"
            )
    else:
        is_impossible = len(texts) == 0 or all(t == "" for t in texts)

    if is_impossible:
        valid_texts = [""]
    else:
        valid_texts = [t for t in texts if t != ""]
        if not valid_texts:
            raise ValueError(f"Answerable record id={qid} has no non-empty reference answer text")

    return qid, valid_texts, is_impossible


def evaluate_squad_predictions(
    references: Iterable[Mapping],
    predictions: Mapping[str, str],
    no_answer_threshold: float = 0.0,
    null_score_diffs: Optional[Mapping[str, float]] = None,
    strict: bool = True,
    return_per_example: bool = False,
) -> Dict:
    """
    Evaluate extractive QA predictions using SQuAD 2.0 EM and token-level F1.

    No-answer threshold policy:
        If ``null_score_diffs`` is provided, then for each question ``qid``:
        ``null_score_diff = null_score - best_non_null_score``.
        Whenever ``null_score_diff > no_answer_threshold``, the effective
        prediction is forced to ``""`` (no answer / abstention).
        Otherwise, the raw string prediction from ``predictions[qid]`` is used.

    Returns percentages scaled to [0, 100] (rounded to 4 decimals).
    """
    parsed_refs: List[Tuple[str, List[str], bool]] = []
    seen_ids = set()
    malformed: List[Dict[str, str]] = []

    for rec in references:
        try:
            qid, valid_texts, is_impossible = _validate_reference_record(rec)
            if qid in seen_ids:
                raise ValueError(f"Duplicate reference question id={qid}")
            seen_ids.add(qid)
            parsed_refs.append((qid, valid_texts, is_impossible))
        except ValueError as exc:
            if strict:
                raise
            malformed.append({"record": repr(rec)[:200], "error": str(exc)})

    pred_ids = {str(k) for k in predictions.keys()}
    ref_ids = {qid for qid, _, _ in parsed_refs}
    missing_pred_ids = sorted(ref_ids - pred_ids)
    extra_pred_ids = sorted(pred_ids - ref_ids)

    if strict and missing_pred_ids:
        raise ValueError(
            f"Missing predictions for {len(missing_pred_ids)} reference IDs "
            f"(first 5: {missing_pred_ids[:5]})"
        )

    all_em: List[float] = []
    all_f1: List[float] = []
    ans_em: List[float] = []
    ans_f1: List[float] = []
    unans_em: List[float] = []
    unans_f1: List[float] = []
    unans_correct_empty: List[float] = []
    per_example: List[Dict] = []

    threshold_applied = null_score_diffs is not None

    for qid, gold_texts, is_impossible in parsed_refs:
        raw_pred = predictions.get(qid, "")
        if raw_pred is None:
            raw_pred = ""
        if not isinstance(raw_pred, str):
            raise TypeError(f"Prediction for id={qid} must be str, got {type(raw_pred).__name__}")

        diff = None
        if threshold_applied:
            if qid not in null_score_diffs:
                if strict:
                    raise ValueError(f"Missing null_score_diff for id={qid}")
                eff_pred = raw_pred
            else:
                diff = float(null_score_diffs[qid])
                eff_pred = "" if diff > no_answer_threshold else raw_pred
        else:
            eff_pred = raw_pred

        em = compute_max_score(compute_exact, gold_texts, eff_pred)
        f1 = compute_max_score(compute_f1, gold_texts, eff_pred)

        all_em.append(em)
        all_f1.append(f1)
        if is_impossible:
            unans_em.append(em)
            unans_f1.append(f1)
            unans_correct_empty.append(float(normalize_answer(eff_pred) == ""))
        else:
            ans_em.append(em)
            ans_f1.append(f1)

        if return_per_example:
            per_example.append({
                "id": qid,
                "is_impossible": is_impossible,
                "raw_prediction": raw_pred,
                "effective_prediction": eff_pred,
                "gold_answers": gold_texts,
                "em": em,
                "f1": round(f1, 6),
                "null_score_diff": None if diff is None else round(diff, 6),
            })

    def _pct(vals: List[float]) -> Optional[float]:
        return round(100.0 * sum(vals) / len(vals), 4) if vals else None

    result = {
        "total_questions": len(parsed_refs),
        "answerable_count": len(ans_em),
        "unanswerable_count": len(unans_em),
        "overall_em": _pct(all_em),
        "overall_f1": _pct(all_f1),
        "answerable_em": _pct(ans_em),
        "answerable_f1": _pct(ans_f1),
        "unanswerable_em": _pct(unans_em),
        "unanswerable_f1": _pct(unans_f1),
        "unanswerable_accuracy": _pct(unans_correct_empty),
        "no_answer_threshold": float(no_answer_threshold),
        "threshold_applied": threshold_applied,
        "missing_prediction_ids": missing_pred_ids,
        "extra_prediction_ids": extra_pred_ids,
        "malformed_annotations": malformed,
    }
    if return_per_example:
        result["per_example"] = per_example
    return result


def decode_example_best_span(
    windows: Sequence[Mapping],
    context: str,
    n_best_size: int = 20,
    max_answer_length: int = 30,
) -> Dict:
    """
    Decode best answer span & SQuAD 2.0 null-score difference across all sliding
    windows of a single question.

    Each element in ``windows`` must contain:
        - ``start_logits`` (1D array-like)
        - ``end_logits`` (1D array-like)
        - ``offset_mapping`` (sequence of [char_start, char_end], [0, 0] for non-context tokens)
    """
    import numpy as np

    min_null_score: Optional[float] = None
    best_non_null_score = -1e18
    best_non_null_text = ""
    best_offsets = (-1, -1)

    for win in windows:
        start_logits = np.asarray(win["start_logits"], dtype=np.float64)
        end_logits = np.asarray(win["end_logits"], dtype=np.float64)
        offsets = win["offset_mapping"]

        win_null_score = float(start_logits[0] + end_logits[0])
        if min_null_score is None or win_null_score < min_null_score:
            min_null_score = win_null_score

        start_indices = np.argsort(start_logits)[-1 : -n_best_size - 1 : -1].tolist()
        end_indices = np.argsort(end_logits)[-1 : -n_best_size - 1 : -1].tolist()

        for s_idx in start_indices:
            if s_idx >= len(offsets):
                continue
            s_off = offsets[s_idx]
            if s_off[0] == 0 and s_off[1] == 0:
                continue
            for e_idx in end_indices:
                if e_idx >= len(offsets):
                    continue
                if e_idx < s_idx or (e_idx - s_idx + 1) > max_answer_length:
                    continue
                e_off = offsets[e_idx]
                if e_off[0] == 0 and e_off[1] == 0:
                    continue
                score = float(start_logits[s_idx] + end_logits[e_idx])
                if score > best_non_null_score:
                    best_non_null_score = score
                    best_offsets = (int(s_off[0]), int(e_off[1]))
                    best_non_null_text = context[best_offsets[0] : best_offsets[1]]

    if min_null_score is None:
        min_null_score = 0.0

    # If no valid context span existed, force no-answer via large positive diff
    if best_offsets == (-1, -1):
        null_score_diff = 1e9
    else:
        null_score_diff = float(min_null_score - best_non_null_score)

    return {
        "best_non_null_text": best_non_null_text,
        "best_non_null_score": None if best_offsets == (-1, -1) else float(best_non_null_score),
        "best_char_offsets": list(best_offsets),
        "min_null_score": float(min_null_score),
        "null_score_diff": float(null_score_diff),
    }


def find_best_no_answer_threshold(
    references: Sequence[Mapping],
    raw_predictions: Mapping[str, str],
    null_score_diffs: Mapping[str, float],
    metric: str = "overall_f1",
) -> Tuple[float, Dict]:
    """Scan unique null_score_diffs to find threshold maximizing ``metric`` on validation."""
    candidates = sorted({0.0, *(float(v) for v in null_score_diffs.values())})
    # Subsample cleanly if there are thousands of distinct floats
    if len(candidates) > 500:
        import numpy as np
        idxs = np.linspace(0, len(candidates) - 1, 500, dtype=int)
        candidates = sorted({0.0, *(candidates[i] for i in idxs)})

    best_thr = 0.0
    best_res = None
    best_val = -1.0
    for thr in candidates:
        res = evaluate_squad_predictions(
            references=references,
            predictions=raw_predictions,
            no_answer_threshold=thr,
            null_score_diffs=null_score_diffs,
            strict=True,
        )
        val = float(res[metric])
        if val > best_val:
            best_val = val
            best_thr = thr
            best_res = res
    return best_thr, best_res
