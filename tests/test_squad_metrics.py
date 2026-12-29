"""Controlled unit tests for SQuAD 2.0 EM and token-level F1 evaluation."""

import unittest

from src.evaluation import (
    compute_exact,
    compute_f1,
    decode_example_best_span,
    evaluate_squad_predictions,
    normalize_answer,
)


class TestSquadMetrics(unittest.TestCase):
    # Case 1: Exact correct answer
    def test_01_exact_correct_answer(self):
        self.assertEqual(compute_exact("Paris", "Paris"), 1)
        self.assertAlmostEqual(compute_f1("Paris", "Paris"), 1.0)

    # Case 2: Case, punctuation, articles, and whitespace differences
    def test_02_case_and_punctuation_normalization(self):
        gold = "The United States of America."
        pred = "  united   states, of an america!  "
        self.assertEqual(normalize_answer(gold), "united states of america")
        self.assertEqual(normalize_answer(pred), "united states of america")
        self.assertEqual(compute_exact(gold, pred), 1)
        self.assertAlmostEqual(compute_f1(gold, pred), 1.0)

    # Case 3: Partially correct answer
    def test_03_partially_correct_answer(self):
        gold = "late 1990s"
        pred = "in the late 1990s in Houston"
        # Normalized gold: ['late', '1990s'] (2); pred: ['in', 'late', '1990s', 'in', 'houston'] (5); common: 2
        # P = 2/5, R = 2/2, F1 = 4/7
        self.assertEqual(compute_exact(gold, pred), 0)
        f1 = compute_f1(gold, pred)
        self.assertGreater(f1, 0.0)
        self.assertLess(f1, 1.0)
        self.assertAlmostEqual(f1, 4.0 / 7.0, places=6)

    # Case 4: Completely incorrect answer
    def test_04_completely_incorrect_answer(self):
        self.assertEqual(compute_exact("Albert Einstein", "Isaac Newton"), 0)
        self.assertAlmostEqual(compute_f1("Albert Einstein", "Isaac Newton"), 0.0)

    # Case 5: Correct unanswerable prediction (empty prediction & empty reference)
    def test_05_correct_unanswerable_prediction(self):
        self.assertEqual(compute_exact("", ""), 1)
        self.assertAlmostEqual(compute_f1("", ""), 1.0)
        self.assertEqual(compute_exact("", "   "), 1)
        self.assertAlmostEqual(compute_f1("", "the a an."), 1.0)

    # Case 6: Incorrect answer for an unanswerable question
    def test_06_incorrect_answer_for_unanswerable(self):
        self.assertEqual(compute_exact("", "some hallucinated span"), 0)
        self.assertAlmostEqual(compute_f1("", "some hallucinated span"), 0.0)
        self.assertEqual(compute_exact("gold answer", ""), 0)
        self.assertAlmostEqual(compute_f1("gold answer", ""), 0.0)

    # Case 7: Multiple valid reference answers -> maximum score must be used
    def test_07_multiple_reference_answers_uses_max(self):
        refs = [
            {
                "id": "q_multi",
                "answers": {
                    "text": ["1999", "in 1999", "late 1999"],
                    "answer_start": [10, 7, 10],
                },
            }
        ]
        res = evaluate_squad_predictions(refs, {"q_multi": "In 1999!"})
        self.assertAlmostEqual(res["overall_em"], 100.0)
        self.assertAlmostEqual(res["overall_f1"], 100.0)

    # Aggregate breakdown + no-answer threshold behaviour
    def test_08_aggregate_breakdown_and_threshold(self):
        refs = [
            {"id": "a1", "answers": {"text": ["Paris"], "answer_start": [0]}},
            {"id": "a2", "answers": {"text": ["new york city"], "answer_start": [0]}},
            {"id": "u1", "answers": {"text": [], "answer_start": []}},
            {"id": "u2", "answers": {"text": [], "answer_start": []}},
        ]
        raw_preds = {
            "a1": "paris.",         # exact match (diff = -2.0 -> keep)
            "a2": "new york",       # partial match (diff = 1.5 -> forced empty if thr=0.0!)
            "u1": "wrong guess",    # diff = 0.8 -> forced empty if thr=0.0!
            "u2": "wrong guess",    # diff = -0.5 -> stays wrong if thr=0.0!
        }
        diffs = {"a1": -2.0, "a2": 1.5, "u1": 0.8, "u2": -0.5}

        res = evaluate_squad_predictions(
            refs, raw_preds, no_answer_threshold=0.0, null_score_diffs=diffs, return_per_example=True
        )
        # a1 -> EM=1, F1=1; a2 -> "" -> EM=0, F1=0; u1 -> "" -> EM=1, F1=1; u2 -> "wrong guess" -> EM=0, F1=0
        self.assertAlmostEqual(res["overall_em"], 50.0)
        self.assertAlmostEqual(res["overall_f1"], 50.0)
        self.assertAlmostEqual(res["answerable_em"], 50.0)
        self.assertAlmostEqual(res["answerable_f1"], 50.0)
        self.assertAlmostEqual(res["unanswerable_em"], 50.0)
        self.assertAlmostEqual(res["unanswerable_accuracy"], 50.0)
        self.assertTrue(res["threshold_applied"])

        # Raising threshold to 2.0 disables forcing empty on a2 and u1
        res_hi = evaluate_squad_predictions(refs, raw_preds, no_answer_threshold=2.0, null_score_diffs=diffs)
        self.assertAlmostEqual(res_hi["answerable_em"], 50.0)
        self.assertAlmostEqual(res_hi["answerable_f1"], 90.0)  # (1.0 + 0.8) / 2
        self.assertAlmostEqual(res_hi["unanswerable_accuracy"], 0.0)

    # Strict validation: missing/malformed annotations raise ValueError
    def test_09_malformed_and_missing_annotations(self):
        with self.assertRaises(ValueError):
            evaluate_squad_predictions([{"id": "bad1"}], {"bad1": ""})
        with self.assertRaises(ValueError):
            evaluate_squad_predictions(
                [{"id": "bad2", "answers": {"text": ["x"], "answer_start": []}}],
                {"bad2": "x"},
            )
        with self.assertRaises(ValueError):
            evaluate_squad_predictions(
                [{"id": "q1", "answers": {"text": ["Paris"], "answer_start": [0]}}],
                {},
            )
        # Non-strict mode reports malformed without silently dropping
        res = evaluate_squad_predictions(
            [
                {"id": "ok", "answers": {"text": ["Paris"], "answer_start": [0]}},
                {"id": "bad", "answers": None},
            ],
            {"ok": "Paris"},
            strict=False,
        )
        self.assertEqual(len(res["malformed_annotations"]), 1)
        self.assertAlmostEqual(res["overall_em"], 100.0)

    # Span decoding across sliding windows
    def test_10_decode_best_span_and_null_diff(self):
        ctx = "Transformers achieve strong accuracy on SQuAD 2.0."
        windows = [
            {
                "start_logits": [1.0, 0.1, 4.0, 0.2],
                "end_logits": [1.0, 0.1, 0.2, 5.0],
                "offset_mapping": [[0, 0], [0, 0], [0, 12], [13, 20]],
            }
        ]
        dec = decode_example_best_span(windows, ctx)
        self.assertEqual(dec["best_non_null_text"], "Transformers achieve")
        self.assertAlmostEqual(dec["min_null_score"], 2.0)
        self.assertAlmostEqual(dec["best_non_null_score"], 9.0)
        self.assertAlmostEqual(dec["null_score_diff"], -7.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
