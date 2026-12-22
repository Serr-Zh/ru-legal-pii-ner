"""Synthetic-only tests; no model, dataset, prediction file or network access."""

import copy
import json
import unittest
from unittest.mock import patch

from src.gpn_v5.error_analysis import (
    EvaluationError, aggregate_rows, analyze_document, evaluate_documents,
)


def span(start, end, label="ADDRESS", **kwargs):
    return {"start": start, "end": end, "label": label, **kwargs}


def pair(gold, predicted, text="abcdefghij", doc_id="synthetic"):
    return ({"doc_id": doc_id, "text": text, "spans": gold},
            {"doc_id": doc_id, "spans": predicted})


class ErrorAnalysisTests(unittest.TestCase):
    def test_exact_and_boundary_mismatch(self):
        row = analyze_document(*pair([span(1, 9)], [span(0, 9)]))
        self.assertEqual(row["entity_exact"]["ADDRESS"], {
            "tp": 0, "fp": 1, "fn": 1, "precision": 0, "recall": 0, "f1": 0})
        self.assertEqual(row["entity_overlap"]["ADDRESS"]["tp"], 1)
        ref = row["references"][0]
        self.assertEqual(ref["status"], "exact_miss_high_coverage")
        self.assertIn("full_coverage_nonexact", ref["categories"])
        self.assertIn("extra_prefix", ref["categories"])
        exact = analyze_document(*pair([span(1, 9)], [span(1, 9)]))
        self.assertEqual(exact["entity_exact"]["ADDRESS"]["f1"], 1)
        self.assertEqual(exact["references"][0]["status"], "exact")

    def test_union_does_not_double_count(self):
        row = analyze_document(*pair([span(0, 10)], [span(0, 7), span(3, 10)]))
        self.assertEqual(row["coverage"]["ADDRESS"]["covered_chars"], 10)
        self.assertEqual(row["masking"]["predicted_mask_chars"], 10)
        self.assertEqual(row["entity_overlap"]["ADDRESS"]["tp"], 1)
        self.assertEqual(row["entity_overlap"]["ADDRESS"]["fp"], 1)
        self.assertEqual(row["references"][0]["coverage_intervals"], [[0, 10]])
        self.assertIn("fragmented", row["references"][0]["categories"])

    def test_overlap_one_to_many_and_merged_neighbor(self):
        row = analyze_document(*pair([span(0, 3), span(5, 8)], [span(0, 8)]))
        self.assertEqual(row["entity_overlap"]["ADDRESS"]["tp"], 1)
        self.assertEqual(row["entity_overlap"]["ADDRESS"]["fn"], 1)
        self.assertEqual(row["coverage"]["ADDRESS"]["covered_chars"], 6)
        self.assertEqual(row["masking"]["predicted_mask_chars_outside_reference"], 2)
        self.assertTrue(all("merged_with_neighbor" in ref["categories"] for ref in row["references"]))

    def test_overlap_maximum_not_greedy(self):
        row = analyze_document(*pair([span(0, 4), span(5, 8)], [span(2, 7), span(0, 1)]))
        self.assertEqual(row["entity_overlap"]["ADDRESS"]["tp"], 2)

    def test_same_geometry_with_different_labels_is_not_a_duplicate(self):
        row = analyze_document(*pair([span(0, 3, "PERSON")],
                                    [span(0, 3, "PERSON"), span(0, 3)]))
        self.assertEqual(row["entity_exact"]["PERSON"]["tp"], 1)
        self.assertEqual(row["entity_exact"]["ADDRESS"]["fp"], 1)
        self.assertEqual(row["masking"]["predicted_mask_chars"], 3)
        self.assertEqual(row["category_counts"]["ADDRESS"]["prediction"]["false_positive"], 1)

    def test_duplicate_spans_rejected_with_or_without_text(self):
        for label in ("PERSON", "ADDRESS"):
            for second in (span(0, 3, label), span(0, 3, label, text="abc")):
                with self.assertRaisesRegex(EvaluationError, "^prediction_duplicate_span$"):
                    analyze_document(*pair([], [span(0, 3, label), second]))
        with self.assertRaisesRegex(EvaluationError, "^reference_duplicate_span$"):
            analyze_document(*pair([span(0, 3), span(0, 3)], []))

    def test_safe_validation_codes(self):
        cases = [(span(True, 4), "offset_type"), (span(0, 2.0), "offset_type"),
                 (span(-1, 4), "offset_range"), (span(3, 3), "offset_range"),
                 (span(0, 11), "offset_range"), (span(0, 2, []), "label"),
                 (span(0, 2, "SECRET"), "label"),
                 (span(0, 2, text="SECRET"), "text_mismatch")]
        for value, code in cases:
            for side in ("reference", "prediction"):
                with self.subTest(code=code, side=side):
                    args = pair([value] if side == "reference" else [],
                                [value] if side == "prediction" else [])
                    with self.assertRaisesRegex(EvaluationError, "^" + side + "_" + code + "$"):
                        analyze_document(*args)

    def test_unicode_whitespace_and_boundary_punctuation(self):
        text = "\u0410\u0431\u0432\u00a0\u0413\u0434\u0435\n\u0416\u0437\u0438."
        row = analyze_document(*pair([span(0, 11)], [span(0, 10), span(10, 11)], text))
        coverage = row["references"][0]["coverage"]
        self.assertEqual(coverage["reference_chars"], 11)
        self.assertEqual(coverage["reference_tokens"], 3)
        self.assertEqual(coverage["fully_covered_tokens"], 3)
        self.assertEqual(row["references"][0]["coverage_intervals"], [[0, 11]])
        boundary = analyze_document(*pair([span(0, 11)], [span(0, 12)], text))
        self.assertIn("punctuation_boundary_only", boundary["references"][0]["categories"])
        partial = analyze_document(*pair([span(0, 11)], [span(0, 2)], text))
        cov = partial["references"][0]["coverage"]
        self.assertEqual(cov["fully_covered_tokens"], 0)
        self.assertEqual(cov["any_covered_tokens"], 1)
        self.assertAlmostEqual(cov["token_any_fraction"], 1 / 3)

    def test_wrong_labels_mask_but_do_not_cover_class(self):
        row = analyze_document(*pair([span(0, 5, "PERSON")], [span(0, 5)]))
        self.assertEqual(row["coverage"]["PERSON"]["covered_chars"], 0)
        self.assertEqual(row["entity_overlap"]["PERSON"]["tp"], 0)
        self.assertEqual(row["entity_exact"]["ADDRESS"]["fp"], 1)
        self.assertEqual(row["masking"]["masked_reference"], 5)
        self.assertEqual(row["masking"]["under_mask_rate"], 0)
        self.assertEqual(row["references"][0]["status"], "complete_miss")

    def test_empty_denominators(self):
        row = analyze_document(*pair([], [], ""))
        self.assertIsNone(row["masking"]["under_mask_rate"])
        self.assertIsNone(row["masking"]["over_mask_rate"])
        self.assertIsNone(row["entity_exact"]["PERSON"]["precision"])
        self.assertIsNone(row["coverage"]["ADDRESS"]["micro"]["char_fraction"])
        self.assertIsNone(row["coverage"]["ADDRESS"]["macro"]["char_fraction"])
        self.assertEqual(evaluate_documents([], [])["summary"]["documents"], 0)
        whitespace = analyze_document(*pair([span(0, 2)], [], " \n"))
        cov = whitespace["coverage"]["ADDRESS"]
        self.assertEqual(cov["support"], 1)
        self.assertEqual(cov["token_macro_support"], 0)
        self.assertIsNone(cov["micro"]["token_full_fraction"])

    def test_one_sided_masking_denominators(self):
        only_predicted = analyze_document(*pair([], [span(0, 3)]))
        self.assertIsNone(only_predicted["masking"]["under_mask_rate"])
        self.assertEqual(only_predicted["masking"]["over_mask_rate"], 1)
        only_reference = analyze_document(*pair([span(0, 3)], []))
        self.assertEqual(only_reference["masking"]["under_mask_rate"], 1)
        self.assertIsNone(only_reference["masking"]["over_mask_rate"])

    def test_high_coverage_threshold_and_internal_whitespace_gap(self):
        high = analyze_document(*pair([span(0, 10)], [span(0, 9)]))["references"][0]
        self.assertEqual(high["status"], "exact_miss_high_coverage")
        partial = analyze_document(*pair([span(0, 10)], [span(0, 8)]))["references"][0]
        self.assertEqual(partial["status"], "partial")
        gap = analyze_document(*pair([span(0, 5)], [span(0, 2), span(3, 5)], "ab cd"))
        self.assertIn("internal_gap", gap["references"][0]["categories"])
        self.assertNotIn("punctuation_boundary_only", gap["references"][0]["categories"])

    def test_supplementary_unicode_uses_character_not_byte_offsets(self):
        text = "\U0001f9ea\u0418\u0432\u0430\u043d\u043e\u0432"
        args = pair([span(1, len(text), "PERSON", text=text[1:])],
                    [span(1, len(text), "PERSON", text=text[1:])], text)
        row = analyze_document(*args)
        self.assertEqual(row["entity_exact"]["PERSON"]["tp"], 1)
        self.assertEqual(row["coverage"]["PERSON"]["covered_chars"], 6)
        self.assertEqual(row["references"][0]["start"], 1)

    def test_fragmented_and_components_missing_vs_unknown(self):
        components = [span(0, 3, "CITY"), span(4, 7, "STREET"), span(8, 10, "HOUSE")]
        known = span(0, 10, components=components)
        row = analyze_document(*pair([known], [span(4, 5), span(6, 7)]))
        ref = row["references"][0]
        self.assertTrue(ref["components_known"])
        self.assertEqual([c["status"] for c in ref["components"]], ["missing", "partial", "missing"])
        for name in ("fragmented", "internal_gap", "missing_prefix", "missing_suffix",
                     "component_missing_city", "component_partial_street", "component_missing_house"):
            self.assertIn(name, ref["categories"])
        unknown = analyze_document(*pair([span(0, 10)], [span(4, 7)]))["references"][0]
        self.assertIn("component_unknown", unknown["categories"])
        self.assertFalse(any(c.startswith("component_missing_") for c in unknown["categories"]))

    def test_component_offsets_and_text_validation(self):
        for part, code in [(span(True, 3, "CITY"), "offset_type"),
                           (span(0, 6, "CITY"), "offset_range"),
                           (span(0, 3, "CITY", text="secret"), "text_mismatch"),
                           (span(0, 3, "secret"), "label")]:
            with self.assertRaisesRegex(EvaluationError, "^reference_component_" + code + "$"):
                analyze_document(*pair([span(0, 5, components=[part])], []))

    def test_aggregate_micro_macro_and_masking_not_rate_average(self):
        a = analyze_document(*pair([span(0, 2)], [span(0, 2)], doc_id="a"))
        b = analyze_document(*pair([span(0, 8)], [span(8, 10)], doc_id="b"))
        summary = aggregate_rows([a, b])
        coverage = summary["coverage"]["ADDRESS"]
        self.assertEqual(coverage["support"], 2)
        self.assertEqual(coverage["micro"]["char_fraction"], .2)
        self.assertEqual(coverage["macro"]["char_fraction"], .5)
        self.assertEqual(summary["masking"]["under_mask_rate"], .8)
        self.assertEqual(summary["masking"]["over_mask_rate"], .5)
        self.assertEqual(summary["entity_exact"]["ADDRESS"]["tp"], 1)

    def test_masking_unions_across_labels_and_overlapping_references(self):
        row = analyze_document(*pair([span(0, 5), span(2, 7, "PERSON")],
                                    [span(0, 6), span(3, 10, "PERSON")]))
        self.assertEqual(row["masking"]["reference_sensitive_chars"], 7)
        self.assertEqual(row["masking"]["predicted_mask_chars"], 10)
        self.assertEqual(row["masking"]["masked_reference"], 7)
        self.assertEqual(row["masking"]["predicted_mask_chars_outside_reference"], 3)
        self.assertEqual(row["masking"]["over_mask_rate"], .3)

    def test_ids_and_reordered_predictions(self):
        a, pa = pair([], [], doc_id="a")
        b, pb = pair([], [], doc_id="b")
        self.assertEqual([r["doc_id"] for r in evaluate_documents([a, b], [pb, pa])["documents"]], ["a", "b"])
        for records, predictions, code in [([a], [], "missing_prediction_id"),
                ([a], [pb], "extra_prediction_id"), ([a], [pa, pa], "duplicate_prediction_id"),
                ([a, a], [pa], "duplicate_reference_id")]:
            with self.assertRaisesRegex(EvaluationError, "^" + code + "$"):
                evaluate_documents(records, predictions)

    def test_output_safe_and_no_mutation_or_io(self):
        text = "\u0418\u0432\u0430\u043d\u043e\u0432-\u041f\u0435\u0442\u0440\u043e\u0432 \u0418.\n\u041f."
        args = pair([span(0, len(text), "PERSON", text=text)], [], text)
        before = copy.deepcopy(args)
        with patch("builtins.open", side_effect=AssertionError("no I/O")):
            result = evaluate_documents([args[0]], [args[1]])
        self.assertEqual(args, before)
        serialized = json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.assertNotIn(text, serialized)
        self.assertNotIn('"text"', serialized)
        flags = result["documents"][0]["references"][0]["features"]
        self.assertTrue(flags["has_initials"])
        self.assertTrue(flags["has_hyphen"])
        self.assertTrue(flags["has_newline"])
        self.assertTrue(flags["heuristic_only"])
        self.assertFalse(flags["full_fio_heuristic"])

    def test_full_fio_surface_features_are_explicitly_heuristic(self):
        text = "\u0418\u0432\u0430\u043d\u043e\u0432 \u0418\u0432\u0430\u043d \u0418\u0432\u0430\u043d\u043e\u0432\u0438\u0447"
        row = analyze_document(*pair([span(0, len(text), "PERSON")], [], text))
        flags = row["references"][0]["features"]
        self.assertTrue(flags["full_fio_heuristic"])
        self.assertTrue(flags["heuristic_only"])
        self.assertEqual(flags["word_count"], 3)
        self.assertFalse(flags["has_initials"])


if __name__ == "__main__":
    unittest.main()
