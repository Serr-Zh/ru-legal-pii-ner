"""Synthetic, stdlib-only tests. No models, datasets, or corporate files."""

import contextlib
import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.gpn_v5.evaluate import (
    EvaluationError, _components, _matching, _overlap, compare_performance,
    evaluate, evaluate_candidates, load_predictions, main, summarize_performance, wilson,
)


def span(start, end, label="PERSON", text="abcdefghij"):
    return {"start": start, "end": end, "label": label, "text": text[start:end]}


def record(doc_id="d0", spans=None, **updates):
    spans = [] if spans is None else spans
    row = {"doc_id": doc_id, "text": "abcdefghij", "spans": spans,
           "has_pii": bool(spans), "source_group": "source_" + doc_id,
           "family_id": "family_" + doc_id, "split": "test",
           "verification_status": "pending_human_review", "reviewer": None,
           "review_pass": 0, "annotation_scope": "full",
           "annotated_labels": ["PERSON", "ADDRESS"], "fully_annotated": True}
    row.update(updates)
    return row


def prediction(doc_id="d0", spans=None, has_pii=None):
    spans = [] if spans is None else spans
    return {"doc_id": doc_id, "spans": spans,
            "has_pii": bool(spans) if has_pii is None else has_pii}


def score(records, predictions, **kwargs):
    return evaluate(records, predictions, require_frozen=False, bootstrap=kwargs.pop("bootstrap", 0), **kwargs)


class EvaluationTests(unittest.TestCase):
    def test_exact_per_label_and_routing(self):
        records = [record("a", [span(0, 2)]), record("b", [span(3, 6, "ADDRESS")]),
                   record("c"), record("d")]
        predictions = [prediction("d", has_pii=True), prediction("b", has_pii=False),
                       prediction("c"), prediction("a", [span(0, 2), span(7, 9)])]
        result = score(records, predictions)
        person = result["entity_exact"]["PERSON"]
        self.assertEqual((person["tp"], person["fp"], person["fn"]), (1, 1, 0))
        self.assertEqual(person["precision"]["value"], .5)
        self.assertEqual(person["recall"]["value"], 1)
        self.assertAlmostEqual(person["f1"], 2 / 3)
        self.assertEqual(result["entity_exact"]["ADDRESS"]["fn"], 1)
        routing = result["routing"]
        self.assertEqual([routing[key] for key in ("tp", "fp", "fn", "tn")], [1, 1, 1, 1])
        self.assertEqual(routing["fpr"]["value"], .5)
        self.assertNotIn("achieved", result["proposed_gates"])
        self.assertEqual(result["eligibility"], "synthetic_or_unverified_only")

    def test_empty_denominators_and_undefined_bootstrap(self):
        result = score([record()], [prediction()], bootstrap=12)
        person = result["entity_exact"]["PERSON"]
        self.assertIsNone(person["precision"]["value"])
        self.assertIsNone(person["recall"]["wilson95"])
        self.assertIsNone(person["f1"])
        interval = result["bootstrap"]["intervals"]["PERSON.precision"]
        self.assertEqual(interval, {"defined_samples": 0, "undefined_samples": 12, "percentile95": None})
        self.assertEqual(result["routing"]["fpr"]["value"], 0)

    def test_false_negative_without_predictions(self):
        result = score([record(spans=[span(0, 2)])], [prediction()])
        metrics = result["entity_exact"]["PERSON"]
        self.assertIsNone(metrics["precision"]["value"])
        self.assertEqual(metrics["recall"]["value"], 0)
        self.assertEqual(metrics["f1"], 0)

    def test_address_one_to_one_and_single_prediction_coverage(self):
        result = score([record(spans=[span(1, 3, "ADDRESS"), span(5, 7, "ADDRESS")])],
                       [prediction(spans=[span(0, 8, "ADDRESS")])])
        for key in ("overlap", "covers"):
            self.assertEqual(result["address_secondary"][key]["tp"], 1)
            self.assertEqual(result["address_secondary"][key]["fn"], 1)
        result = score([record(spans=[span(1, 7, "ADDRESS")])],
                       [prediction(spans=[span(1, 4, "ADDRESS"), span(4, 7, "ADDRESS")])])
        self.assertEqual(result["address_secondary"]["covers"]["tp"], 0)
        self.assertEqual(result["address_secondary"]["overlap"]["tp"], 1)

    def test_maximum_matching_not_greedy(self):
        gold = [span(0, 4), span(5, 8)]
        predicted = [span(2, 7), span(0, 1)]
        self.assertEqual(_matching(gold, predicted, _overlap), 2)

    def test_boundary_errors_exclude_exact_wrong_label_and_disjoint(self):
        gold = [span(0, 2), span(3, 5), span(6, 8, "ADDRESS")]
        predicted = [span(0, 2), span(3, 4), span(6, 8), span(8, 10, "ADDRESS")]
        result = score([record(spans=gold)], [prediction(spans=predicted)])
        self.assertEqual(result["boundary_errors"]["counts"], {"PERSON": 1, "ADDRESS": 0})
        self.assertEqual(result["entity_exact"]["ADDRESS"]["tp"], 0)

    def test_prediction_ids_strict(self):
        for predictions, code in (([], "missing_prediction_id"),
                                  ([prediction("other")], "extra_prediction_id"),
                                  ([prediction(), prediction()], "duplicate_prediction_id")):
            with self.subTest(code=code), self.assertRaisesRegex(EvaluationError, "^" + code + "$"):
                score([record()], predictions)

    def test_bad_prediction_spans(self):
        examples = [(dict(span(0, 1), start=True), "offset_type"),
                    (dict(span(0, 1), end=11), "offset_range"),
                    (dict(span(0, 1), start=-1), "offset_range"),
                    (span(2, 2), "offset_range"),
                    (dict(span(0, 1), label="ORG"), "label"),
                    (dict(span(0, 1), label=[]), "label"),
                    (dict(span(0, 1), text="SECRET"), "text_mismatch"),
                    ({"start": 0, "end": 1, "label": "PERSON"}, "text_mismatch")]
        for bad, code in examples:
            with self.subTest(code=code), self.assertRaisesRegex(EvaluationError, "^prediction_" + code + "$"):
                score([record()], [prediction(spans=[bad])])

    def test_duplicate_prediction_span_and_bad_route(self):
        with self.assertRaisesRegex(EvaluationError, "prediction_duplicate_span"):
            score([record()], [prediction(spans=[span(0, 1), span(0, 1)])])
        p = prediction()
        p["has_pii"] = 1
        with self.assertRaisesRegex(EvaluationError, "prediction_has_pii"):
            score([record()], [p])

    def test_original_unicode_offsets(self):
        text = "\u042f \U0001f600 \u0418\u0432\u0430\u043d"
        entity = span(4, 8, text=text)
        result = score([record(text=text, spans=[entity], has_pii=True)], [prediction(spans=[entity])])
        self.assertEqual(result["entity_exact"]["PERSON"]["tp"], 1)

    def test_full_annotation_and_gold_routing_required_even_for_synthetic(self):
        for update in ({"annotation_scope": "candidate"}, {"fully_annotated": False},
                       {"annotated_labels": ["PERSON"]}, {"has_pii": True},
                       {"family_id": None}):
            with self.subTest(update=update), self.assertRaises(EvaluationError):
                score([record(**update)], [prediction()])

    def test_transitive_components_and_namespaces(self):
        rows = [record("a", family_id="f1", source_group="s1"),
                record("b", family_id="f1", source_group="s2"),
                record("c", family_id="f2", source_group="s2"),
                record("d", family_id="s1", source_group="other")]
        self.assertEqual(_components(rows), [[0, 1, 2], [3]])
        result = score(rows, [prediction(r["doc_id"]) for r in rows], bootstrap=5)
        self.assertEqual(result["bootstrap"]["component_sizes"], [1, 3])

    def test_bootstrap_seeded_and_partial_undefined(self):
        records = [record("a", [span(0, 2)]), record("b")]
        predictions = [prediction("a", [span(0, 2)]), prediction("b")]
        first = score(records, predictions, bootstrap=100, seed=123)
        self.assertEqual(first, score(records, predictions, bootstrap=100, seed=123))
        interval = first["bootstrap"]["intervals"]["PERSON.recall"]
        self.assertGreater(interval["undefined_samples"], 0)
        self.assertGreater(interval["defined_samples"], 0)
        self.assertEqual(interval["undefined_samples"] + interval["defined_samples"], 100)

    def test_bootstrap_configuration(self):
        for value in (-1, True, 1.5):
            with self.assertRaisesRegex(EvaluationError, "invalid_bootstrap_configuration"):
                score([record()], [prediction()], bootstrap=value)

    def test_one_component_does_not_claim_bootstrap_precision(self):
        result = score([record(spans=[span(0, 2)])],
                       [prediction(spans=[span(0, 2)])], bootstrap=10)
        interval = result["bootstrap"]["intervals"]["PERSON.recall"]
        self.assertEqual(interval["defined_samples"], 10)
        self.assertIsNone(interval["percentile95"])
        self.assertFalse(result["bootstrap"]["uncertainty_estimable"])

    def test_inputs_are_not_mutated(self):
        records, predictions = [record(spans=[span(0, 2)])], [prediction(spans=[span(0, 2)])]
        before = copy.deepcopy((records, predictions))
        score(records, predictions, bootstrap=3)
        self.assertEqual((records, predictions), before)

    def test_wilson_known_values(self):
        lower, upper = wilson(5, 10)
        self.assertAlmostEqual(lower, .2365930905)
        self.assertAlmostEqual(upper, .7634069095)
        self.assertIsNone(wilson(0, 0))

    def test_default_requires_frozen_manifest(self):
        with self.assertRaisesRegex(EvaluationError, "frozen_manifest_required"):
            evaluate([record()], [prediction()])
        with self.assertRaisesRegex(EvaluationError, "frozen_dataset_path_required"):
            evaluate([record()], [prediction()], frozen_manifest="missing")

    def test_report_contains_no_source_text_or_ids(self):
        result = score([record("PRIVATE_IDENTIFIER")], [prediction("PRIVATE_IDENTIFIER")])
        serialized = json.dumps(result, allow_nan=False)
        self.assertNotIn("abcdefghij", serialized)
        self.assertNotIn("PRIVATE_IDENTIFIER", serialized)

    def test_jsonl_loader_and_safe_parse_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text(json.dumps(prediction()) + "\n\n", encoding="utf-8")
            self.assertEqual(load_predictions(path), [prediction()])
            path.write_text("PRIVATE_BROKEN_LINE", encoding="utf-8")
            with self.assertRaisesRegex(EvaluationError, "^invalid_predictions_file$"):
                load_predictions(path)

    def test_cli_argument_errors_are_safe(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = main(["--seed", "PRIVATE_VALUE"])
        self.assertEqual(status, 2)
        self.assertEqual(json.loads(stderr.getvalue()), {"error": "invalid_arguments"})

    def test_jsonl_duplicate_keys_and_nonfinite_values_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            for raw in ('{"doc_id":"a","doc_id":"b"}', '{"latency_ms":NaN}'):
                path.write_text(raw, encoding="utf-8")
                with self.assertRaisesRegex(EvaluationError, "^invalid_predictions_file$"):
                    load_predictions(path)

    def test_real_validation_api_freeze_cli_and_tampering(self):
        from src.gpn_v5.validate import freeze_dataset

        row = record(source="synthetic_test", source_revision="1", license="synthetic",
                     notes="test fixture", synthetic=True,
                     verification_status="human_verified", reviewer="fixture_reviewer", review_pass=1)
        from src.gpn_v5.integrity import annotation_fingerprint
        row["provenance"] = {"independent_test_eligible": False}
        row["provenance"]["review_fingerprint"] = annotation_fingerprint(row)
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset.jsonl"
            manifest = Path(directory) / "manifest.json"
            saved = Path(directory) / "predictions.jsonl"
            output = Path(directory) / "report.json"
            dataset.write_text(json.dumps(row) + "\n", encoding="utf-8")
            saved.write_text(json.dumps(prediction()) + "\n", encoding="utf-8")
            freeze_dataset(dataset, manifest)
            result = evaluate([row], [prediction()], dataset_path=dataset,
                              frozen_manifest=manifest, bootstrap=2)
            self.assertEqual(result["eligibility"], "reviewed_frozen_test")
            self.assertFalse(result["independence"]["independently_verified"])
            self.assertEqual(result["independence"]["explicitly_ineligible_documents"], 1)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                status = main(["--dataset", str(dataset), "--predictions", str(saved),
                               "--frozen-manifest", str(manifest), "--output", str(output),
                               "--bootstrap", "2"])
            self.assertEqual(status, 0, stderr.getvalue())
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), result)
            for protected in (dataset, manifest, saved, output):
                before = protected.read_bytes()
                with contextlib.redirect_stderr(stderr):
                    code = main(["--dataset", str(dataset), "--predictions", str(saved),
                                 "--frozen-manifest", str(manifest), "--output", str(protected)])
                self.assertEqual(code, 2)
                self.assertEqual(protected.read_bytes(), before)
            changed = dict(row, text="ABCDEFGHIJ")
            with self.assertRaisesRegex(EvaluationError, "^frozen_records_mismatch$"):
                evaluate([changed], [prediction()], dataset_path=dataset, frozen_manifest=manifest)
            dataset.write_text(json.dumps(changed) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(EvaluationError, "^frozen_validation_failed$"):
                evaluate([changed], [prediction()], dataset_path=dataset, frozen_manifest=manifest)
            with contextlib.redirect_stderr(stderr):
                status = main(["--dataset", str(dataset), "--predictions", str(saved),
                               "--frozen-manifest", str(manifest), "--output", str(output)])
            self.assertEqual(status, 2)
            self.assertNotIn("ABCDEFGHIJ", stderr.getvalue())

    def test_validator_error_is_sanitized(self):
        with patch("src.gpn_v5.validate.check_frozen", side_effect=ValueError("SECRET")):
            with self.assertRaisesRegex(EvaluationError, "^frozen_validation_failed$"):
                evaluate([record()], [prediction()], dataset_path="fixture", frozen_manifest="fixture")


class CandidatePerformanceTests(unittest.TestCase):
    def test_neutral_negative_candidates(self):
        candidates = [{"doc_id": "d", "start": 2, "end": 5, "target_label": None}]
        result = evaluate_candidates(candidates, {"d": [span(1, 6)]})
        self.assertEqual(result, {"negative_candidates": 1, "retained_exact": 0,
                                  "retained_overlap": 1, "retained_covers": 1,
                                  "repetition_rate": {"exact": 0.0, "overlap": 1.0, "covers": 1.0}})
        result = evaluate_candidates(candidates, {"d": [span(2, 3), span(3, 5)]})
        self.assertEqual(result["retained_covers"], 0)
        with self.assertRaises(EvaluationError):
            evaluate_candidates(candidates, {})
        with self.assertRaises(EvaluationError):
            evaluate_candidates([dict(candidates[0], target_label="PERSON")], {"d": []})

    def measurements(self):
        return [{"latency_ms": 10, "chars": 100, "config": {"threads": 1, "runtime": "saved"},
                 "load_ms": 12, "working_set_bytes": 200},
                {"latency_ms": 30, "chars": 200, "config": {"threads": 1, "runtime": "saved"},
                 "load_ms": 12, "working_set_bytes": 220}]

    def test_saved_performance_only(self):
        result = summarize_performance(self.measurements())
        self.assertEqual(result["latency_ms_total"], 40)
        self.assertEqual(result["docs_per_second"], 50)
        self.assertEqual(result["chars_per_second"], 7500)
        self.assertEqual(result["latency_ms_p50"], 20)
        self.assertEqual(result["load_ms_observations"], [12])
        self.assertEqual(result["working_set_bytes_peak_observed"], 220)
        self.assertTrue(compare_performance(result, result)["same_config"])

    def test_performance_rejects_config_mismatch_and_invalid_values(self):
        rows = self.measurements()
        rows[1]["config"]["threads"] = 2
        with self.assertRaisesRegex(EvaluationError, "performance_config_mismatch"):
            summarize_performance(rows)
        for key, value in (("latency_ms", math.nan), ("load_ms", -1),
                           ("chars", True), ("working_set_bytes", 1.5)):
            rows = self.measurements()
            rows[0][key] = value
            with self.subTest(key=key), self.assertRaises(EvaluationError):
                summarize_performance(rows)
        left = summarize_performance(self.measurements())
        right = copy.deepcopy(left)
        right["config"]["threads"] = 2
        with self.assertRaisesRegex(EvaluationError, "performance_config_mismatch"):
            compare_performance(left, right)

    def test_evaluate_attaches_only_complete_matching_saved_measurements(self):
        p = prediction()
        p["performance"] = dict(self.measurements()[0], chars=10)
        result = score([record()], [p])
        self.assertEqual(result["performance"]["chars"], 10)
        p["performance"]["chars"] = 100
        with self.assertRaisesRegex(EvaluationError, "performance_document_mismatch"):
            score([record()], [p])


if __name__ == "__main__":
    unittest.main()
