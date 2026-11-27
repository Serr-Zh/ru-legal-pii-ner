"""Offline evaluation of saved predictions; no inference or model imports.

Prediction JSONL rows: doc_id, spans[{start,end,label,text}], has_pii.
Routing is scored independently of entity extraction (it need not equal bool(spans)).
All returned diagnostics are aggregate counts, never source text or document IDs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

LABELS = ("PERSON", "ADDRESS")
DEFAULT_SEED = 20261117


class EvaluationError(ValueError):
    """An error whose string representation is a fixed, text-free code."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _fail(code: str):
    raise EvaluationError(code)


def load_predictions(path) -> list[dict]:
    """Load JSONL without including malformed lines in exceptions."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                _fail("invalid_predictions_file")
            result[key] = value
        return result

    def constant(value):
        _fail("invalid_predictions_file")

    try:
        with Path(path).open(encoding="utf-8") as stream:
            rows = [json.loads(line, object_pairs_hook=pairs, parse_constant=constant)
                    for line in stream if line.strip()]
    except (OSError, UnicodeError, ValueError, RecursionError):
        _fail("invalid_predictions_file")
    return rows


def _spans(spans, text, prefix):
    if not isinstance(spans, list):
        _fail(prefix + "_spans")
    seen = set()
    for span in spans:
        if not isinstance(span, dict):
            _fail(prefix + "_span")
        start, end, label = (span.get(key) for key in ("start", "end", "label"))
        if type(start) is not int or type(end) is not int:
            _fail(prefix + "_offset_type")
        if not 0 <= start < end <= len(text):
            _fail(prefix + "_offset_range")
        if not isinstance(label, str) or label not in LABELS:
            _fail(prefix + "_label")
        if span.get("text") != text[start:end]:
            _fail(prefix + "_text_mismatch")
        key = (start, end, label)
        if key in seen:
            _fail(prefix + "_duplicate_span")
        seen.add(key)


def _prepare(records, predictions):
    if not isinstance(records, list) or not records:
        _fail("empty_or_invalid_dataset")
    if not isinstance(predictions, list):
        _fail("predictions_not_list")
    indexed = {}
    for prediction in predictions:
        if not isinstance(prediction, dict):
            _fail("prediction_not_object")
        doc_id = prediction.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id:
            _fail("prediction_id")
        if doc_id in indexed:
            _fail("duplicate_prediction_id")
        indexed[doc_id] = prediction
    ids = set()
    for record in records:
        if not isinstance(record, dict):
            _fail("dataset_record")
        doc_id = record.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id or doc_id in ids:
            _fail("dataset_id")
        ids.add(doc_id)
        text = record.get("text")
        if not isinstance(text, str):
            _fail("dataset_text")
        if (record.get("annotation_scope") != "full" or
                record.get("fully_annotated") is not True or
                not isinstance(record.get("annotated_labels"), list) or
                sorted(record["annotated_labels"], key=str) != sorted(LABELS)):
            _fail("dataset_not_fully_annotated")
        for field in ("source_group", "family_id"):
            if not isinstance(record.get(field), str) or not record[field]:
                _fail("dataset_group")
        _spans(record.get("spans"), text, "gold")
        if type(record.get("has_pii")) is not bool or record["has_pii"] != bool(record["spans"]):
            _fail("gold_has_pii")
    if set(indexed) - ids:
        _fail("extra_prediction_id")
    if ids - set(indexed):
        _fail("missing_prediction_id")
    for record in records:
        prediction = indexed[record["doc_id"]]
        _spans(prediction.get("spans"), record["text"], "prediction")
        if type(prediction.get("has_pii")) is not bool:
            _fail("prediction_has_pii")
    return indexed


def wilson(successes: int, total: int) -> list[float] | None:
    """Wilson score 95% interval for a binomial proportion, not for F1."""
    if total == 0:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _proportion(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None,
            "wilson95": wilson(numerator, denominator)}


def _metrics(tp, fp, fn, tn=None):
    result = {"tp": tp, "fp": fp, "fn": fn,
              "precision": _proportion(tp, tp + fp),
              "recall": _proportion(tp, tp + fn),
              "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}
    if tn is not None:
        result.update(tn=tn, fpr=_proportion(fp, fp + tn))
    return result


def _matching(gold, predicted, relation):
    """Maximum-cardinality bipartite matching; a span can count only once."""
    edges = [[j for j, pred in enumerate(predicted) if relation(item, pred)] for item in gold]
    owner = {}
    for root in range(len(gold)):
        # Iterative augmenting path avoids recursion limits on large documents.
        queue, parent, visited = [root], {}, {root}
        free = None
        for item in queue:
            for pred in edges[item]:
                if pred in parent:
                    continue
                parent[pred] = item
                if pred not in owner:
                    free = pred
                    break
                if owner[pred] not in visited:
                    visited.add(owner[pred])
                    queue.append(owner[pred])
            if free is not None:
                break
        if free is not None:
            while free is not None:
                item = parent[free]
                previous = next((p for p, g in owner.items() if g == item), None)
                owner[free] = item
                free = previous
    return len(owner)


def _overlap(gold, pred):
    return gold["start"] < pred["end"] and pred["start"] < gold["end"]


def _covers(gold, pred):
    return pred["start"] <= gold["start"] and pred["end"] >= gold["end"]


def _document_counts(record, prediction):
    result = {}
    for label in LABELS:
        gold = [s for s in record["spans"] if s["label"] == label]
        predicted = [s for s in prediction["spans"] if s["label"] == label]
        gold_keys = {(s["start"], s["end"]) for s in gold}
        pred_keys = {(s["start"], s["end"]) for s in predicted}
        exact = len(gold_keys & pred_keys)
        result[label] = [exact, len(predicted) - exact, len(gold) - exact]
        unmatched_gold = [s for s in gold if (s["start"], s["end"]) not in pred_keys]
        unmatched_pred = [s for s in predicted if (s["start"], s["end"]) not in gold_keys]
        result[label + "_boundary"] = [_matching(unmatched_gold, unmatched_pred, _overlap)]
        if label == "ADDRESS":
            for name, relation in (("overlap", _overlap), ("covers", _covers)):
                matched = _matching(gold, predicted, relation)
                result["ADDRESS_" + name] = [matched, len(predicted) - matched, len(gold) - matched]
    actual, routed = record["has_pii"], prediction["has_pii"]
    result["routing"] = [int(actual and routed), int(not actual and routed),
                         int(actual and not routed), int(not actual and not routed)]
    return result


def _aggregate(counts):
    sums = {key: [sum(row[key][i] for row in counts) for i in range(len(counts[0][key]))]
            for key in counts[0]}
    return {key: (value[0] if key.endswith("_boundary") else _metrics(*value))
            for key, value in sums.items()}


def _components(records):
    """Transitive union on either group field, with distinct field namespaces."""
    parents = list(range(len(records)))

    def find(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, record in enumerate(records):
        for field in ("family_id", "source_group"):
            key = (field, record[field])
            if key in seen:
                parents[find(i)] = find(seen[key])
            seen[key] = i
    groups = {}
    for i in range(len(records)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _quantile(values, probability):
    position = (len(values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def _bootstrap(records, counts, samples, seed):
    groups = _components(records)
    rng = random.Random(seed)
    keys = ("PERSON", "ADDRESS", "ADDRESS_overlap", "ADDRESS_covers", "routing")
    values = {key + "." + metric: [] for key in keys
              for metric in (("precision", "recall", "f1", "fpr") if key == "routing"
                             else ("precision", "recall", "f1"))}
    for _ in range(samples):
        selected = [counts[i] for _ in groups for i in rng.choice(groups)]
        metrics = _aggregate(selected)
        for path, output in values.items():
            key, metric = path.split(".")
            value = metrics[key][metric]
            output.append(value["value"] if isinstance(value, dict) else value)
    intervals = {}
    for path, draws in values.items():
        defined = sorted(value for value in draws if value is not None)
        intervals[path] = {"defined_samples": len(defined),
                           "undefined_samples": samples - len(defined),
                           "percentile95": [_quantile(defined, .025), _quantile(defined, .975)]
                           if defined and len(groups) >= 2 else None}
    return {"unit": "connected_components_family_id_source_group", "seed": seed,
            "samples": samples, "documents": len(records), "components": len(groups),
            "component_sizes": sorted(map(len, groups)),
            "uncertainty_estimable": len(groups) >= 2 and samples > 0,
            "intervals": intervals,
            "caveat": "Conditional on defined resamples; fewer than two components cannot estimate between-cluster uncertainty."}


def evaluate(records: list[dict], predictions: list[dict], *, dataset_path=None, frozen_manifest=None,
             require_frozen: bool = True, seed: int = DEFAULT_SEED,
             bootstrap: int = 1000) -> dict:
    """Evaluate loaded rows. Synthetic tests may explicitly use require_frozen=False.

    Production/default use requires the schema validator's reviewed frozen-test
    verification. No eligibility claim is made by the explicit synthetic bypass.
    """
    if type(bootstrap) is not int or bootstrap < 0 or type(seed) is not int:
        _fail("invalid_bootstrap_configuration")
    indexed = _prepare(records, predictions)
    if require_frozen:
        if frozen_manifest is None:
            _fail("frozen_manifest_required")
        _verify_frozen(records, dataset_path, frozen_manifest)
    counts = [_document_counts(row, indexed[row["doc_id"]]) for row in records]
    metrics = _aggregate(counts)
    result = {"schema_version": 1, "documents": len(records),
             "eligibility": "reviewed_frozen_test" if require_frozen else "synthetic_or_unverified_only",
             "independence": {
                 "declared_eligible_documents": sum(r.get("provenance", {}).get("independent_test_eligible") is True for r in records),
                 "explicitly_ineligible_documents": sum(r.get("provenance", {}).get("independent_test_eligible") is False for r in records),
                 "unknown_documents": sum(type(r.get("provenance", {}).get("independent_test_eligible")) is not bool for r in records),
                 "independently_verified": False,
                 "caveat": "Reviewed/frozen does not establish unseen sources or independent template families; declarations require external provenance review."},
            "entity_exact": {label: metrics[label] for label in LABELS},
            "address_secondary": {key: metrics["ADDRESS_" + key] for key in ("overlap", "covers")},
            "boundary_errors": {"definition": "Maximum one-to-one same-label overlap among spans left unmatched after exact matching; label errors and disjoint spans are excluded.",
                                "counts": {label: metrics[label + "_boundary"] for label in LABELS}},
            "routing": metrics["routing"],
            "bootstrap": _bootstrap(records, counts, bootstrap, seed),
            "proposed_gates": {"status": "proposal_only",
                               "description": "Pre-register PERSON/ADDRESS exact recall, routing recall/FPR, and same-config CPU/memory limits before the reviewed pilot; no achieved flag is computed."},
            "caveats": ["Wilson entity intervals treat matched entities as binomial trials; clustered bootstrap is the dependence-aware uncertainty estimate.",
                        "ADDRESS covers requires one prediction to contain one gold span; union coverage is not used.",
                        "No model inference, timings, training, or threshold tuning performed."]}
    if any("performance" in row for row in predictions):
        saved = []
        for record in records:
            measurement = indexed[record["doc_id"]].get("performance")
            if not isinstance(measurement, dict) or measurement.get("chars") != len(record["text"]):
                _fail("performance_document_mismatch")
            saved.append(measurement)
        result["performance"] = summarize_performance(saved)
    return result


def _verify_frozen(records, dataset_path, manifest):
    # Defined against the shared validation API, not a duplicate manifest format.
    if dataset_path is None:
        _fail("frozen_dataset_path_required")
    try:
        from . import validate
        report = validate.check_frozen(dataset_path, manifest)
        if not isinstance(report, dict) or report.get("valid") is not True:
            _fail("frozen_validation_failed")
        if validate.load_jsonl(dataset_path) != records:
            _fail("frozen_records_mismatch")
    except EvaluationError:
        raise
    except Exception:
        _fail("frozen_validation_failed")


def evaluate_candidates(candidates: list[dict], predictions: dict[str, list[dict]]) -> dict:
    """Count retention on neutral, already-loaded negative candidate dictionaries.

    Candidates: doc_id,start,end,target_label=None. Predictions are already
    offset/text-validated by their loader. No document texts or file access.
    Candidate events are not full-document false positives or true negatives.
    """
    result = {key: 0 for key in ("negative_candidates", "retained_exact", "retained_overlap", "retained_covers")}
    for candidate in candidates:
        if (not isinstance(candidate, dict) or candidate.get("target_label") is not None or
                "target_label" not in candidate or
                type(candidate.get("start")) is not int or type(candidate.get("end")) is not int or
                not 0 <= candidate["start"] < candidate["end"] or
                not isinstance(candidate.get("doc_id"), str)):
            _fail("invalid_negative_candidate")
        if candidate["doc_id"] not in predictions:
            _fail("missing_candidate_prediction")
        spans = predictions[candidate["doc_id"]]
        if not isinstance(spans, list):
            _fail("invalid_candidate_prediction")
        for span in spans:
            if (not isinstance(span, dict) or type(span.get("start")) is not int or
                    type(span.get("end")) is not int or not 0 <= span["start"] < span["end"] or
                    not isinstance(span.get("label"), str) or span["label"] not in LABELS):
                _fail("invalid_candidate_prediction")
        result["negative_candidates"] += 1
        result["retained_exact"] += int(any(s["start"] == candidate["start"] and s["end"] == candidate["end"] for s in spans))
        result["retained_overlap"] += int(any(_overlap(candidate, s) for s in spans))
        result["retained_covers"] += int(any(_covers(candidate, s) for s in spans))
    denominator = result["negative_candidates"]
    result["repetition_rate"] = {key: result["retained_" + key] / denominator if denominator else None
                                 for key in ("exact", "overlap", "covers")}
    return result


def summarize_performance(rows: list[dict]) -> dict:
    """Summarize supplied measurements only; all rows must share exact config.

    Each row: latency_ms, chars, config (nonempty JSON object), load_ms,
    working_set_bytes. Load is a run-level observation repeated across documents,
    not added to every latency. Configuration must identify hardware, threads,
    runtime/model and timing scope for scientifically comparable measurements.
    """
    if not isinstance(rows, list) or not rows:
        _fail("performance_empty")
    config = None
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("config"), dict) or not row["config"]:
            _fail("performance_config")
        try:
            current = json.dumps(row["config"], sort_keys=True, allow_nan=False)
        except (TypeError, ValueError):
            _fail("performance_config")
        if config is not None and config != current:
            _fail("performance_config_mismatch")
        config = current
        for key in ("latency_ms", "load_ms", "working_set_bytes", "chars"):
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                _fail("performance_value")
        if type(row["chars"]) is not int or type(row["working_set_bytes"]) is not int:
            _fail("performance_value")
    latencies = sorted(row["latency_ms"] for row in rows)
    elapsed = sum(latencies)
    chars = sum(row["chars"] for row in rows)
    return {"origin": "supplied_saved_measurements_only", "config": json.loads(config),
            "documents": len(rows), "chars": chars, "latency_ms_total": elapsed,
            "latency_ms_p50": _quantile(latencies, .5), "latency_ms_p95": _quantile(latencies, .95),
            "docs_per_second": len(rows) * 1000 / elapsed if elapsed else None,
            "chars_per_second": chars * 1000 / elapsed if elapsed else None,
            "load_ms_observations": sorted(set(row["load_ms"] for row in rows)),
            "working_set_bytes_peak_observed": max(row["working_set_bytes"] for row in rows)}


def compare_performance(left: dict, right: dict) -> dict:
    if left.get("config") != right.get("config") or not left.get("config"):
        _fail("performance_config_mismatch")
    if left.get("documents") != right.get("documents") or left.get("chars") != right.get("chars"):
        _fail("performance_workload_mismatch")
    return {"same_config": True, "left": left, "right": right,
            "caveat": "Same config and aggregate size are necessary, not proof of identical workload or measurement protocol."}


def main(argv=None) -> int:
    class SafeParser(argparse.ArgumentParser):
        def error(self, message):
            raise EvaluationError("invalid_arguments")

    parser = SafeParser(description="Evaluate externally saved predictions; no inference.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--frozen-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap", type=int, default=1000)
    try:
        args = parser.parse_args(argv)
        output = Path(args.output)
        if any(output.resolve() == Path(value).resolve() for value in
               (args.dataset, args.predictions, args.frozen_manifest)):
            _fail("output_input_collision")
        if output.exists():
            _fail("output_already_exists")
        from .validate import load_jsonl
        records = load_jsonl(args.dataset)
        result = evaluate(records, load_predictions(args.predictions),
                          dataset_path=args.dataset, frozen_manifest=args.frozen_manifest,
                          seed=args.seed, bootstrap=args.bootstrap)
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False) + "\n")
    except EvaluationError as error:
        print(json.dumps({"error": error.code}), file=sys.stderr)
        return 2
    except Exception:
        # Validator and filesystem failures may contain paths/record values.
        print('{"error": "evaluation_failed"}', file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
