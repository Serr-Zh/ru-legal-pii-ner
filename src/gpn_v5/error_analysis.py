r"""Pure, text-free diagnostics over already loaded original-offset spans.

No files, inference, or network access. ``evaluate_documents`` returns document
rows plus ``aggregate_rows``' summary. Macro coverage averages reference spans,
not documents; micro coverage sums their supports (overlapping references are
separate observations). Masking instead uses document-wide, label-blind unions.
Tokens are ``\S+`` runs inside each reference, with original character offsets.
PERSON form/morphology flags are surface heuristics, never linguistic truth.
"""

from __future__ import annotations

from collections import Counter
import re
import unicodedata

from .evaluate import EvaluationError, LABELS, _matching, _overlap
from .schema import COMPONENT_LABELS


def _fail(code):
    raise EvaluationError(code)


def _validate_spans(spans, text, prefix):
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
        if "text" in span and span["text"] != text[start:end]:
            _fail(prefix + "_text_mismatch")
        key = (start, end, label)
        if key in seen:
            _fail(prefix + "_duplicate_span")
        seen.add(key)
        if prefix == "reference" and "components" in span:
            if not isinstance(span["components"], list):
                _fail("reference_components")
            component_seen = set()
            for part in span["components"]:
                if not isinstance(part, dict):
                    _fail("reference_component")
                a, b, name = (part.get(k) for k in ("start", "end", "label"))
                if type(a) is not int or type(b) is not int:
                    _fail("reference_component_offset_type")
                if not start <= a < b <= end:
                    _fail("reference_component_offset_range")
                if not isinstance(name, str) or name not in COMPONENT_LABELS:
                    _fail("reference_component_label")
                if "text" in part and part["text"] != text[a:b]:
                    _fail("reference_component_text_mismatch")
                if (a, b, name) in component_seen:
                    _fail("reference_duplicate_component")
                component_seen.add((a, b, name))


def _union(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def _size(intervals):
    return sum(end - start for start, end in intervals)


def _intersection(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if a < b:
            result.append([a, b])
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return result


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _metrics(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn)}


def _interval(span):
    return {key: span[key] for key in ("label", "start", "end")}


def _coverage(text, span, covered):
    start, end = span["start"], span["end"]
    tokens = [(start + m.start(), start + m.end())
              for m in re.finditer(r"\S+", text[start:end])]
    full = any_covered = 0
    for a, b in tokens:
        count = _size(_intersection([[a, b]], covered))
        full += count == b - a
        any_covered += count > 0
    chars = _size(covered)
    return {"reference_chars": end - start, "covered_chars": chars,
            "char_fraction": chars / (end - start), "reference_tokens": len(tokens),
            "fully_covered_tokens": full, "any_covered_tokens": any_covered,
            "token_full_fraction": _ratio(full, len(tokens)),
            "token_any_fraction": _ratio(any_covered, len(tokens))}


def _person_features(value):
    # Escapes keep source ASCII while covering Cyrillic and Unicode hyphens.
    words = re.findall(r"[^\W\d_]+", value, re.UNICODE)
    initials = re.findall(r"(?<!\w)[A-Z\u0410-\u042f\u0401]\.", value)
    return {"heuristic_only": True, "has_initials": bool(initials),
            "has_newline": "\n" in value or "\r" in value,
            "has_hyphen": any(c in value for c in "-\u2010\u2011"),
            "word_count": len(words), "initial_count": len(initials),
            "full_fio_heuristic": len(words) == 3 and not initials,
            "single_word": len(words) == 1,
            "inflected_ending_heuristic": any(
                word.lower().endswith(("\u043e\u0432\u0430", "\u0435\u0432\u0430", "\u0438\u043d\u0430",
                                       "\u043e\u0432\u0443", "\u0435\u0432\u0443", "\u0438\u043d\u0443",
                                       "\u043e\u0432\u044b\u043c", "\u0435\u0432\u044b\u043c", "\u0438\u043d\u044b\u043c"))
                for word in words)}


def _geometry(text, reference, touching, covered, gold, exact):
    start, end = reference["start"], reference["end"]
    categories = []
    if exact:
        categories.append("exact")
    if not touching:
        return categories + ["miss"]
    if covered[0][0] > start:
        categories.append("missing_prefix")
    if covered[-1][1] < end:
        categories.append("missing_suffix")
    if len(covered) > 1:
        categories.append("internal_gap")
    if len(touching) > 1:
        categories.append("fragmented")
    if any(p["start"] < start for p in touching):
        categories.append("extra_prefix")
    if any(p["end"] > end for p in touching):
        categories.append("extra_suffix")
    if any(sum(_overlap(g, p) for g in gold) > 1 for p in touching):
        categories.append("merged_with_neighbor")
    if not exact:
        predicted = _union((p["start"], p["end"]) for p in touching)
        # Symmetric-difference positions only; an internal letter gap cannot
        # become a punctuation-boundary error merely by matching outer bounds.
        missing = end - start - _size(covered)
        outside = _size(predicted) - _size(covered)
        difference = (i for a, b in _union(predicted + [[start, end]])
                      for i in range(a, b)
                      if (start <= i < end) != any(x <= i < y for x, y in predicted))
        if missing + outside and all(
                text[i].isspace() or unicodedata.category(text[i]).startswith("P")
                for i in difference) and len(covered) == 1:
            categories.append("punctuation_boundary_only")
    return categories or ["other"]


def _reference_detail(text, reference, predicted, gold):
    touching = [p for p in predicted if _overlap(reference, p)]
    covered = _intersection([[reference["start"], reference["end"]]],
                            _union((p["start"], p["end"]) for p in touching))
    coverage = _coverage(text, reference, covered)
    exact = any(p["start"] == reference["start"] and p["end"] == reference["end"]
                for p in touching)
    fraction = coverage["char_fraction"]
    status = ("exact" if exact else "complete_miss" if not fraction else
              "exact_miss_high_coverage" if fraction >= .9 else "partial")
    categories = _geometry(text, reference, touching, covered, gold, exact)
    if status not in categories:
        categories.append(status)
    if fraction == 1 and not exact:
        categories.append("full_coverage_nonexact")
    details = {**_interval(reference), "status": status, "exact": exact,
               "coverage": coverage, "coverage_intervals": covered,
               "matching_intervals": [_interval(p) for p in touching],
               "categories": categories}
    if reference["label"] == "PERSON":
        details["features"] = _person_features(text[reference["start"]:reference["end"]])
    else:
        parts = reference.get("components")
        details["components_known"] = bool(parts)
        details["components"] = []
        if not parts:
            categories.append("component_unknown")
        else:
            for part in parts:
                count = _size(_intersection([[part["start"], part["end"]]], covered))
                support = part["end"] - part["start"]
                state = "missing" if not count else "partial" if count < support else "covered"
                details["components"].append({**_interval(part), "covered_chars": count,
                                               "reference_chars": support, "status": state})
                if count < support:
                    category = "component_missing_" if not count else "component_partial_"
                    category += part["label"].lower()
                    if category not in categories:
                        categories.append(category)
    return details


def _masking(reference_chars, masked, outside, predicted_chars):
    return {"reference_sensitive_chars": reference_chars, "masked_reference": masked,
            "unmasked_reference": reference_chars - masked,
            "predicted_mask_chars": predicted_chars,
            "predicted_mask_chars_outside_reference": outside,
            "under_mask_rate": _ratio(reference_chars - masked, reference_chars),
            "over_mask_rate": _ratio(outside, predicted_chars)}


def analyze_document(record: dict, prediction: dict) -> dict:
    """Validate one pair and return only IDs, intervals, counts and fixed flags.

    Optional span ``text`` must equal the exact original slice. Components, when
    supplied on references, are a list of original-offset spans with explicit
    uppercase component labels (see COMPONENT_LABELS); no components are guessed.
    ``matching_intervals`` lists ALL same-label overlapping predictions for union
    diagnostics, not a second set of entity true positives.
    """
    if not isinstance(record, dict):
        _fail("reference_record")
    if not isinstance(prediction, dict):
        _fail("prediction_record")
    for row, prefix in ((record, "reference"), (prediction, "prediction")):
        if not isinstance(row.get("doc_id"), str) or not row["doc_id"]:
            _fail(prefix + "_id")
    if record["doc_id"] != prediction["doc_id"]:
        _fail("document_id_mismatch")
    text = record.get("text")
    if not isinstance(text, str):
        _fail("reference_text")
    _validate_spans(record.get("spans"), text, "reference")
    _validate_spans(prediction.get("spans"), text, "prediction")
    result = {"doc_id": record["doc_id"], "entity_exact": {}, "entity_overlap": {},
              "references": [], "false_positives": []}
    for label in LABELS:
        gold = [s for s in record["spans"] if s["label"] == label]
        predicted = [s for s in prediction["spans"] if s["label"] == label]
        keys = {(s["start"], s["end"]) for s in gold}
        exact = sum((p["start"], p["end"]) in keys for p in predicted)
        overlap = _matching(gold, predicted, _overlap)
        for name, tp in (("entity_exact", exact), ("entity_overlap", overlap)):
            result[name][label] = _metrics(tp, len(predicted) - tp, len(gold) - tp)
        result["references"].extend(_reference_detail(text, g, predicted, gold) for g in gold)
        for p in predicted:
            if (p["start"], p["end"]) not in keys:
                touching = [g for g in gold if _overlap(g, p)]
                result["false_positives"].append({**_interval(p),
                    "categories": ["boundary_mismatch" if touching else "false_positive"],
                    "matching_intervals": [_interval(g) for g in touching]})
    reference = _union((s["start"], s["end"]) for s in record["spans"])
    masked = _union((s["start"], s["end"]) for s in prediction["spans"])
    count = _size(_intersection(reference, masked))
    result["masking"] = _masking(_size(reference), count, _size(masked) - count, _size(masked))
    result["coverage"] = _aggregate_coverage(result["references"])
    result["category_counts"] = _category_counts(result["references"], result["false_positives"])
    return result


def _aggregate_coverage(references):
    output = {}
    counts = ("reference_chars", "covered_chars", "reference_tokens",
              "fully_covered_tokens", "any_covered_tokens")
    ratios = (("char_fraction", "covered_chars", "reference_chars"),
              ("token_full_fraction", "fully_covered_tokens", "reference_tokens"),
              ("token_any_fraction", "any_covered_tokens", "reference_tokens"))
    for label in LABELS:
        rows = [r["coverage"] for r in references if r["label"] == label]
        total = {key: sum(row[key] for row in rows) for key in counts}
        total["support"] = len(rows)
        total["token_macro_support"] = sum(row["reference_tokens"] > 0 for row in rows)
        total["micro"] = {name: _ratio(total[num], total[den]) for name, num, den in ratios}
        total["macro"] = {}
        for name, _, _ in ratios:
            values = [row[name] for row in rows if row[name] is not None]
            total["macro"][name] = _ratio(sum(values), len(values))
        output[label] = total
    return output


def _category_counts(references, false_positives):
    # Keep reference error events separate from strict prediction FP events.
    return {label: {"reference": dict(sorted(Counter(
                c for row in references if row["label"] == label for c in row["categories"]).items())),
                    "prediction": dict(sorted(Counter(
                c for row in false_positives if row["label"] == label for c in row["categories"]).items()))}
            for label in LABELS}


def aggregate_rows(rows) -> dict:
    """Aggregate analyze_document rows, recomputing rates from raw supports.

    Intended for trusted rows produced by this module, not arbitrary JSON input.
    Empty input is valid; all ratios with zero support are None.
    """
    rows = list(rows)
    ids = [row["doc_id"] for row in rows]
    if len(ids) != len(set(ids)):
        _fail("duplicate_analysis_id")
    references = [ref for row in rows for ref in row["references"]]
    false_positives = [p for row in rows for p in row["false_positives"]]
    result = {"documents": len(rows), "coverage": _aggregate_coverage(references),
              "category_counts": _category_counts(references, false_positives)}
    for name in ("entity_exact", "entity_overlap"):
        result[name] = {label: _metrics(*(sum(row[name][label][key] for row in rows)
                                         for key in ("tp", "fp", "fn"))) for label in LABELS}
    result["masking"] = _masking(*(sum(row["masking"][key] for row in rows) for key in (
        "reference_sensitive_chars", "masked_reference", "predicted_mask_chars_outside_reference",
        "predicted_mask_chars")))
    return result


def evaluate_documents(records, predictions) -> dict:
    """Analyze loaded row lists, requiring exactly the same unique document IDs."""
    if not isinstance(records, list) or not isinstance(predictions, list):
        _fail("records_and_predictions_must_be_lists")
    indexes = []
    for source, prefix in ((records, "reference"), (predictions, "prediction")):
        index = {}
        for row in source:
            if not isinstance(row, dict):
                _fail(prefix + "_record")
            doc_id = row.get("doc_id")
            if not isinstance(doc_id, str) or not doc_id:
                _fail(prefix + "_id")
            if doc_id in index:
                _fail("duplicate_" + prefix + "_id")
            index[doc_id] = row
        indexes.append(index)
    gold, predicted = indexes
    if predicted.keys() - gold.keys():
        _fail("extra_prediction_id")
    if gold.keys() - predicted.keys():
        _fail("missing_prediction_id")
    rows = [analyze_document(record, predicted[record["doc_id"]]) for record in records]
    return {"schema_version": 1, "documents": rows, "summary": aggregate_rows(rows)}
