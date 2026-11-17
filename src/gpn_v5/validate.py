"""Strict stdlib validator and byte-preserving reviewed-test freeze CLI.

Errors contain only fixed codes and numeric locations, never input values.
Component offsets are absolute Python character offsets in the original text.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .integrity import annotation_fingerprint
from .schema import COMPONENT_LABELS, JSON_SCHEMA, LABELS, SPLITS, STATUSES


def _json_value(value: Any) -> bool:
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_json_value(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _json_value(item) for key, item in value.items())
    return False


def validate_records(records: Any, require_reviewed: bool = False) -> dict:
    """Validate records without modifying them or disclosing their contents."""
    errors = []
    counts = {"records": 0, "spans": 0, "evaluation_ready": 0,
              "splits": {key: 0 for key in SPLITS},
              "statuses": {key: 0 for key in STATUSES}}

    def error(code, record=None, span=None, component=None):
        item = {"code": code}
        for key, value in (("record", record), ("span", span), ("component", component)):
            if value is not None:
                item[key] = value
        errors.append(item)

    if type(records) is not list:
        error("records_not_list")
        return {"valid": False, "errors": errors, "counts": counts}
    counts["records"] = len(records)
    ids, texts, group_splits = {}, {}, {}
    required = set(JSON_SCHEMA["required"])
    allowed = set(JSON_SCHEMA["properties"])
    for index, record in enumerate(records):
        before = len(errors)
        if type(record) is not dict:
            error("record_not_object", index)
            continue
        if not required.issubset(record):
            error("missing_metadata", index)
        if set(record) - allowed:
            error("unknown_metadata", index)
        if "template_id" in record and (type(record["template_id"]) is not str or not record["template_id"].strip()):
            error("invalid_template_id", index)
        if "seed" in record and type(record["seed"]) is not int:
            error("invalid_seed", index)
        if "source_object_ids" in record and (
                type(record["source_object_ids"]) is not list
                or any(type(value) is not str or not value.strip() for value in record["source_object_ids"])
                or len(set(value for value in record["source_object_ids"] if type(value) is str))
                   != len(record["source_object_ids"])):
            error("invalid_source_object_ids", index)
        for key in ("doc_id", "source", "source_revision", "source_group", "family_id", "license"):
            value = record.get(key)
            if type(value) is not str or not value.strip():
                error("invalid_" + key, index)
        if type(record.get("notes")) is not str:
            error("invalid_notes", index)
        if record.get("reviewer") is not None and type(record["reviewer"]) is not str:
            error("invalid_reviewer", index)
        for key in ("synthetic", "has_pii", "fully_annotated"):
            if type(record.get(key)) is not bool:
                error("invalid_" + key, index)
        review_pass = record.get("review_pass")
        if type(review_pass) is not int or review_pass < 0:
            error("invalid_review_pass", index)
        try:
            provenance_valid = (type(record.get("provenance")) is dict
                                and _json_value(record["provenance"]))
        except RecursionError:
            provenance_valid = False
        if "provenance" in record and not provenance_valid:
            error("invalid_provenance", index)
        split, status = record.get("split"), record.get("verification_status")
        if type(split) is not str or split not in SPLITS:
            error("invalid_split", index)
        else:
            counts["splits"][split] += 1
        if type(status) is not str or status not in STATUSES:
            error("invalid_verification_status", index)
        else:
            counts["statuses"][status] += 1
        if record.get("annotation_scope") != "full":
            error("invalid_annotation_scope", index)
        labels = record.get("annotated_labels")
        labels_valid = (type(labels) is list and all(type(v) is str and v in LABELS for v in labels)
                        and len(set(labels)) == len(labels))
        if not labels_valid:
            error("invalid_annotated_labels", index)
        if status == "human_verified":
            if type(record.get("reviewer")) is not str or not record["reviewer"].strip():
                error("human_review_missing_reviewer", index)
            if type(review_pass) is not int or review_pass < 1:
                error("human_review_missing_pass", index)
            if record.get("fully_annotated") is not True or not labels_valid or set(labels) != set(LABELS):
                error("human_review_incomplete_annotation", index)
            fingerprint = record["provenance"].get("review_fingerprint") if provenance_valid else None
            if type(fingerprint) is not str:
                error("invalid_review_fingerprint", index)
            else:
                try:
                    if not _json_value(record):
                        error("invalid_review_fingerprint_input", index)
                    elif fingerprint != annotation_fingerprint(record):
                        error("stale_review_fingerprint", index)
                except (ValueError, TypeError, RecursionError):
                    error("invalid_review_fingerprint_input", index)
        ready = (status == "human_verified" and record.get("annotation_scope") == "full"
                 and labels_valid and set(labels) == set(LABELS)
                 and record.get("fully_annotated") is True)
        if require_reviewed and not ready:
            error("not_evaluation_ready", index)
        for field, seen in (("doc_id", ids), ("text", texts)):
            value = record.get(field)
            if type(value) is str:
                if value in seen:
                    error("duplicate_" + field, index)
                seen[value] = index
        # Group identifiers are namespaced: equal family/source strings alone do
        # not imply a link, but each row links its two groups transitively.
        for field in ("source_group", "family_id"):
            value = record.get(field)
            if type(value) is str and type(split) is str and split in SPLITS:
                group_splits.setdefault((field, value), []).append((index, split))
        text = record.get("text")
        if type(text) is not str or not text:
            error("invalid_text", index)
            text = ""
        spans = record.get("spans")
        if type(spans) is not list:
            error("invalid_spans", index)
            continue
        counts["spans"] += len(spans)
        if type(record.get("has_pii")) is bool and record["has_pii"] != bool(spans):
            error("has_pii_mismatch", index)
        intervals = []
        for si, span in enumerate(spans):
            def check_span(item, ci=None, parent=None):
                if type(item) is not dict:
                    error("span_not_object", index, si, ci)
                    return None
                keys = {"start", "end", "label", "text"}
                if not keys.issubset(item) or set(item) - (keys | ({"components"} if ci is None else set())):
                    error("invalid_span_fields", index, si, ci)
                label = item.get("label")
                vocabulary = LABELS if ci is None else COMPONENT_LABELS
                if type(label) is not str or label not in vocabulary:
                    error("invalid_span_label", index, si, ci)
                if ci is None and labels_valid and label not in labels:
                    error("span_label_not_annotated", index, si)
                start, end = item.get("start"), item.get("end")
                if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                    error("invalid_offsets", index, si, ci)
                    return None
                if type(item.get("text")) is not str or item["text"] != text[start:end]:
                    error("span_text_mismatch", index, si, ci)
                if parent is not None and not parent[0] <= start < end <= parent[1]:
                    error("component_outside_address", index, si, ci)
                return start, end

            interval = check_span(span)
            if interval is not None:
                intervals.append(interval)
            if type(span) is dict and "components" in span:
                if span.get("label") != "ADDRESS":
                    error("components_require_address", index, si)
                components = span["components"]
                if type(components) is not list:
                    error("invalid_components", index, si)
                else:
                    component_intervals = []
                    for ci, component in enumerate(components):
                        component_interval = check_span(component, ci, interval)
                        if component_interval is not None:
                            component_intervals.append(component_interval)
                    component_intervals.sort()
                    if any(right[0] < left[1] for left, right in
                           zip(component_intervals, component_intervals[1:])):
                        error("overlapping_components", index, si)
        intervals.sort()
        if any(right[0] < left[1] for left, right in zip(intervals, intervals[1:])):
            error("overlapping_parent_spans", index)
        if ready and len(errors) == before:
            counts["evaluation_ready"] += 1
    # Union-find detects even indirect group links through unassigned records.
    parents = list(range(len(records)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for members in group_splits.values():
        for index, _ in members[1:]:
            parents[root(index)] = root(members[0][0])
    connected = {}
    for index, record in enumerate(records):
        if type(record) is dict and type(record.get("split")) is str and record["split"] in SPLITS:
            connected.setdefault(root(index), []).append((index, record["split"]))
    for members in connected.values():
        assigned = {split for _, split in members if split != "unassigned"}
        if len(assigned) > 1:
            for index, _ in members:
                error("group_split_leakage", index)
    return {"valid": not errors, "errors": errors, "counts": counts}


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("nonfinite_json_number")


def _decode(raw):
    return json.loads(raw, object_pairs_hook=_pairs, parse_constant=_reject_constant)


def _load_bytes(path):
    try:
        return Path(path).read_bytes()
    except (OSError, ValueError):
        raise ValueError("input_read_failed") from None


def _parse_jsonl(raw):
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeError:
        raise ValueError("invalid_utf8") from None
    records = []
    for index, line in enumerate(lines):
        try:
            record = _decode(line)
        except (ValueError, RecursionError):
            raise ValueError("invalid_jsonl_line_" + str(index + 1)) from None
        if type(record) is not dict:
            raise ValueError("nonobject_jsonl_line_" + str(index + 1)) from None
        records.append(record)
    return records


def load_jsonl(path):
    """Read strict UTF-8 JSONL; failures are safe ValueError codes."""
    return _parse_jsonl(_load_bytes(path))


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("ascii")


def _manifest(raw):
    records = _parse_jsonl(raw)
    audit = validate_records(records, require_reviewed=True)
    if not audit["valid"] or not records or any(row["split"] != "test" for row in records):
        raise ValueError("freeze_requires_reviewed_test")
    entries = [{"doc_id_sha256": _hash(row["doc_id"].encode("utf-8")),
                "record_sha256": _hash(_canonical(row))} for row in records]
    return {"format": "gpn_v5_frozen_test_v1", "sha256": _hash(raw),
            "byte_count": len(raw), "record_count": len(records), "records": entries,
            "set_sha256": _hash(_canonical(sorted(entries, key=lambda row: row["doc_id_sha256"])))}


def freeze_dataset(path, manifest_path):
    """Exclusively create a hash-only manifest for a nonempty reviewed test set."""
    manifest = _manifest(_load_bytes(path))
    try:
        with Path(manifest_path).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    except FileExistsError:
        raise ValueError("manifest_already_exists") from None
    except (OSError, ValueError):
        raise ValueError("manifest_write_failed") from None
    return manifest


def check_frozen(path, manifest_path):
    """Compare bytes, ordered record hashes, and unordered set identity."""
    try:
        saved = _decode(_load_bytes(manifest_path).decode("utf-8"))
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError("invalid_manifest") from None
    current = _manifest(_load_bytes(path))
    if type(saved) is not dict or _canonical(saved) != _canonical(current):
        return {"valid": False, "errors": [{"code": "frozen_manifest_mismatch"}],
                "counts": {"records": current["record_count"]}}
    return {"valid": True, "errors": [], "counts": {"records": current["record_count"]}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?")
    parser.add_argument("--require-reviewed", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", metavar="MANIFEST")
    mode.add_argument("--check-frozen", metavar="MANIFEST")
    parser.add_argument("--write-schema", metavar="PATH")
    args = parser.parse_args(argv)
    if not args.path and (not args.write_schema or args.freeze or args.check_frozen):
        parser.error("PATH is required for validation or freezing")
    try:
        if args.write_schema:
            with Path(args.write_schema).open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(JSON_SCHEMA, indent=2) + "\n")
        if not args.path:
            return 0
        if args.freeze:
            manifest = freeze_dataset(args.path, args.freeze)
            result = {"valid": True, "errors": [], "counts": {"records": manifest["record_count"]}}
        elif args.check_frozen:
            result = check_frozen(args.path, args.check_frozen)
        else:
            result = validate_records(load_jsonl(args.path), args.require_reviewed)
    except (ValueError, OSError, RecursionError):
        result = {"valid": False, "errors": [{"code": "input_or_operation_failed"}], "counts": {}}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
