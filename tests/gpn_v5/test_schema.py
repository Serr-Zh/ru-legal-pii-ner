"""Synthetic-only tests for V5 data integrity and freeze boundaries."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from src.gpn_v5.integrity import annotation_fingerprint
from src.gpn_v5.schema import COMPONENT_LABELS, JSON_SCHEMA
from src.gpn_v5.validate import (
    check_frozen, freeze_dataset, load_jsonl, main, validate_records,
)


def record(number=1, reviewed=False):
    text = "Person" + str(number) + " lives at Road 7."
    row = {
        "doc_id": "doc-" + str(number), "text": text,
        "spans": [{"start": 0, "end": 7, "label": "PERSON", "text": text[:7]}],
        "has_pii": True, "source": "authored", "source_revision": "v1",
        "source_group": "group-" + str(number), "family_id": "family-" + str(number),
        "synthetic": True, "license": "CC0-1.0", "split": "test",
        "verification_status": "human_verified" if reviewed else "pending_human_review",
        "reviewer": "reviewer" if reviewed else "", "review_pass": 1 if reviewed else 0,
        "notes": "", "annotation_scope": "full", "annotated_labels": ["PERSON", "ADDRESS"],
        "fully_annotated": True, "provenance": {"version": 1},
    }
    if reviewed:
        row["provenance"]["review_fingerprint"] = annotation_fingerprint(row)
    return row


class SchemaTests(unittest.TestCase):
    def assert_invalid(self, rows, code=None, reviewed=False):
        result = validate_records(rows, require_reviewed=reviewed)
        self.assertFalse(result["valid"], result)
        if code:
            self.assertIn(code, [item["code"] for item in result["errors"]])
        self.assertNotIn("Person1", json.dumps(result))
        return result

    def test_schema_serializable_and_required_text(self):
        json.dumps(JSON_SCHEMA, allow_nan=False)
        self.assertIn("text", JSON_SCHEMA["properties"]["spans"]["items"]["required"])
        self.assertNotIn("provenance", JSON_SCHEMA["required"])

    def test_pending_structural_valid_not_reviewed(self):
        self.assertTrue(validate_records([record()])["valid"])
        self.assert_invalid([record()], "not_evaluation_ready", reviewed=True)
        row = record(reviewed=True)
        result = validate_records([row], True)
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["counts"]["evaluation_ready"], 1)

    def test_completion_and_coverage_gates(self):
        for field, value in (("fully_annotated", False), ("annotation_scope", "partial"),
                             ("annotated_labels", ["PERSON"]),
                             ("verification_status", "needs_revision")):
            with self.subTest(field=field):
                row = record(reviewed=True)
                row[field] = value
                self.assert_invalid([row], "not_evaluation_ready", reviewed=True)

    def test_human_review_metadata(self):
        for key, value in (("reviewer", "  "), ("reviewer", None), ("review_pass", 0), ("review_pass", True)):
            row = record(reviewed=True)
            row[key] = value
            self.assert_invalid([row])

    def test_pending_null_reviewer(self):
        row = record()
        row["reviewer"] = None
        self.assertTrue(validate_records([row])["valid"])

    def test_human_verified_requires_complete_coverage(self):
        properties = JSON_SCHEMA["allOf"][0]["then"]["properties"]
        self.assertEqual(properties["fully_annotated"], {"const": True})
        self.assertEqual(properties["annotated_labels"], {"minItems": 2, "maxItems": 2})
        for key, value in (("fully_annotated", False), ("annotated_labels", ["PERSON"]),
                           ("annotated_labels", ["ADDRESS"]), ("annotated_labels", [])):
            with self.subTest(field=key, value=value):
                row = record(reviewed=True)
                row[key] = value
                self.assert_invalid([row], "human_review_incomplete_annotation")

    def test_verified_fingerprint_required(self):
        for value in (None, True, 1, [], {}, "", "0" * 64):
            with self.subTest(value=value):
                row = record(reviewed=True)
                row["provenance"]["review_fingerprint"] = value
                result = self.assert_invalid([row])
                self.assertEqual(result["counts"]["evaluation_ready"], 0)
        row = record(reviewed=True)
        del row["provenance"]["review_fingerprint"]
        self.assert_invalid([row], "invalid_review_fingerprint")
        del row["provenance"]
        self.assert_invalid([row], "invalid_review_fingerprint")
        conditional = JSON_SCHEMA["allOf"][0]["then"]
        self.assertIn("provenance", conditional["required"])
        self.assertIn("review_fingerprint", conditional["properties"]["provenance"]["required"])

    def test_verified_fingerprint_tamper_invalidation(self):
        for kind in ("content", "spans", "split", "provenance"):
            with self.subTest(kind=kind):
                row = record(reviewed=True)
                if kind == "content":
                    row["text"] += " Additional sentence."
                elif kind == "spans":
                    row["spans"][0].update(end=6, text=row["text"][:6])
                elif kind == "split":
                    row["split"] = "train"
                else:
                    row["provenance"]["version"] = 2
                original = copy.deepcopy(row)
                result = self.assert_invalid([row], "stale_review_fingerprint")
                self.assertEqual(result["counts"]["evaluation_ready"], 0)
                self.assertEqual(row, original)
                # Simulate a new review explicitly capturing the current content.
                row["provenance"]["review_fingerprint"] = annotation_fingerprint(row)
                self.assertTrue(validate_records([row], True)["valid"])

    def test_review_metadata_excluded_from_annotation_fingerprint(self):
        row = record(reviewed=True)
        fingerprint = row["provenance"]["review_fingerprint"]
        row.update(reviewer="second reviewer", review_pass=2, notes="Review note")
        self.assertEqual(annotation_fingerprint(row), fingerprint)
        self.assertTrue(validate_records([row], True)["valid"])
        row["verification_status"] = "pending_human_review"
        self.assertEqual(annotation_fingerprint(row), fingerprint)
        del row["provenance"]["review_fingerprint"]
        self.assertTrue(validate_records([row])["valid"])

    def test_malformed_fingerprint_inputs_safe(self):
        for field, value in (("provenance", []), ("provenance", {"bad": object()}),
                             ("notes", object()), ("spans", {1, 2}),
                             ("provenance", {"review_fingerprint": "0" * 64, "bad": float("nan")})):
            with self.subTest(field=field):
                row = record(reviewed=True)
                row[field] = value
                self.assert_invalid([row])
        row = record(reviewed=True)
        row["provenance"]["cycle"] = row["provenance"]
        self.assert_invalid([row], "invalid_review_fingerprint")

    def test_required_metadata(self):
        for key in JSON_SCHEMA["required"]:
            row = record()
            del row[key]
            with self.subTest(field=key):
                self.assert_invalid([row], "missing_metadata")

    def test_strict_metadata_types(self):
        mutations = {"doc_id": 1, "source": [], "source_revision": " ",
                     "source_group": None, "family_id": {}, "license": False,
                     "synthetic": 1, "has_pii": 1, "fully_annotated": 1,
                     "split": [], "verification_status": {}, "reviewer": 1,
                     "review_pass": 1.0, "notes": [], "text": 3,
                     "annotated_labels": [["PERSON"]], "provenance": [],
                     "spans": {}, "unexpected": "secret"}
        for key, value in mutations.items():
            with self.subTest(field=key):
                row = record()
                row[key] = value
                self.assert_invalid([row])
        row = record()
        row["provenance"] = {"bad": float("nan")}
        self.assert_invalid([row], "invalid_provenance")

    def test_label_coverage(self):
        for labels in (["PERSON", "PERSON"], ["ORG"], [], "PERSON"):
            row = record()
            row["annotated_labels"] = labels
            self.assert_invalid([row])

    def test_parent_offsets(self):
        for start, end in ((True, 7), (0, True), (-1, 7), (0, 100), (7, 7),
                           (8, 7), (0.0, 7), ("0", 7)):
            with self.subTest(start=start, end=end):
                row = record()
                row["spans"][0].update(start=start, end=end)
                self.assert_invalid([row], "invalid_offsets")

    def test_unicode_python_slicing(self):
        row = record()
        row["text"] = "\U0001f600 \u0418\u0432\u0430\u043d"
        row["spans"] = [{"start": 2, "end": 6, "label": "PERSON", "text": row["text"][2:6]}]
        self.assertTrue(validate_records([row])["valid"])
        row["spans"][0]["text"] = "incorrect"
        self.assert_invalid([row], "span_text_mismatch")

    def test_missing_span_text_and_malformed_spans(self):
        for span in ({"start": 0, "end": 7, "label": "PERSON"}, [],
                     {"start": 0, "end": 7, "label": [], "text": "Person1"}):
            row = record()
            row["spans"] = [span]
            self.assert_invalid([row])

    def test_parent_overlap_and_adjacent(self):
        row = record()
        row["spans"].append(copy.deepcopy(row["spans"][0]))
        self.assert_invalid([row], "overlapping_parent_spans")
        row["spans"][1].update(start=7, end=8, text=" ")
        self.assertTrue(validate_records([row])["valid"])

    def test_address_components_absolute(self):
        row = record()
        start = row["text"].index("Road")
        address = {"start": start, "end": start + 6, "label": "ADDRESS", "text": "Road 7",
                   "components": [{"start": start, "end": start + 4,
                                   "label": "STREET", "text": "Road"}]}
        row["spans"].append(address)
        self.assertTrue(validate_records([row])["valid"])
        address["components"][0].update(start=0, end=7, text="Person1")
        self.assert_invalid([row], "component_outside_address")
        address["components"][0].update(start=True)
        self.assert_invalid([row], "invalid_offsets")
        address["components"] = "invalid"
        self.assert_invalid([row], "invalid_components")

    def test_component_vocabulary(self):
        expected = {"POSTCODE", "COUNTRY", "REGION", "DISTRICT", "CITY", "STREET",
                    "HOUSE", "BUILDING", "CORPUS", "ROOM", "APARTMENT"}
        schema = JSON_SCHEMA["properties"]["spans"]["items"]["properties"]["components"]["items"]
        self.assertEqual(set(COMPONENT_LABELS), expected)
        self.assertEqual(set(schema["properties"]["label"]["enum"]), expected)
        row = record()
        row["text"] = "Road 7"
        component = {"start": 0, "end": 4, "label": "STREET", "text": "Road"}
        row["spans"] = [{"start": 0, "end": 6, "label": "ADDRESS", "text": "Road 7",
                         "components": [component]}]
        for label in COMPONENT_LABELS:
            component["label"] = label
            self.assertTrue(validate_records([row])["valid"])
        for label in ("PERSON", "ADDRESS", "ZIP", "street", "", None, [], True):
            with self.subTest(label=label):
                component["label"] = label
                self.assert_invalid([row], "invalid_span_label")

    def test_components_nonoverlap_and_duplicates(self):
        row = record()
        row["text"] = "Road 7"
        first = {"start": 0, "end": 4, "label": "STREET", "text": "Road"}
        address = {"start": 0, "end": 6, "label": "ADDRESS", "text": "Road 7",
                   "components": [first, {"start": 5, "end": 6, "label": "HOUSE", "text": "7"}]}
        row["spans"] = [address]
        self.assertTrue(validate_records([row])["valid"])
        address["components"].reverse()
        self.assertTrue(validate_records([row])["valid"])
        for second in (copy.deepcopy(first),
                       {"start": 0, "end": 4, "label": "CITY", "text": "Road"},
                       {"start": 2, "end": 6, "label": "HOUSE", "text": "ad 7"},
                       {"start": 1, "end": 3, "label": "CITY", "text": "oa"}):
            with self.subTest(component=second):
                address["components"] = [first, second]
                self.assert_invalid([row], "overlapping_components")
        address["components"] = [first, {"start": 4, "end": 6, "label": "HOUSE", "text": " 7"}]
        self.assertTrue(validate_records([row])["valid"])

    def test_components_on_person_rejected(self):
        row = record()
        row["spans"][0]["components"] = []
        self.assert_invalid([row], "components_require_address")

    def test_negative(self):
        row = record()
        row["spans"] = []
        self.assert_invalid([row], "has_pii_mismatch")
        row["has_pii"] = False
        self.assertTrue(validate_records([row])["valid"])

    def test_duplicates(self):
        rows = [record(), record()]
        result = self.assert_invalid(rows)
        self.assertEqual({e["code"] for e in result["errors"]}, {"duplicate_doc_id", "duplicate_text"})

    def test_direct_and_connected_leakage(self):
        for field in ("source_group", "family_id"):
            rows = [record(1), record(2)]
            rows[1][field] = rows[0][field]
            rows[1]["split"] = "train"
            self.assert_invalid(rows, "group_split_leakage")
        rows = [record(1), record(2), record(3)]
        rows[0]["split"] = "train"
        rows[1]["split"] = "unassigned"
        rows[1]["source_group"] = rows[0]["source_group"]
        rows[2]["family_id"] = rows[1]["family_id"]
        result = self.assert_invalid(rows, "group_split_leakage")
        self.assertEqual(len(result["errors"]), 3)
        rows[2]["split"] = "train"
        self.assertTrue(validate_records(rows)["valid"])

    def test_invalid_root_and_no_mutation(self):
        self.assert_invalid({})
        self.assert_invalid([None])
        rows = [record()]
        original = copy.deepcopy(rows)
        validate_records(rows)
        self.assertEqual(rows, original)


class FileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "data.jsonl"
        self.manifest = Path(self.temp.name) / "frozen.json"

    def write_rows(self, rows):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_load_strict_safe(self):
        self.write_rows([record()])
        self.assertEqual(load_jsonl(self.path), [record()])
        for payload in (b'{"text":"PRIVATE",}', b'{"a":1,"a":2}', b'NaN',
                        b'[]', b'\xff', b'\n', b'{}\n\n'):
            self.path.write_bytes(payload)
            with self.subTest(payload=payload), self.assertRaises(ValueError) as caught:
                load_jsonl(self.path)
            self.assertNotIn("PRIVATE", str(caught.exception))
        with self.assertRaises(ValueError):
            load_jsonl(self.path.parent / "missing")

    def test_freeze_roundtrip_and_no_overwrite(self):
        self.write_rows([record(1, True), record(2, True)])
        manifest = freeze_dataset(self.path, self.manifest)
        self.assertEqual(manifest["record_count"], 2)
        self.assertTrue(check_frozen(self.path, self.manifest)["valid"])
        self.assertNotIn("Person", self.manifest.read_text(encoding="utf-8"))
        original = self.manifest.read_bytes()
        with self.assertRaisesRegex(ValueError, "manifest_already_exists"):
            freeze_dataset(self.path, self.manifest)
        self.assertEqual(original, self.manifest.read_bytes())

    def test_freeze_gates(self):
        pending = record()
        train = record(reviewed=True)
        train["split"] = "train"
        incomplete = record(reviewed=True)
        incomplete["fully_annotated"] = False
        for rows in ([], [pending], [train], [incomplete]):
            self.write_rows(rows)
            with self.subTest(rows=len(rows)), self.assertRaisesRegex(ValueError, "freeze_requires_reviewed_test"):
                freeze_dataset(self.path, self.manifest)
            self.assertFalse(self.manifest.exists())

    def test_frozen_bytes_order_content_identity(self):
        rows = [record(1, True), record(2, True)]
        self.write_rows(rows)
        freeze_dataset(self.path, self.manifest)
        original = self.path.read_bytes()
        variants = [list(reversed(rows)), [rows[0]], [record(1, True), record(3, True)]]
        modified = copy.deepcopy(rows)
        modified[0]["notes"] = "changed review note"
        variants.append(modified)
        for variant in variants:
            self.write_rows(variant)
            self.assertFalse(check_frozen(self.path, self.manifest)["valid"])
        self.path.write_bytes(original.replace(b'": ', b'":  '))
        self.assertFalse(check_frozen(self.path, self.manifest)["valid"])
        self.path.write_bytes(original)
        self.assertTrue(check_frozen(self.path, self.manifest)["valid"])

    def test_frozen_mutated_record_revalidated(self):
        row = record(reviewed=True)
        self.write_rows([row])
        freeze_dataset(self.path, self.manifest)
        row["spans"][0]["text"] = "wrong"
        self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "freeze_requires_reviewed_test"):
            check_frozen(self.path, self.manifest)

    def test_freeze_rejects_stale_or_missing_approval(self):
        for kind in ("stale", "missing"):
            with self.subTest(kind=kind):
                row = record(reviewed=True)
                if kind == "stale":
                    row["text"] += " Extra."
                else:
                    del row["provenance"]["review_fingerprint"]
                self.write_rows([row])
                with self.assertRaisesRegex(ValueError, "freeze_requires_reviewed_test"):
                    freeze_dataset(self.path, self.manifest)
                self.assertFalse(self.manifest.exists())

    def test_manifest_mutation(self):
        self.write_rows([record(reviewed=True)])
        freeze_dataset(self.path, self.manifest)
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        manifest["record_count"] = True
        self.manifest.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertFalse(check_frozen(self.path, self.manifest)["valid"])
        manifest["record_count"] = 1
        manifest["set_sha256"] = "0" * 64
        self.manifest.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertFalse(check_frozen(self.path, self.manifest)["valid"])
        self.manifest.write_text("PRIVATE invalid json", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid_manifest"):
            check_frozen(self.path, self.manifest)

    def test_cli(self):
        self.write_rows([record()])
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.assertEqual(main([str(self.path)]), 0)
            self.assertEqual(main([str(self.path), "--require-reviewed"]), 1)
        self.assertNotIn("Person1", stream.getvalue())
        schema_path = self.path.parent / "schema.json"
        self.assertEqual(main(["--write-schema", str(schema_path)]), 0)
        self.assertEqual(json.loads(schema_path.read_text()), JSON_SCHEMA)
        self.write_rows([record(reviewed=True)])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main([str(self.path), "--freeze", str(self.manifest)]), 0)
            self.assertEqual(main([str(self.path), "--check-frozen", str(self.manifest)]), 0)


if __name__ == "__main__":
    unittest.main()
