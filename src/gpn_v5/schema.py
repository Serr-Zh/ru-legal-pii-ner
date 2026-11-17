"""JSON-serializable structural schema; cross-record rules live in validate."""

LABELS = ("PERSON", "ADDRESS")
COMPONENT_LABELS = (
    "POSTCODE", "COUNTRY", "REGION", "DISTRICT", "CITY", "STREET", "HOUSE",
    "BUILDING", "CORPUS", "ROOM", "APARTMENT",
)
SPLITS = ("train", "dev", "test", "unassigned")
STATUSES = ("pending_human_review", "needs_revision", "human_verified")

COMPONENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["start", "end", "label", "text"],
    "properties": {
        "start": {"type": "integer", "minimum": 0},
        "end": {"type": "integer", "minimum": 1},
        "label": {"enum": list(COMPONENT_LABELS)},
        "text": {"type": "string", "minLength": 1},
    },
}

SPAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["start", "end", "label", "text"],
    "properties": {
        **COMPONENT_SCHEMA["properties"],
        "label": {"enum": list(LABELS)},
        "components": {"type": "array", "items": COMPONENT_SCHEMA},
    },
    "if": {"properties": {"label": {"const": "PERSON"}}},
    "then": {"not": {"required": ["components"]}},
}

_NONEMPTY = {"type": "string", "minLength": 1, "pattern": r"\S"}
_PROPERTIES = {
    **{key: dict(_NONEMPTY) for key in (
        "doc_id", "source", "source_revision", "source_group", "family_id", "license"
    )},
    "text": {"type": "string", "minLength": 1},
    "spans": {"type": "array", "items": SPAN_SCHEMA},
    "has_pii": {"type": "boolean"},
    "synthetic": {"type": "boolean"},
    "split": {"enum": list(SPLITS)},
    "verification_status": {"enum": list(STATUSES)},
    "reviewer": {"type": ["string", "null"]},
    "review_pass": {"type": "integer", "minimum": 0},
    "notes": {"type": "string"},
    "annotation_scope": {"const": "full"},
    "annotated_labels": {
        "type": "array", "items": {"enum": list(LABELS)}, "uniqueItems": True,
    },
    "fully_annotated": {"type": "boolean"},
    "auto_status": {"enum": ["silver_auto", "needs_review"]},
    "auto_reasons": {"type": "array", "items": {"type": "string"}},
    "template_id": dict(_NONEMPTY),
    "seed": {"type": "integer"},
    "source_object_ids": {"type": "array", "items": dict(_NONEMPTY), "uniqueItems": True},
    "provenance": {"type": "object"},
}

JSON_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "V5 fully scoped PERSON/ADDRESS annotation record",
    "type": "object",
    "additionalProperties": False,
    "required": [key for key in _PROPERTIES if key not in {
        "provenance", "auto_status", "auto_reasons", "template_id", "seed", "source_object_ids"}],
    "properties": _PROPERTIES,
    "allOf": [{
        "if": {"properties": {"verification_status": {"const": "human_verified"}}},
        "then": {"required": ["provenance"], "properties": {
            "reviewer": dict(_NONEMPTY),
            "review_pass": {"type": "integer", "minimum": 1},
            "fully_annotated": {"const": True},
            "annotated_labels": {"minItems": 2, "maxItems": 2},
            "provenance": {
                "required": ["review_fingerprint"],
                "properties": {"review_fingerprint": {
                    "type": "string", "pattern": "^[0-9a-f]{64}$",
                }},
            },
        }},
    }],
}
