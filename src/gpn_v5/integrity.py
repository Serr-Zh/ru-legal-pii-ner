"""Canonical annotation and review-state fingerprints shared by review and validation."""
import copy
import hashlib
import json


def annotation_fingerprint(record):
    core = {key: value for key, value in record.items()
            if key not in {'verification_status', 'reviewer', 'review_pass', 'notes'}}
    core = copy.deepcopy(core)
    core.get('provenance', {}).pop('review_fingerprint', None)
    return hashlib.sha256(json.dumps(core, ensure_ascii=True, sort_keys=True,
                                    separators=(',', ':')).encode('ascii')).hexdigest()


def review_state_fingerprint(record):
    state = {key: record.get(key) for key in ('verification_status', 'reviewer', 'review_pass', 'notes')}
    state['annotation_fingerprint'] = annotation_fingerprint(record)
    return hashlib.sha256(json.dumps(state, ensure_ascii=True, sort_keys=True,
                                    separators=(',', ':')).encode('ascii')).hexdigest()
