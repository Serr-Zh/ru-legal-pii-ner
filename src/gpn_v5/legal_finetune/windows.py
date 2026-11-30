"""Assign supervision once per original token, without splitting an entity's loss."""
from collections import Counter, defaultdict

from .bio import BACKGROUND, IGNORE, NATIVE, align, owner_windows


def prepare(tokenizer, row, labels, size=384, stride=128):
    text, spans = row['text'], row['spans']
    if not text.strip() or not 0 <= stride < size - tokenizer.num_special_tokens_to_add(pair=False):
        raise ValueError('invalid_training_input_or_window')
    whole = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    offsets = [tuple(o) for o in whole['offset_mapping']]
    tags, unresolved = align(text, spans, offsets, labels)
    exact = {tuple(o): (i, token) for i, (o, token) in enumerate(zip(offsets, whole['input_ids'], strict=True))}
    if len(exact) != len(offsets) or (0, 0) in exact:
        raise ValueError('non_unique_original_token_geometry')
    batch = tokenizer(text, max_length=size, stride=stride, truncation=True, return_offsets_mapping=True,
                      return_overflowing_tokens=True, return_special_tokens_mask=True)
    bounds, covering, windows = [], defaultdict(list), []
    for w, offsets_w in enumerate(batch['offset_mapping']):
        keys = [k for k in ('input_ids', 'attention_mask', 'token_type_ids') if k in batch]
        window = {k: batch[k][w] for k in keys}
        window['labels'] = [IGNORE] * len(offsets_w)
        positions = [pos for pos, special in enumerate(batch['special_tokens_mask'][w]) if not special]
        if not positions:
            raise ValueError('empty_training_window')
        bounds.append((offsets_w[positions[0]][0], offsets_w[positions[-1]][1]))
        indices = []
        for index, pos in enumerate(positions):
            origin, token = exact[tuple(offsets_w[pos])]
            if token != window['input_ids'][pos]:
                raise ValueError('window_token_changed')
            covering[origin].append((min(index, len(positions) - 1 - index), -w, pos))
            indices.append(origin)
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError('noncontiguous_training_window')
        windows.append(window)
    if set(covering) != set(range(len(offsets))):
        raise ValueError('training_window_silent_truncation')

    dropped = Counter('offset:' + kind for _, _, kind in unresolved)
    span_by_token = {}
    owned = 0
    unresolved_bounds = {(a, b) for a, b, _ in unresolved}
    for s, w in zip(spans, owner_windows(bounds, [(s['start'], s['end']) for s in spans]), strict=True):
        a, b = s['start'], s['end']
        if (a, b) in unresolved_bounds:
            continue
        if w is None:
            dropped['window:' + NATIVE[s['label']]] += 1
        else:
            owned += 1
        for j, (left, right) in enumerate(offsets):
            if a <= left < right <= b:
                span_by_token[j] = w
    full = row.get('fully_annotated') is True and set(row.get('annotated_labels', ())) == set(NATIVE)
    supervised = []
    for j, tag in enumerate(tags):
        if tag == IGNORE or tag == BACKGROUND and not full or j in span_by_token and span_by_token[j] is None:
            continue
        options = covering[j]
        _, neg_w, pos = max(x for x in options if j not in span_by_token or -x[1] == span_by_token[j])
        windows[-neg_w]['labels'][pos] = tag
        supervised.append((*offsets[j], tag))
    return windows, supervised, {'windows': len(windows), 'tokens': len(offsets), 'supervised_tokens': len(supervised),
                                 'duplicate_tokens_masked': sum(map(len, covering.values())) - len(offsets),
                                 'reference_entities': len(spans), 'owned_entities': owned, 'excluded_entities': dict(dropped)}
