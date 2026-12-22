"""Exact Python-offset BIO preflight; a partial label is not the O class."""

IGNORE = -100
BACKGROUND = -101
NATIVE = {'PERSON': 'PER', 'ADDRESS': 'ADDRESS'}


def align(text, spans, offsets, labels):
    """Align a whole token stream; callers assign supervision to windows later."""
    encoded, current = [], []
    end = 0
    for span in spans:
        a, b, label = span['start'], span['end'], span['label']
        if (label not in NATIVE or type(a) is not int or type(b) is not int
                or not end <= a < b <= len(text) or text[a:b] != span['text']):
            raise ValueError('invalid_reference_span')
        current.append([a, b, NATIVE[label], []])
        end = b
    end, i = 0, 0
    for j, (a, b) in enumerate(offsets):
        if a == b == 0:
            encoded.append(IGNORE)
            continue
        if type(a) is not int or type(b) is not int or not end <= a < b <= len(text):
            raise ValueError('invalid_token_offsets')
        end = b
        while i < len(current) and current[i][1] <= a:
            i += 1
        encoded.append(BACKGROUND)
        k = i
        while k < len(current) and current[k][0] < b:
            current[k][3].append((j, a, b))
            encoded[j] = IGNORE
            k += 1
    unresolved = []
    for a, b, kind, covered in current:
        if (not covered or covered[0][1] != a or covered[-1][2] != b
                or any(text[prev[2]:nxt[1]].strip() for prev, nxt in zip(covered, covered[1:]))):
            unresolved.append((a, b, kind))
            continue
        for index, (j, _, _) in enumerate(covered):
            encoded[j] = labels[('I-' if index else 'B-') + kind]
    return encoded, unresolved


def owner_windows(windows, spans):
    """Return the unique whole-entity owner per span, or None for explicit handling."""
    result = []
    for a, b in spans:
        choices = [(min(a - start, end - b), -i) for i, (start, end) in enumerate(windows)
                   if start <= a < b <= end]
        result.append(-max(choices)[1] if choices else None)
    return result
