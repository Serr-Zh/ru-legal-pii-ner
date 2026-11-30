"""Partial-label loss for a corpus with complete PERSON/ADDRESS labels only."""
from .bio import BACKGROUND, IGNORE, NATIVE


def partial_loss(logits, labels, id2label):
    import torch
    import torch.nn.functional as F

    if logits.shape[:-1] != labels.shape or labels.dtype != torch.long or sorted(id2label) != list(range(logits.shape[-1])):
        raise ValueError('invalid_partial_loss_shape')
    target = {f'{bio}-{kind}' for bio in ('B', 'I') for kind in NATIVE.values()}
    background = [i for i, name in id2label.items() if name not in target]
    if len(background) != logits.shape[-1] - len(target) or 'O' not in id2label.values():
        raise ValueError('invalid_partial_label_map')
    exact, partial = labels >= 0, labels == BACKGROUND
    if (labels >= logits.shape[-1]).any() or ((labels < 0) & ~partial & (labels != IGNORE)).any():
        raise ValueError('invalid_partial_loss_label')
    count = int((exact | partial).sum())
    if not count:
        raise ValueError('no_supervised_tokens')
    value = logits.new_zeros(())
    if exact.any():
        value = value + F.cross_entropy(logits[exact], labels[exact], reduction='sum')
    if partial.any():
        values = logits[partial]
        value = value + (values.logsumexp(-1) - values[:, background].logsumexp(-1)).sum()
    return value / count


def collate(windows, pad_id, pad_type=0):
    import torch

    width = max(len(w['input_ids']) for w in windows)
    pads = {'input_ids': pad_id, 'attention_mask': 0, 'token_type_ids': pad_type, 'labels': IGNORE}
    result = {k: torch.tensor([w[k] + [pads[k]] * (width - len(w[k])) for w in windows], dtype=torch.long)
              for k in windows[0]}
    return {k: v for k, v in result.items() if k != 'labels'}, result['labels']
