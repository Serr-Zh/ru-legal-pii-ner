"""Local-only CPU BERT inference and auditable, experimental span assembly.

Scores are mean uncalibrated softmax probabilities, not PII confidence.
No model code is imported from a weights repository.
"""
from __future__ import annotations

import importlib.metadata
from pathlib import Path
import re
from typing import Any

from src.models.base import ModelUnavailableError, make_entity

ROOT = Path(__file__).resolve().parents[2]
MODEL_INFO = {
    'legal': {'repo': 'LLAIMlegal/ru-legal-ner',
              'revision': '924a4b1912ec6e55a4be959cab215ad8ff32a750',
              'weights_bytes': 116424620, 'version': '2.3', 'max_length': 384},
    'rubert': {'repo': 'redmadrobot-rnd/rubert-base-pii-ner',
               'revision': 'c802e8cd26f85d1cf920973ea6f83965a0618d63',
               'weights_bytes': 711022548, 'max_length': 512},
}
NAME_PARTS = {'FIRST_NAME', 'LAST_NAME', 'MIDDLE_NAME'}
ADDRESS_PARTS = {'COUNTRY', 'REGION', 'DISTRICT', 'CITY', 'STREET', 'HOUSE'}


def _span(text: str, start: int, end: int, native: str, score: float,
          label: str | None = None) -> dict:
    result = dict(make_entity(text, start, end, native))
    result.update(score=float(score), label=label or result['label'])
    return result


def select_window_tokens(windows: list[list[dict]]) -> list[dict]:
    """Same offset: prefer greatest distance from window edge, then first window.

    O tokens participate too, so overlap cannot glue entities across an O token.
    Special/padding tokens must already have been removed.
    """
    selected: dict[tuple[int, int], tuple[tuple[int, int], dict]] = {}
    for window_index, tokens in enumerate(windows):
        for index, token in enumerate(tokens):
            key = (token['start'], token['end'])
            rank = (min(index, len(tokens) - index - 1), -window_index)
            if key not in selected or rank > selected[key][0]:
                selected[key] = (rank, dict(token))
    return [value[1] for _, value in sorted(selected.items())]


def decode_tokens(text: str, tokens: list[dict]) -> list[dict]:
    """Decode BIO after overlap resolution; orphan I starts a new entity.

    Unlike the upstream greedy helper, retain orphan I evidence rather than
    silently discarding boundary predictions. Non-whitespace gaps break spans.
    """
    result: list[dict] = []
    current: list[dict] = []
    native = ''

    def flush() -> None:
        if current:
            entity = _span(text, current[0]['start'], current[-1]['end'], native,
                           sum(t['score'] for t in current) / len(current))
            entity['token_scores'] = [dict(t) for t in current]
            result.append(entity)
            current.clear()

    for token in tokens:
        start, end = token['start'], token['end']
        if not 0 <= start < end <= len(text):
            raise ValueError('Invalid token offsets')
        tag = token['raw_label']
        if tag == 'O':
            flush()
            continue
        prefix, separator, kind = tag.partition('-')
        if not separator or prefix not in {'B', 'I'} or not kind:
            raise ValueError('Expected native BIO labels')
        contiguous = (current and start >= current[-1]['end'] and
                      not text[current[-1]['end']:start].strip())
        if prefix == 'B' or kind != native or not contiguous:
            flush()
        native = kind
        current.append(token)
    flush()
    return result


def merge_touching_fragments(text: str, components: list[dict]) -> list[dict]:
    """Repair repeated-B midword fragmentation without changing native evidence.

    Only identical native labels with end == next start merge; even one space
    prevents merging. Retain original fragments and all available token scores.
    """
    ordered = sorted(components, key=lambda item: (item['start'], item['end']))
    merged = []
    index = 0
    while index < len(ordered):
        fragments = [ordered[index]]
        index += 1
        while (index < len(ordered)
               and fragments[-1]['end'] == ordered[index]['start']
               and fragments[-1]['raw_label'] == ordered[index]['raw_label']):
            fragments.append(ordered[index])
            index += 1
        entity = dict(fragments[0])
        if len(fragments) > 1:
            token_scores = [dict(token) for fragment in fragments
                            for token in fragment.get('token_scores', [])]
            # Actual decoder output always has token_scores; component-only
            # callers contribute one score per fragment as a fallback.
            scores = [token['score'] for fragment in fragments
                      for token in fragment.get('token_scores', [fragment])]
            entity.update(end=fragments[-1]['end'],
                          text=text[entity['start']:fragments[-1]['end']],
                          score=sum(scores) / len(scores),
                          merged_fragments=[dict(fragment) for fragment in fragments])
            if token_scores:
                entity['token_scores'] = token_scores
        merged.append(entity)
    return merged


def assemble_rubert(text: str, components: list[dict]) -> list[dict]:
    """Experimental FIO (any distinct-part order) and street+house chains.

    Name joins allow only 0..4 whitespace characters. Address joins allow only
    0..4 whitespace/comma characters; no guessed marker expansion. Thus an
    untagged house marker between STREET and HOUSE prevents assembly.
    Touching same-type fragments merge first; whitespace-separated repeated
    name parts split mentions. A bare city/country is never a full address.
    """
    ordered = merge_touching_fragments(text, components)
    assembled: list[dict] = []
    index = 0
    while index < len(ordered):
        first = ordered[index]
        kind = first['raw_label'].upper()
        parts = NAME_PARTS if kind in NAME_PARTS else ADDRESS_PARTS
        if kind not in parts:
            index += 1
            continue
        chain = [first]
        seen = {kind}
        next_index = index + 1
        while next_index < len(ordered):
            nxt = ordered[next_index]
            nxt_kind = nxt['raw_label'].upper()
            gap = text[chain[-1]['end']:nxt['start']]
            valid_gap = (len(gap) <= 4 and nxt['start'] >= chain[-1]['end'] and
                         (not gap.strip() if parts is NAME_PARTS else
                          re.fullmatch(r'[\s,]*', gap) is not None))
            if (nxt_kind not in parts or not valid_gap or
                    (parts is NAME_PARTS and nxt_kind in seen)):
                break
            chain.append(nxt)
            seen.add(nxt_kind)
            next_index += 1
        if parts is NAME_PARTS or {'STREET', 'HOUSE'} <= seen:
            label = 'PERSON' if parts is NAME_PARTS else 'ADDRESS'
            entity = _span(text, chain[0]['start'], chain[-1]['end'], label,
                           sum(c['score'] for c in chain) / len(chain))
            entity['assembled_components'] = [dict(c) for c in chain]
            assembled.append(entity)
        index = next_index
    return assembled


def postprocess_legal(text: str, entities: list[dict]) -> list[dict]:
    """Local PER/ADDRESS boundary port of the audited pinned LLAIM helper.

    Extend partial words to whitespace, capped by the next native span; trim
    non-address line breaks and trailing punctuation. Preserve single-letter
    uppercase PER initials and short ADDRESS abbreviation periods. Never run
    the remote helper. Raw predictions remain separately available.
    """
    ordered = sorted(entities, key=lambda item: (item['start'], item['end']))
    result = []
    for index, entity in enumerate(ordered):
        start, end = entity['start'], entity['end']
        cap = ordered[index + 1]['start'] if index + 1 < len(ordered) else len(text)
        if (end < len(text) and not text[end - 1].isspace()
                and not text[end].isspace()):
            boundary = end
            while boundary < len(text) and not text[boundary].isspace():
                boundary += 1
            end = max(end, min(boundary, cap))
        address = entity['raw_label'] == 'ADDRESS'
        if not address:
            newline = re.search(r'[\r\n\u2028\u2029]', text[start:end])
            if newline:
                end = start + newline.start()
        while end > start:
            char = text[end - 1]
            if char.isspace() or char in ',;:':
                end -= 1
            elif char == '.':
                word_match = re.search(r'([^\W\d_]+)$', text[start:end - 1], re.UNICODE)
                word = word_match.group(1) if word_match else ''
                initial = entity['raw_label'] == 'PER' and len(word) == 1 and word.isupper()
                abbreviation = address and 0 < len(word) <= 3
                if initial or abbreviation:
                    break
                end -= 1
            elif char == ')' and '(' not in text[start:end]:
                end -= 1
            else:
                break
        while start < end and text[start].isspace():
            start += 1
        if end - start >= 2 and entity['raw_label'] in {'PER', 'ADDRESS'}:
            updated = dict(entity)
            updated.update(start=start, end=end, text=text[start:end])
            updated['boundary_adjusted'] = (start, end) != (entity['start'], entity['end'])
            result.append(updated)
    return result


class HFAdapter:
    def __init__(self, model_key: str, weights_dir: Path = ROOT / 'weights' / 'gpn_v4',
                 backend: str = 'torch', quantized: bool = False):
        if model_key not in MODEL_INFO:
            raise ValueError('Unknown model_key; expected legal or rubert')
        if backend != 'torch':
            raise ValueError('Only torch CPU backend is implemented')
        self.model_key = model_key
        self.settings = dict(MODEL_INFO[model_key], backend=backend, quantized=quantized,
                             device='cpu', torch_threads=1, stride=128,
                             local_files_only=True, trust_remote_code=False,
                             use_safetensors=True, scores='uncalibrated_softmax')
        directory = Path(weights_dir)
        self.weights_path = directory if (directory / 'config.json').is_file() else directory / model_key
        if not (self.weights_path / 'config.json').is_file():
            raise ModelUnavailableError('Local model config is unavailable')
        try:
            import torch
            from transformers import BertForTokenClassification, BertTokenizerFast
        except ImportError as exc:
            raise ModelUnavailableError('torch/transformers dependency is unavailable') from exc
        self._torch = torch
        torch.set_num_threads(1)
        try:
            self.tokenizer = BertTokenizerFast.from_pretrained(
                str(self.weights_path), local_files_only=True, trust_remote_code=False)
            self.model = BertForTokenClassification.from_pretrained(
                str(self.weights_path), local_files_only=True, trust_remote_code=False,
                use_safetensors=True).to('cpu').eval()
        except (OSError, ValueError) as exc:
            raise ModelUnavailableError('Unable to load local standard BERT model') from exc
        if not self.tokenizer.is_fast or self.model.config.model_type != 'bert':
            raise ModelUnavailableError('A fast tokenizer and standard BERT model are required')
        self.id2label = {int(key): str(value) for key, value in self.model.config.id2label.items()}
        if any(label != 'O' and re.fullmatch(r'[BI]-.+', label) is None
               for label in self.id2label.values()):
            raise ModelUnavailableError('Model config does not declare native BIO labels')
        if quantized:
            self.model = torch.ao.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=False).eval()
            self.settings['quantization'] = 'dynamic_qint8_linear'

    def _forward(self, inputs: dict):
        """Override point for an externally prepared backend; returns CPU logits."""
        return self.model(**inputs).logits

    def metadata(self) -> dict:
        versions = {}
        for package in ('torch', 'transformers', 'tokenizers', 'safetensors'):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        return {'adapter': 'HFAdapter', 'model_key': self.model_key,
                'settings': dict(self.settings), 'versions': versions,
                'config': {'model_type': self.model.config.model_type,
                           'id2label': dict(self.id2label)},
                'postprocessing': 'audited_local_PER_ADDRESS_boundary_port' if self.model_key == 'legal'
                else 'experimental_touching_fragments_adjacent_components_v2'}

    def predict_details(self, text: str) -> dict[str, Any]:
        if not isinstance(text, str):
            raise TypeError('text must be str')
        windows = []
        if text:
            encoded = self.tokenizer(text, return_offsets_mapping=True,
                                     return_special_tokens_mask=True,
                                     return_overflowing_tokens=True, truncation=True,
                                     max_length=self.settings['max_length'], stride=128,
                                     padding=False)
            for index, offsets in enumerate(encoded['offset_mapping']):
                inputs = {key: self._torch.tensor([encoded[key][index]], device='cpu')
                          for key in ('input_ids', 'attention_mask', 'token_type_ids')
                          if key in encoded}
                with self._torch.inference_mode():
                    probabilities = self._torch.softmax(self._forward(inputs)[0], dim=-1)
                    scores, labels = probabilities.max(dim=-1)
                tokens = []
                for token_index, (start, end) in enumerate(offsets):
                    if end <= start or encoded['special_tokens_mask'][index][token_index]:
                        continue
                    tokens.append({'start': int(start), 'end': int(end),
                                   'score': float(scores[token_index].item()),
                                   'raw_label': self.id2label[int(labels[token_index].item())]})
                windows.append(tokens)
        tokens = select_window_tokens(windows)
        raw = decode_tokens(text, tokens)
        if self.model_key == 'legal':
            normalized = [dict(e) for e in raw if e['raw_label'] in {'PER', 'ADDRESS'}]
            assembled = []
            postprocessed = postprocess_legal(text, raw)
        else:
            normalized = [dict(e, label='PERSON') for e in raw
                          if e['raw_label'].upper() in NAME_PARTS]
            assembled = assemble_rubert(text, raw)
            postprocessed = assembled
        return {'raw': raw, 'normalized': normalized, 'components': raw,
                'assembled': assembled, 'postprocessed': postprocessed,
                'diagnostics': {'window_count': len(windows), 'unique_token_count': len(tokens),
                                'window_token_count': sum(map(len, windows)),
                                'raw_count': len(raw), 'normalized_count': len(normalized),
                                'postprocessed_count': len(postprocessed),
                                'overflow_enabled': True, 'silent_truncation': False}}

    def predict(self, text: str) -> list[dict]:
        return self.predict_details(text)['postprocessed']
