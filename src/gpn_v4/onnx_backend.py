"""Local Legal BERT ONNX export and CPU inference; no downloads or remote code.

Importing this module does not import optional model/runtime dependencies.
Torch remains required for the inherited tensor construction and softmax, but
ORTAdapter never loads Torch model weights. Synthetic parity is not quality.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
from time import perf_counter
from types import SimpleNamespace

from src.gpn_v4.hf_adapter import HFAdapter, MODEL_INFO, ROOT
from src.models.base import ModelUnavailableError

INPUT_NAMES = ('input_ids', 'attention_mask', 'token_type_ids')
ONNX_DIR = ROOT / 'weights' / 'gpn_v4' / 'onnx_legal'
REPORT_PATH = ROOT / 'results' / 'gpn_v4' / 'onnx_export.json'
SYNTHETICS = (
    '\u0418\u0432\u0430\u043d \u041f\u0435\u0442\u0440\u043e\u0432 \u043f\u043e\u0434\u043f\u0438\u0441\u0430\u043b \u0430\u043a\u0442.',
    '\u0410\u0434\u0440\u0435\u0441: \u0433. \u041e\u043c\u0441\u043a, \u0443\u043b. \u041c\u0438\u0440\u0430, \u0434. 7.',
    '\u0414\u043e\u043a\u0443\u043c\u0435\u043d\u0442 \u043d\u0435 \u0441\u043e\u0434\u0435\u0440\u0436\u0438\u0442 \u043f\u043e\u0434\u043f\u0438\u0441\u0438.',
    ('\u0442\u0435\u043a\u0441\u0442 ' * 430) + '\u0418\u0432\u0430\u043d \u041f\u0435\u0442\u0440\u043e\u0432.',
)


def _artifact(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return {'path': path.relative_to(ROOT).as_posix(),
            'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def _versions() -> dict:
    versions = {}
    for name in ('torch', 'transformers', 'tokenizers', 'safetensors',
                 'numpy', 'onnx', 'onnxruntime'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _session(path: Path, threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=options,
                                providers=['CPUExecutionProvider'])


class ORTAdapter(HFAdapter):
    """Legal-only FP32/INT8 backend, sharing HF offsets/windows/decoding."""

    def __init__(self, quantized: bool = False, threads: int = 1):
        if type(quantized) is not bool:
            raise ValueError('quantized must be bool')
        if type(threads) is not int or threads < 1:
            raise ValueError('threads must be a positive integer')
        self.model_key = 'legal'
        self.weights_path = ROOT / 'weights' / 'gpn_v4' / 'legal'
        self.onnx_path = ONNX_DIR / ('model.int8.onnx' if quantized else 'model.fp32.onnx')
        if not self.onnx_path.is_file():
            raise ModelUnavailableError('Local Legal ONNX artifact is unavailable; export explicitly')
        try:
            import torch
            from transformers import BertConfig, BertTokenizerFast

            self._torch = torch
            torch.set_num_threads(1)
            config = BertConfig.from_pretrained(
                str(self.weights_path), local_files_only=True, trust_remote_code=False)
            self.tokenizer = BertTokenizerFast.from_pretrained(
                str(self.weights_path), local_files_only=True, trust_remote_code=False)
            self.session = _session(self.onnx_path, threads)
        except (ImportError, OSError, ValueError) as exc:
            raise ModelUnavailableError('Unable to load local Legal ONNX dependencies/artifact') from exc
        if config.model_type != 'bert' or not self.tokenizer.is_fast:
            raise ModelUnavailableError('A fast tokenizer and standard BERT config are required')
        self.id2label = {int(key): str(value) for key, value in config.id2label.items()}
        if any(label != 'O' and re.fullmatch(r'[BI]-.+', label) is None
               for label in self.id2label.values()):
            raise ModelUnavailableError('Model config does not declare native BIO labels')
        if {item.name for item in self.session.get_inputs()} != set(INPUT_NAMES):
            raise ModelUnavailableError('Expected standard three-input BERT ONNX graph')
        # HF metadata accesses model.config; retain config only, never Torch weights.
        self.model = SimpleNamespace(config=config)
        self.settings = dict(MODEL_INFO['legal'], backend='int8' if quantized else 'fp32',
                             runtime='onnxruntime', quantized=quantized, device='cpu',
                             ort_threads=threads, ort_inter_op_threads=1, torch_threads=1,
                             stride=128, local_files_only=True, trust_remote_code=False,
                             scores='uncalibrated_softmax', softmax_backend='torch',
                             torch_model_weights_loaded=False)
        if quantized:
            self.settings['quantization'] = 'onnx_dynamic_qint8_matmul_per_channel'

    def _forward(self, inputs: dict):
        feed = {name: inputs[name].detach().cpu().numpy() for name in INPUT_NAMES}
        return self._torch.from_numpy(self.session.run(['logits'], feed)[0])

    def metadata(self) -> dict:
        result = super().metadata()
        result.update(adapter='ORTAdapter', versions=_versions(),
                      artifact=_artifact(self.onnx_path))
        return result


def _decisions(details: dict, text: str) -> dict:
    decisions = {}
    for view in ('raw', 'normalized', 'components', 'assembled', 'postprocessed'):
        decisions[view] = []
        for span in details[view]:
            if text[span['start']:span['end']] != span['text']:
                raise ValueError('Synthetic decoded span failed exact slice validation')
            decisions[view].append({key: span[key] for key in
                                    ('start', 'end', 'label', 'raw_label')})
    return decisions


def export() -> dict:
    """Explicit, CPU-only export and parity on built-in synthetic text only."""
    import numpy as np
    import onnx
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    base = HFAdapter('legal')

    class Logits(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.model(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids, return_dict=False)[0]

    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = ONNX_DIR / 'model.fp32.onnx'
    int8_path = ONNX_DIR / 'model.int8.onnx'
    example = base.tokenizer(SYNTHETICS[0], return_tensors='pt')
    dynamic_axes = {name: {0: 'batch', 1: 'sequence'} for name in (*INPUT_NAMES, 'logits')}
    start = perf_counter()
    with torch.inference_mode():
        torch.onnx.export(Logits(base.model).eval(), tuple(example[name] for name in INPUT_NAMES),
                          str(fp32_path), input_names=list(INPUT_NAMES), output_names=['logits'],
                          opset_version=17, dynamic_axes=dynamic_axes, dynamo=False,
                          external_data=False)
    export_seconds = perf_counter() - start
    onnx.checker.check_model(str(fp32_path))
    start = perf_counter()
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8,
                     per_channel=True, op_types_to_quantize=['MatMul'])
    quantize_seconds = perf_counter() - start
    onnx.checker.check_model(str(int8_path))
    references = [_decisions(base.predict_details(text), text) for text in SYNTHETICS]
    parity = {}
    # Batch 2 and lengths differing from the export example exercise both dynamic axes.
    batches = [(SYNTHETICS[0],), SYNTHETICS[:2], (SYNTHETICS[-1],)]
    for key, quantized in (('fp32', False), ('int8', True)):
        adapter = ORTAdapter(quantized=quantized, threads=1)
        checks = []
        for texts in batches:
            inputs = base.tokenizer(list(texts), return_tensors='pt', padding=True,
                                    truncation=True, max_length=384)
            with torch.inference_mode():
                reference = base._forward(inputs).numpy()
                actual = adapter._forward(inputs).numpy()
            checks.append({'shape': list(reference.shape),
                           'max_absolute_logit_error': float(np.max(np.abs(reference - actual))),
                           'argmax_equal': bool(np.array_equal(reference.argmax(-1), actual.argmax(-1))),
                           'argmax_changed_tokens': int(np.count_nonzero(
                               reference.argmax(-1) != actual.argmax(-1))),
                           'finite': bool(np.isfinite(actual).all())})
        decoded = [_decisions(adapter.predict_details(text), text) for text in SYNTHETICS]
        parity[key] = {'logits': checks,
                       'max_absolute_logit_error': max(c['max_absolute_logit_error'] for c in checks),
                       'decoded_decisions_equal': decoded == references,
                       'decoded_equal_by_fixture': [a == b for a, b in zip(decoded, references)],
                       'decoded_decisions': decoded}
        del adapter
    report = {
        'model_key': 'legal', 'source': dict(MODEL_INFO['legal']),
        'source_artifact': _artifact(base.weights_path / 'model.safetensors'),
        'versions': _versions(), 'opset': 17, 'dynamo': False,
        'attention_implementation': base.model.config._attn_implementation,
        'attention_module': type(base.model.bert.encoder.layer[0].attention.self).__name__,
        'dynamic_axes': dynamic_axes,
        'export_seconds': export_seconds, 'quantize_seconds': quantize_seconds,
        'artifacts': {'fp32': _artifact(fp32_path), 'int8': _artifact(int8_path)},
        'quantization': 'dynamic QInt8 per-channel MatMul weights; no calibration/training',
        'parity_scope': 'built-in synthetic only; not dataset evaluation or quality evidence',
        'quality_evaluation': False, 'int8_lossless_quality_claim': False,
        'synthetic_texts': list(SYNTHETICS), 'reference_decisions': references,
        'parity': parity, 'runtime': {'provider': 'CPUExecutionProvider', 'threads': 1,
                                    'softmax': 'torch', 'torch_model_weights_in_ort_adapter': False},
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=True, indent=2) + '\n', encoding='utf-8')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', action='store_true', help='Export local Legal FP32 and dynamic INT8')
    args = parser.parse_args()
    if not args.export:
        parser.error('Explicit --export is required; models are never downloaded')
    report = export()
    print(json.dumps({'report': REPORT_PATH.relative_to(ROOT).as_posix(),
                      'artifacts': report['artifacts'],
                      'decoded_parity': {key: value['decoded_decisions_equal']
                                         for key, value in report['parity'].items()}}, indent=2))


if __name__ == '__main__':
    main()
