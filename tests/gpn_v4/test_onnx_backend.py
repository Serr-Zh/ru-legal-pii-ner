"""Standalone mocked ONNX tests: no models, private inputs or optional imports."""
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from src.gpn_v4.hf_adapter import HFAdapter
from src.gpn_v4.onnx_backend import ORTAdapter, INPUT_NAMES, _decisions, _session
from src.models.base import ModelUnavailableError


class ONNXTests(unittest.TestCase):
    def test_module_reload_without_optional_imports(self):
        # Reloading must not attempt to load any optional dependency.
        with patch.dict(sys.modules, {name: None for name in
                                     ('torch', 'transformers', 'onnx', 'onnxruntime', 'numpy')}):
            importlib.reload(importlib.import_module('src.gpn_v4.onnx_backend'))

    def test_bad_settings_before_dependencies(self):
        for kwargs in ({'threads': 0}, {'threads': True}, {'threads': 1.5},
                       {'quantized': 'int8'}):
            with self.assertRaises(ValueError):
                ORTAdapter(**kwargs)

    def test_missing_artifact_requires_explicit_export(self):
        with patch.object(Path, 'is_file', return_value=False):
            with self.assertRaises(ModelUnavailableError):
                ORTAdapter()

    def test_constructor_keeps_config_only_and_local_flags(self):
        import src.gpn_v4.onnx_backend as backend
        config = SimpleNamespace(model_type='bert', id2label={0: 'O', 1: 'B-PER'})
        transformers = MagicMock()
        transformers.BertConfig.from_pretrained.return_value = config
        transformers.BertTokenizerFast.from_pretrained.return_value.is_fast = True
        session = MagicMock()
        session.get_inputs.return_value = [SimpleNamespace(name=name) for name in INPUT_NAMES]
        with patch.object(Path, 'is_file', return_value=True), \
                patch.dict(sys.modules, {'torch': MagicMock(), 'transformers': transformers}), \
                patch.object(backend, '_session', return_value=session):
            for quantized, expected in ((False, 'fp32'), (True, 'int8')):
                adapter = backend.ORTAdapter(quantized=quantized)
                self.assertIs(adapter.model.config, config)
                self.assertEqual(vars(adapter.model), {'config': config})
                self.assertEqual(adapter.settings['backend'], expected)
                self.assertFalse(adapter.settings['torch_model_weights_loaded'])
                self.assertEqual(adapter.settings['softmax_backend'], 'torch')
                self.assertIs(adapter.predict_details.__func__, HFAdapter.predict_details)
                self.assertIs(adapter.predict.__func__, HFAdapter.predict)
            for loader in (transformers.BertConfig, transformers.BertTokenizerFast):
                self.assertEqual(loader.from_pretrained.call_args.kwargs,
                                 {'local_files_only': True, 'trust_remote_code': False})
            transformers.BertForTokenClassification.assert_not_called()

    def test_forward_transfers_three_inputs_and_returns_torch_tensor(self):
        adapter = ORTAdapter.__new__(ORTAdapter)
        adapter.session = MagicMock()
        adapter._torch = MagicMock()
        inputs = {name: MagicMock() for name in INPUT_NAMES}
        output = adapter._forward(inputs)
        expected = {name: value.detach().cpu().numpy() for name, value in inputs.items()}
        adapter.session.run.assert_called_once_with(['logits'], expected)
        adapter._torch.from_numpy.assert_called_once_with(adapter.session.run.return_value[0])
        self.assertIs(output, adapter._torch.from_numpy.return_value)

    def test_session_cpu_and_thread_settings(self):
        runtime = MagicMock()
        with patch.dict(sys.modules, {'onnxruntime': runtime}):
            _session(Path('synthetic.onnx'), 1)
        options = runtime.SessionOptions.return_value
        self.assertEqual(options.intra_op_num_threads, 1)
        self.assertEqual(options.inter_op_num_threads, 1)
        self.assertEqual(options.execution_mode, runtime.ExecutionMode.ORT_SEQUENTIAL)
        self.assertEqual(runtime.InferenceSession.call_args.kwargs['providers'],
                         ['CPUExecutionProvider'])

    def test_minimal_metadata_without_weights(self):
        import src.gpn_v4.onnx_backend as backend
        adapter = backend.ORTAdapter.__new__(backend.ORTAdapter)
        adapter.model_key = 'legal'
        adapter.model = SimpleNamespace(config=SimpleNamespace(model_type='bert'))
        adapter.id2label = {0: 'O', 1: 'B-PER'}
        adapter.settings = {'backend': 'fp32', 'softmax_backend': 'torch'}
        adapter.onnx_path = Path('synthetic.onnx')
        with patch.object(backend, '_artifact', return_value={'bytes': 1, 'sha256': 'test'}):
            metadata = adapter.metadata()
        self.assertEqual(metadata['adapter'], 'ORTAdapter')
        self.assertEqual(metadata['config']['id2label'][1], 'B-PER')
        self.assertEqual(metadata['settings']['backend'], 'fp32')

    def test_decisions_ignore_scores_but_validate_slices(self):
        text = 'Synthetic Person'
        span = dict(start=0, end=9, text='Synthetic', label='PERSON', raw_label='PER', score=.9)
        details = {key: [dict(span)] for key in
                   ('raw', 'normalized', 'components', 'assembled', 'postprocessed')}
        first = _decisions(details, text)
        details['raw'][0]['score'] = .4
        self.assertEqual(first, _decisions(details, text))
        details['raw'][0]['text'] = 'bad'
        with self.assertRaises(ValueError):
            _decisions(details, text)


if __name__ == '__main__':
    unittest.main()
