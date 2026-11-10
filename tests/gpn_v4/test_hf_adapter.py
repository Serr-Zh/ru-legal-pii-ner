"""Synthetic tests: no optional dependencies, model weights, or dataset access."""
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.gpn_v4.hf_adapter import (HFAdapter, assemble_rubert, decode_tokens,
                                   merge_touching_fragments, postprocess_legal,
                                   select_window_tokens)


def component(text, word, label, start=0):
    left = text.index(word, start)
    return {'start': left, 'end': left + len(word), 'text': word,
            'raw_label': label, 'label': label, 'score': 0.8}


class AdapterTests(unittest.TestCase):
    def assert_slices(self, text, spans):
        for span in spans:
            self.assertEqual(text[span['start']:span['end']], span['text'])

    def test_bio_scores_and_mapping(self):
        text = 'Иван Петров ООО'
        tokens = [dict(component(text, word, tag), raw_label=tag, score=score)
                  for word, tag, score in [('Иван', 'B-PER', .9),
                                           ('Петров', 'I-PER', .7), ('ООО', 'B-ORG', .6)]]
        spans = decode_tokens(text, tokens)
        self.assertEqual([s['label'] for s in spans], ['PERSON', 'ORG'])
        self.assertAlmostEqual(spans[0]['score'], .8)
        self.assertEqual(len(spans[0]['token_scores']), 2)
        self.assert_slices(text, spans)

    def test_duplicate_context_and_tie(self):
        def token(start, label):
            return {'start': start, 'end': start + 1, 'raw_label': label, 'score': .5}
        windows = [[token(i, 'B-PER') for i in range(5)],
                   [token(i, 'O') for i in range(3, 8)]]
        selected = select_window_tokens(windows)
        self.assertEqual(len(selected), 8)
        self.assertEqual(selected[3]['raw_label'], 'B-PER')
        self.assertEqual(selected[4]['raw_label'], 'O')
        self.assertEqual(select_window_tokens([[token(0, 'O')], [token(0, 'B-PER')]])[0]['raw_label'], 'O')

    def test_orphans_and_o_breaks(self):
        text = 'А Б В'
        tokens = [component(text, word, tag) for word, tag in
                  [('А', 'I-PER'), ('Б', 'O'), ('В', 'I-PER')]]
        self.assertEqual(len(decode_tokens(text, tokens)), 2)

    def test_fio_distinct_and_newline(self):
        text = 'Петров\nИван Иваныч'
        parts = [component(text, word, label) for word, label in
                 [('Петров', 'LAST_NAME'), ('Иван', 'FIRST_NAME'), ('Иваныч', 'MIDDLE_NAME')]]
        spans = assemble_rubert(text, parts)
        self.assertEqual(spans[0]['text'], text)
        self.assertEqual(spans[0]['raw_label'], 'PERSON')
        self.assertEqual(len(spans[0]['assembled_components']), 3)
        self.assert_slices(text, spans)

    def test_name_bad_separators_and_far_gaps(self):
        for gap in [';', ' / ', ':', ', ', '     ', '-']:
            text = 'Иван' + gap + 'Петров'
            spans = assemble_rubert(text, [component(text, 'Иван', 'FIRST_NAME'),
                                           component(text, 'Петров', 'LAST_NAME')])
            self.assertEqual(len(spans), 2, gap)

    def test_repeat_splits_and_initials_preserved(self):
        text = 'И. Петров Пупкин'
        spans = assemble_rubert(text, [component(text, 'И.', 'FIRST_NAME'),
                                       component(text, 'Петров', 'LAST_NAME'),
                                       component(text, 'Пупкин', 'LAST_NAME')])
        self.assertEqual([s['text'] for s in spans], ['И. Петров', 'Пупкин'])

    def test_address_requires_street_and_house(self):
        text = 'Россия, Омск, Мира, 7'
        parts = [component(text, word, label) for word, label in
                 [('Россия', 'COUNTRY'), ('Омск', 'CITY'), ('Мира', 'STREET'), ('7', 'HOUSE')]]
        self.assertEqual(assemble_rubert(text, parts[:2]), [])
        spans = assemble_rubert(text, parts)
        self.assertEqual(spans[0]['label'], 'ADDRESS')
        self.assertEqual(spans[0]['raw_label'], 'ADDRESS')
        self.assert_slices(text, spans)

    def test_address_punctuation_breaks(self):
        for gap in [';', ' / ', ':', '     ']:
            text = 'Мира' + gap + '7'
            self.assertEqual(assemble_rubert(text, [component(text, 'Мира', 'STREET'),
                                                    component(text, '7', 'HOUSE')]), [])

    def test_legal_boundaries_and_native_filter(self):
        text = 'Иванов, ООО'
        parts = [component(text, 'Ива', 'PER'), component(text, 'ООО', 'ORG')]
        spans = postprocess_legal(text, parts)
        self.assertEqual([s['text'] for s in spans], ['Иванов'])
        self.assert_slices(text, spans)

    def test_legal_nextspan_cap(self):
        text = 'ИванООО'
        spans = postprocess_legal(text, [component(text, 'Ив', 'PER'), component(text, 'ООО', 'ORG')])
        self.assertEqual(spans[0]['text'], 'Иван')

    def test_legal_initials_period_and_newline(self):
        text = 'И. И. Петров.'
        entity = component(text, text, 'PER')
        self.assertEqual(postprocess_legal(text, [entity])[0]['text'], 'И. И. Петров')
        text = 'Петров\nИван'
        self.assertEqual(postprocess_legal(text, [component(text, text, 'PER')])[0]['text'], 'Петров')

    def test_legal_multiline_address(self):
        text = 'г. Омск,\nул. Мира, 7.'
        spans = postprocess_legal(text, [component(text, text, 'ADDRESS')])
        self.assertEqual(spans[0]['text'], text[:-1])
        self.assert_slices(text, spans)

    def test_unsupported_settings_fail_before_import(self):
        for args in [dict(model_key='unknown'), dict(model_key='legal', backend='onnx')]:
            with self.assertRaises(ValueError):
                HFAdapter(**args)

    def test_predict_details_overflow_and_safe_metadata_without_models(self):
        adapter = HFAdapter.__new__(HFAdapter)
        adapter.model_key = 'legal'
        adapter.settings = {'max_length': 384}
        adapter.id2label = {0: 'O', 1: 'B-PER'}
        adapter.model = SimpleNamespace(config=SimpleNamespace(model_type='bert'))
        adapter.tokenizer = MagicMock(return_value={
            'input_ids': [[101, 1, 102], [101, 2, 102]],
            'attention_mask': [[1, 1, 1], [1, 1, 1]],
            'offset_mapping': [[(0, 0), (0, 4), (0, 0)],
                               [(0, 0), (5, 11), (0, 0)]],
            'special_tokens_mask': [[1, 0, 1], [1, 0, 1]],
        })
        adapter._torch = MagicMock()
        scores = [SimpleNamespace(item=lambda: .8) for _ in range(3)]
        labels = [SimpleNamespace(item=lambda: 1) for _ in range(3)]
        adapter._torch.softmax.return_value.max.return_value = (scores, labels)
        adapter._forward = MagicMock(return_value=[None])
        text = 'Иван Петров'
        details = adapter.predict_details(text)
        self.assertEqual(details['diagnostics']['window_count'], 2)
        self.assertEqual([s['text'] for s in details['postprocessed']], ['Иван', 'Петров'])
        self.assertEqual(adapter._forward.call_count, 2)
        arguments = adapter.tokenizer.call_args.kwargs
        self.assertTrue(arguments['return_overflowing_tokens'])
        self.assertEqual(arguments['stride'], 128)
        self.assertEqual(arguments['max_length'], 384)
        self.assert_slices(text, details['raw'])
        self.assertNotIn(text, str(adapter.metadata()))
        self.assertNotIn(text, str(details['diagnostics']))
        adapter.model_key = 'rubert'
        adapter.id2label = {1: 'B-FIRST_NAME'}
        details = adapter.predict_details(text)
        self.assertTrue(all(s['label'] == 'PERSON' for s in details['normalized']))
        self.assertTrue(all(s['raw_label'] == 'FIRST_NAME' for s in details['components']))
        self.assertTrue(all(s['raw_label'] == 'PERSON' for s in details['assembled']))
        adapter.id2label = {1: 'B-CITY'}
        details = adapter.predict_details(text)
        self.assertEqual(details['normalized'], [])
        self.assertEqual(details['postprocessed'], [])

    def test_empty_document(self):
        adapter = HFAdapter.__new__(HFAdapter)
        adapter.model_key = 'rubert'
        adapter.tokenizer = MagicMock()
        result = adapter.predict_details('')
        self.assertEqual(result['raw'], [])
        self.assertEqual(result['postprocessed'], [])
        adapter.tokenizer.assert_not_called()

    def test_legal_audited_boundary_fixtures(self):
        fixtures = [('Иванов),', 'PER', 'Иванов'),
                    ('А.А.', 'PER', 'А.А.'),
                    ('ул.', 'ADDRESS', 'ул.'),
                    ('(Иванов)', 'PER', '(Иванов)'),
                    ('Петров\u2028Иван', 'PER', 'Петров')]
        for text, native, expected in fixtures:
            spans = postprocess_legal(text, [component(text, text, native)])
            self.assertEqual(spans[0]['text'], expected)
            self.assert_slices(text, spans)

    def test_bad_token_offsets_are_rejected(self):
        with self.assertRaises(ValueError):
            decode_tokens('x', [{'start': 0, 'end': 2, 'raw_label': 'B-PER', 'score': .8}])

    def test_position_is_not_person(self):
        text = 'директор'
        self.assertEqual(postprocess_legal(text, [component(text, text, 'POSITION')]), [])

    def test_cross_window_bio_decodes_once_without_o_bridge(self):
        text = 'Иван Петров ушел'
        first = [component(text, 'Иван', 'B-PER'), component(text, 'Петров', 'I-PER')]
        second = [component(text, 'Петров', 'I-PER'), component(text, 'ушел', 'O')]
        spans = decode_tokens(text, select_window_tokens([first, second]))
        self.assertEqual([s['text'] for s in spans], ['Иван Петров'])
        self.assert_slices(text, spans)

    def test_repeated_b_midword_merges_with_original_provenance(self):
        text = 'Петров Иван'
        tokens = [component(text, word, label) for word, label in
                  [('Пет', 'B-LAST_NAME'), ('ров', 'B-LAST_NAME'), ('Иван', 'B-FIRST_NAME')]]
        raw = decode_tokens(text, tokens)
        original = deepcopy(raw)
        spans = assemble_rubert(text, raw)
        self.assertEqual(raw, original)
        self.assertEqual(len(raw), 3)
        self.assertEqual([span['text'] for span in spans], [text])
        repaired = spans[0]['assembled_components'][0]
        self.assertEqual(repaired['text'], 'Петров')
        self.assertEqual(repaired['raw_label'], 'LAST_NAME')
        self.assertEqual(repaired['merged_fragments'], raw[:2])
        self.assertEqual(len(repaired['token_scores']), 2)
        self.assert_slices(text, [repaired] + repaired['merged_fragments'] + spans)

    def test_touching_fragments_token_weighted_score(self):
        text = 'Петров'
        tokens = [dict(component(text, word, label), score=score) for word, label, score in
                  [('П', 'B-LAST_NAME', .9), ('ет', 'I-LAST_NAME', .8),
                   ('ров', 'B-LAST_NAME', .4)]]
        raw = decode_tokens(text, tokens)
        merged = merge_touching_fragments(text, raw)
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0]['score'], (.9 + .8 + .4) / 3)
        self.assertEqual(len(merged[0]['token_scores']), 3)

    def test_same_type_whitespace_never_merges(self):
        for gap in [' ', '\n', '\t']:
            text = 'Петров' + gap + 'Пупкин'
            parts = [component(text, word, 'LAST_NAME') for word in ['Петров', 'Пупкин']]
            self.assertEqual(merge_touching_fragments(text, parts), parts)
            self.assertEqual([s['text'] for s in assemble_rubert(text, parts)],
                             ['Петров', 'Пупкин'])

    def test_touching_different_types_or_overlaps_never_merge(self):
        text = 'ИванПетров'
        parts = [component(text, 'Иван', 'FIRST_NAME'), component(text, 'Петров', 'LAST_NAME')]
        self.assertEqual(merge_touching_fragments(text, parts), parts)
        parts = [component(text, 'ИванП', 'LAST_NAME'), component(text, 'Петров', 'LAST_NAME')]
        self.assertEqual(merge_touching_fragments(text, parts), parts)

    def test_address_fragment_repair_and_untagged_marker_limit(self):
        text = 'Мира, 12'
        parts = [component(text, word, native) for word, native in
                 [('Ми', 'STREET'), ('ра', 'STREET'), ('1', 'HOUSE'), ('2', 'HOUSE')]]
        spans = assemble_rubert(text, parts)
        self.assertEqual([s['text'] for s in spans], [text])
        self.assertEqual([c['text'] for c in spans[0]['assembled_components']], ['Мира', '12'])
        self.assert_slices(text, spans)
        text = 'Мира, д. 12'
        self.assertEqual(assemble_rubert(text, [component(text, 'Мира', 'STREET'),
                                               component(text, '12', 'HOUSE')]), [])

    def test_predict_preserves_raw_and_components_on_fragment_repair(self):
        adapter = HFAdapter.__new__(HFAdapter)
        adapter.model_key = 'rubert'
        adapter.settings = {'max_length': 512}
        adapter.id2label = {1: 'B-LAST_NAME'}
        adapter.tokenizer = MagicMock(return_value={
            'input_ids': [[1, 2, 3]],
            'offset_mapping': [[(0, 2), (2, 4), (4, 6)]],
            'special_tokens_mask': [[0, 0, 0]],
        })
        adapter._torch = MagicMock()
        scores = [SimpleNamespace(item=lambda: .8) for _ in range(3)]
        labels = [SimpleNamespace(item=lambda: 1) for _ in range(3)]
        adapter._torch.softmax.return_value.max.return_value = (scores, labels)
        adapter._forward = MagicMock(return_value=[None])
        text = 'Петров'
        details = adapter.predict_details(text)
        self.assertEqual([s['text'] for s in details['raw']], ['Пе', 'тр', 'ов'])
        self.assertEqual(details['components'], details['raw'])
        self.assertEqual(len(details['normalized']), 3)
        self.assertEqual([s['text'] for s in details['assembled']], [text])
        self.assertEqual(details['assembled'][0]['assembled_components'][0]['merged_fragments'],
                         details['raw'])


if __name__ == '__main__':
    unittest.main()
