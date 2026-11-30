import unittest

from src.gpn_v5.legal_finetune.bio import BACKGROUND, IGNORE, align, owner_windows


class BioTest(unittest.TestCase):
    def test_partial_supervision(self):
        text = 'Акт: Анна'
        span = dict(start=5, end=9, label='PERSON', text=text[5:9])
        labels = {'B-PER': 1}
        tags, pending = align(text, [span], [(0, 0), (0, 4), (5, 9)], labels)
        self.assertEqual((tags, pending), ([IGNORE, BACKGROUND, 1], []))
        tags, pending = align(text, [span], [(4, 9)], labels)
        self.assertEqual((tags, pending), ([IGNORE], [(5, 9, 'PER')]))

    def test_only_one_complete_window_owns_a_span(self):
        self.assertEqual(owner_windows([(0, 8), (3, 12)], [(5, 8), (1, 10)]), [1, None])
