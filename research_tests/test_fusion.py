import unittest
from unittest.mock import patch

from synthesis.semantic_combiner import SemanticCombiner


class FusionTests(unittest.TestCase):
    @patch('synthesis.semantic_combiner.ST_AVAILABLE', False)
    def test_short_answers_and_duplicate_provenance(self):
        combiner = SemanticCombiner()
        result = combiner.combine({'a': '42.', 'b': '42.', 'c': 'No.'})
        self.assertEqual(result['selected_sentences'], ['42.', 'No.'])
        self.assertEqual(result['sentence_sources'], ['a', 'c'])
        self.assertEqual(result['all_sentence_sources'], ['a', 'b', 'c'])
        self.assertEqual(combiner.combine({})['sentence_similarity'], [])
