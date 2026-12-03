import unittest
from research.smoke import smoke


def inventory(base, models):
    return {'ollama_version': 'fixture', 'models': {m: {'tag': m + ':latest', 'digest': 'fixture'} for m in models}}


class SmokeTests(unittest.TestCase):
    def test_generation_only(self):
        def generate(base, tag, prompt):
            self.assertEqual(tag, 'tinyllama:latest')
            return 'Paris.'
        result = smoke('http://localhost', 'tinyllama', generate, inventory)
        self.assertEqual(result['kind'], 'runtime_smoke_test')
        self.assertEqual(result['response'], 'Paris.')
        self.assertIsNone(result['nli'])
        self.assertGreaterEqual(result['generation_seconds'], 0)

    def test_nli_fixture(self):
        def infer(claim, evidence):
            wrong = 'not' in claim
            return {'entailment': float(not wrong), 'contradiction': float(wrong)}
        result = smoke('http://localhost', 'tinyllama', lambda *_: 'Paris.', inventory, infer)
        self.assertTrue(result['nli']['fixture_expectations_met'])
        result = smoke('http://localhost', 'tinyllama', lambda *_: 'Paris.', inventory,
                       lambda *_: {'entailment': 1, 'contradiction': 0})
        self.assertFalse(result['nli']['fixture_expectations_met'])

    def test_neutral_negative_fixture_fails(self):
        def infer(claim, evidence):
            return {'entailment': float('not' not in claim), 'contradiction': 0}
        result = smoke('http://localhost', 'tinyllama', lambda *_: 'Paris.', inventory, infer)
        self.assertFalse(result['nli']['fixture_expectations_met'])

    def test_rejects_empty_generation(self):
        with self.assertRaises(RuntimeError):
            smoke('http://localhost', 'tinyllama', lambda *_: ' ', inventory)
