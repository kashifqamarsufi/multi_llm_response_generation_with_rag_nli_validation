import unittest
from unittest.mock import patch
from research.controller import adaptive_answer


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("research.controller.answer_relevance", return_value=1.0))
        self.docs = [{"url": "source", "content": "Paris is in France."}]
        self.models = ["first", "second", "third"]
        self.calls = []

    def generate(self, model, prompt):
        self.calls.append((model, prompt))
        return "Paris is in France." if model == "second" else "Paris is in Spain."

    def infer(self, claim, evidence):
        good = claim == evidence
        return {"entailment": float(good), "contradiction": float(not good)}

    def test_escalation_and_feedback(self):
        result = adaptive_answer("Where is Paris?", self.docs, self.generate, self.infer, self.models)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["details"]["model_calls"], 2)
        self.assertIn("Paris is in Spain.", self.calls[1][1])
        self.assertIn("Paris is in France.", self.calls[1][1])

    def test_abstains_when_no_evidence(self):
        result = adaptive_answer("Where is Paris?", [], self.generate, self.infer, self.models)
        self.assertEqual(result["status"], "abstained")
        self.assertEqual(result["details"]["model_calls"], 1)
        fixed = adaptive_answer("Where is Paris?", [], self.generate, self.infer, self.models, early_stop=False)
        self.assertEqual(fixed["details"]["model_calls"], 3)

    def test_early_exit(self):
        result = adaptive_answer("Where is Paris?", self.docs, self.generate, self.infer, ["second", "third"])
        self.assertEqual(result["details"]["model_calls"], 1)

    def test_invalid_models(self):
        with self.assertRaises(ValueError):
            adaptive_answer("Q", self.docs, self.generate, self.infer, ["first", "first"])
