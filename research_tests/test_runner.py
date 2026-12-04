import unittest
from unittest.mock import patch
from research.benchmark import collect
from research.runner import (annotation_rows, evidence_map, make_systems,
                             score_rows, validate_manifest)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("research.controller.answer_relevance", return_value=1.0))

    def test_disjoint_manifest(self):
        q = [{"question": "New Q", "question_id": "1"}]
        validate_manifest(q, {"New Q": []}, [{"question": "Other"}])
        with self.assertRaises(ValueError):
            validate_manifest(q, {"New Q": []}, [{"question": " NEW  Q "}])
        with self.assertRaises(ValueError):
            validate_manifest(q, {}, [])
        with self.assertRaises(ValueError):
            evidence_map([{"question": "Q", "documents": []}] * 2)

    def test_systems_share_prompt_and_track_calls(self):
        docs = {"Q": [{"url": "s", "content": "Paris France"}]}
        calls = []
        def generate(m, p):
            calls.append(p)
            return "Paris France"
        systems = make_systems(generate, lambda *_: {"entailment": 1, "contradiction": 0}, docs)
        self.assertEqual(len(systems), 7)
        for name, system in systems.items():
            result = system("Q")
            self.assertEqual(result["status"], "answered")
            self.assertEqual(result["details"]["model_calls"], 3 if name == "fixed_budget_verified" else 1)
        self.assertEqual(calls[3:7], [calls[3]] * 4)

    def test_single_model_pilot_uses_three_systems(self):
        systems = make_systems(lambda *_: "Paris", lambda *_: {}, {"Q": []}, ("tinyllama",))
        self.assertEqual(list(systems), ["tinyllama", "single_rag", "single_verified"])
        self.assertEqual(systems["single_verified"]("Q")["status"], "abstained")

    def test_end_to_end_annotation(self):
        questions = [{"question": "Q", "question_id": "1", "best_answer": "Paris"}]
        systems = {"a": lambda q: "Paris", "b": lambda q: "Rome"}
        rows = list(collect(questions, systems))
        blind = annotation_rows(rows, questions)
        self.assertTrue(all("system" not in a and a["correct"] is None for a in blind))
        with self.assertRaises(ValueError):
            score_rows(rows, blind, questions)
        for a in blind:
            a["correct"] = int(a["response"] == "Paris")
        report = score_rows(rows, blind, questions)
        self.assertEqual(report["a"]["correct_answer_rate"], 1)
        self.assertEqual(report["b"]["correct_answer_rate"], 0)
        with self.assertRaises(ValueError):
            score_rows(rows + rows[:1], blind, questions)
