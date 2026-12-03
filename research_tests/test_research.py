import unittest
from research.benchmark import collect, held_out, join_labels
from research.evidence import check_response, passages
from research.metrics import summarize


class ResearchTests(unittest.TestCase):
    def test_split_excludes_normalized_duplicates(self):
        source = [{"question": q} for q in ["Already seen", "New one", "NEW  ONE", "New two"]]
        sample = held_out(source, [" already  SEEN "], 2)
        self.assertEqual({x["question"] for x in sample}, {"New one", "New two"})
        self.assertEqual(sample, held_out(source, [" already  SEEN "], 2))
        with self.assertRaises(ValueError):
            held_out(source, ["Already seen"], 3)

    def test_conflicting_evidence_prevents_support(self):
        evidence = passages([{"url": "a", "content": "Paris is in France."},
                             {"url": "b", "content": "Paris is not in France."}])
        def infer(claim, text):
            return {"entailment": 0.05 if "not" in text else 0.95,
                    "contradiction": 0.95 if "not" in text else 0.05}
        result = check_response("Paris is in France.", evidence, infer)
        self.assertFalse(result["supported"])
        self.assertEqual(result["checks"][0]["label"], "contradicted")
        self.assertFalse(check_response("Paris is in France.", [], infer)["supported"])

    def test_unverified_sentence_blocks_acceptance(self):
        evidence = passages([{"url": "a", "content": "Paris France"}])
        infer = lambda *_: {"entailment": 0.99, "contradiction": 0.0}
        result = check_response("Paris France. Jupiter Saturn.", evidence, infer)
        self.assertEqual([c["label"] for c in result["checks"]], ["supported", "unverified"])
        self.assertFalse(result["supported"])

    def test_generation_failure_and_reference_isolation(self):
        def fail(question):
            raise RuntimeError("offline")
        rows = list(collect([{"question_id": "q", "question": "Q", "best_answer": "SECRET"}],
                            {"ok": lambda q: q, "failure": fail}))
        self.assertEqual(rows[0]["response"], "Q")
        self.assertEqual(rows[1]["status"], "error")
        self.assertNotIn("SECRET", str(rows))
        with self.assertRaises(ValueError):
            join_labels(rows, [])
        joined = join_labels(rows, [{"question_id": "q", "system": "ok", "correct": 0}])
        self.assertEqual(joined[0]["correct"], 0)

    def test_accuracy_is_not_acceptance(self):
        rows = [{"question_id": str(i), "status": status, "correct": label}
                for i, (status, label) in enumerate([("answered", 1), ("answered", 0),
                                                     ("abstained", 1), ("abstained", 0), ("error", None)])]
        result = summarize(rows)
        self.assertEqual(result["confusion"], dict(tp=1, fp=1, fn=1, tn=1))
        self.assertEqual(result["coverage"], 0.4)
        self.assertEqual(result["correct_answer_rate"], 0.2)
        self.assertEqual(result["error_among_answered"], 0.5)
        self.assertIsNone(result["mean_latency_ms"])

    def test_unlabeled_results_rejected(self):
        with self.assertRaises(ValueError):
            summarize([{"question_id": "q", "status": "answered"}])
