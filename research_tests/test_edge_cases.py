import unittest
from research.benchmark import held_out
from research.evidence import check_response, passages


class EdgeCaseTests(unittest.TestCase):
    def test_invalid_nli_scores(self):
        evidence = passages([{"url": "s", "content": "Paris France"}])
        for e, c in [(float("nan"), 0), (1.1, 0), (0.8, 0.8), (-0.1, 0)]:
            with self.subTest(entailment=e, contradiction=c):
                with self.assertRaises(ValueError):
                    check_response("Paris France", evidence,
                                   lambda *_: {"entailment": e, "contradiction": c})

    def test_manifest_id_not_overridden_by_source(self):
        result = held_out([{"question": "New", "question_id": "stale"}], [], 1)
        self.assertNotEqual(result[0]["question_id"], "stale")
        self.assertEqual(len(result[0]["question_id"]), 64)
