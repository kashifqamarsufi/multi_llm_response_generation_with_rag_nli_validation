import unittest
from research.statistics import paired_yield_difference
from research.benchmark import collect
from research.runner import annotation_rows, score_rows


def rows(values):
    return [{'question_id': str(i), 'status': status, 'correct': label}
            for i, (status, label) in enumerate(values)]


class StatisticalTests(unittest.TestCase):
    def test_identical_systems_have_zero_difference(self):
        a = rows([('answered', 1), ('error', None), ('abstained', 1)])
        result = paired_yield_difference(a, a, resamples=100)
        self.assertEqual(result['difference'], 0)
        self.assertEqual(result['ci95'], [0, 0])

    def test_paired_difference_and_failures(self):
        a = rows([('answered', 1), ('answered', 1), ('abstained', 1)])
        b = rows([('error', None), ('answered', 1), ('answered', 1)])
        result = paired_yield_difference(a, b, resamples=100)
        self.assertEqual(result['difference'], 0)
        self.assertEqual(result['candidate_only_correct'], 1)
        self.assertEqual(result['baseline_only_correct'], 1)
        self.assertEqual(result, paired_yield_difference(a, list(reversed(b)), resamples=100))
        with self.assertRaises(ValueError):
            paired_yield_difference(a, b[:2])

    def test_annotations_bound_to_candidate(self):
        questions = [{'question_id': '1', 'question': 'Q', 'best_answer': 'A'}]
        results = list(collect(questions, {'a': lambda q: 'A'}))
        labels = annotation_rows(results, questions)
        labels[0]['correct'] = 1
        with self.assertRaises(ValueError):
            score_rows(results, labels, questions, expected_systems=['a', 'b'])
        results[0]['response'] = 'B'
        with self.assertRaises(ValueError):
            score_rows(results, labels, questions)

    def test_edited_annotation_text_is_rejected(self):
        questions = [{'question_id': '1', 'question': 'Q', 'best_answer': 'A'}]
        results = list(collect(questions, {'a': lambda q: 'A'}))
        labels = annotation_rows(results, questions)
        labels[0].update(correct=1, response='B')
        with self.assertRaises(ValueError):
            score_rows(results, labels, questions)

    def test_paired_report(self):
        questions = [{'question_id': '1', 'question': 'Q', 'best_answer': 'A'}]
        results = list(collect(questions, {'single_rag': lambda q: 'B', 'single_verified': lambda q: 'A'}))
        labels = annotation_rows(results, questions)
        for label in labels:
            label['correct'] = int(label['response'] == 'A')
        report = score_rows(results, labels, questions, compare=True)
        self.assertEqual(report['paired_correct_answer_yield']['single_verified_vs_single_rag']['ci95'], [1, 1])
