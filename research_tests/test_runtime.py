import io
import json
import tempfile
import unittest
from pathlib import Path

from research.metrics import summarize
from research.runtime import file_digest, model_inventory, request_chat, run_manifest


class RuntimeTests(unittest.TestCase):
    def test_inventory_requires_digest(self):
        def fetch(url):
            if url.endswith('/version'):
                return {'version': 'test'}
            return {'models': [{'name': 'a:latest', 'digest': 'abc'}]}
        result = model_inventory('http://localhost:11434/', ['a'], fetch)
        self.assertEqual(result['models']['a']['digest'], 'abc')
        with self.assertRaises(RuntimeError):
            model_inventory('http://localhost:11434', ['b'], fetch)

    def test_manifest_tracks_input_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'questions'
            path.write_text('first')
            first = run_manifest({'questions': path}, {}, 'nli', ['a'])
            self.assertEqual(first['inputs']['questions'], file_digest(path))
            path.write_text('second')
            self.assertNotEqual(first['inputs']['questions'], file_digest(path))

    def test_model_call_metrics_do_not_impute_errors(self):
        rows = [{'question_id': '1', 'status': 'answered', 'correct': 1,
                 'details': {'model_calls': 2}},
                {'question_id': '2', 'status': 'error', 'details': {}},
                {'question_id': '3', 'status': 'abstained', 'correct': 0,
                 'details': {'model_calls': 3}}]
        result = summarize(rows)
        self.assertEqual(result['mean_model_calls'], 2.5)
        self.assertEqual(result['total_observed_model_calls'], 5)
        self.assertEqual(result['model_call_observations'], 2)

    def test_chat_uses_same_server_and_explicit_options(self):
        def open_url(request, timeout):
            self.assertEqual(request.full_url, 'http://localhost:11434/api/chat')
            payload = json.loads(request.data)
            self.assertEqual(payload['model'], 'a:latest')
            self.assertEqual(payload['options'], {'temperature': 0.0, 'seed': 42, 'num_predict': 256})
            return io.BytesIO(b'{"done": true, "message": {"content": "Answer"}}')
        self.assertEqual(request_chat('http://localhost:11434/', 'a:latest', 'Q', open_url), 'Answer')
        with self.assertRaises(RuntimeError):
            request_chat('http://localhost:11434', 'a', 'Q',
                         lambda *a, **k: io.BytesIO(b'{"done": false}'))
