"""Verify the local model server and record the identity of benchmark inputs."""
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen

from models.generation import generation_text


def file_digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def fetch_json(url):
    with urlopen(url, timeout=10) as response:
        return json.load(response)


def model_inventory(base_url, models, fetch=fetch_json, *, allow_missing=False):
    base = base_url.rstrip('/')
    version = fetch(base + '/api/version')['version']
    entries = fetch(base + '/api/tags')['models']
    available = {entry['name']: entry for entry in entries}
    selected = {}
    missing = []
    for model in models:
        tag = model if ':' in model else model + ':latest'
        entry = available.get(tag)
        if entry is None and allow_missing:
            missing.append(model)
            continue
        if entry is None or not entry.get('digest'):
            raise RuntimeError(f'Model missing or has no digest: {tag}')
        selected[model] = {'tag': tag, 'digest': entry['digest']}
    return {'ollama_version': version, 'models': selected, 'missing': missing}


def request_chat(base_url, model, prompt, open_url=urlopen, *, cpu_only=False, telemetry=None, num_predict=256):
    if num_predict < 1:
        raise ValueError('num_predict must be positive')
    payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}],
               'stream': False, 'options': {'temperature': 0.0, 'seed': 42, 'num_predict': num_predict}}
    if cpu_only:
        payload['options']['num_gpu'] = 0
    request = Request(base_url.rstrip('/') + '/api/chat',
                      data=json.dumps(payload).encode('utf-8'),
                      headers={'Content-Type': 'application/json'})
    with open_url(request, timeout=300) as response:
        result = json.load(response)
    if result.get('error') or not result.get('done'):
        raise RuntimeError('Incomplete or failed model generation')
    text = result['message']['content']
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError('Empty model generation')
    if telemetry is not None:
        for field in ('total_duration', 'load_duration', 'prompt_eval_count', 'prompt_eval_duration',
                      'eval_count', 'eval_duration', 'done_reason'):
            telemetry[field] = result.get(field)
    return generation_text(text, result.get("done_reason"))


def run_manifest(inputs, inventory, nli_name, systems):
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'],
                                             text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {'inputs': {name: file_digest(path) for name, path in inputs.items()},
            'runtime': inventory, 'nli_model': nli_name, 'python': platform.python_version(),
            'platform': platform.platform(), 'git_revision': revision, 'tracked_files_dirty': dirty,
            'systems': list(systems), 'temperature': 0.0, 'seed': 42, 'num_predict': 256,
            'scope': 'Frozen-evidence inference; retrieval time excluded'}
