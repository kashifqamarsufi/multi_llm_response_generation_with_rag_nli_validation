"""Small real-inference check before running the full benchmark."""
import argparse
from functools import partial
import json
import os
import time
from pathlib import Path

from research.runtime import model_inventory, request_chat
from research.evidence import check_response, passages


def smoke(base_url, model, generate=request_chat, inventory_fn=model_inventory, infer=None):
    inventory = inventory_fn(base_url, [model])
    tag = inventory['models'][model]['tag']
    start = time.perf_counter()
    answer = generate(base_url, tag, 'What is the capital of France? Answer in one short sentence.')
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError('Smoke test returned an empty response')
    elapsed = time.perf_counter() - start
    result = {'kind': 'runtime_smoke_test', 'model': inventory['models'][model],
              'ollama_version': inventory['ollama_version'], 'response': answer,
              'generation_seconds': elapsed, 'nli': None}
    if infer is not None:
        start = time.perf_counter()
        evidence = passages([{'url': 'fixture:paris', 'content': 'Paris is the capital of France.'}])
        supported = check_response('Paris is the capital of France.', evidence, infer)
        contradicted = check_response('Paris is not the capital of France.', evidence, infer)
        result['nli'] = {'seconds': time.perf_counter() - start,
                         'supported_fixture': supported, 'contradicted_fixture': contradicted,
                         'fixture_expectations_met': supported['supported'] and all(
                             c['label'] == 'contradicted' for c in contradicted['checks'])}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='tinyllama')
    parser.add_argument('--base-url', default=os.environ.get('OLLAMA_BASE_URL', 'http://127.0.0.1:11434'))
    parser.add_argument('--cpu', action='store_true', help='Request zero GPU layers')
    parser.add_argument('--with-nli', action='store_true')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError('Choose a new output path')
    infer = None
    if args.with_nli:
        from validation.nli_validation import NLIValidator
        validator = NLIValidator()
        if not validator.available:
            raise RuntimeError('NLI dependencies unavailable')
        infer = validator.validate
    telemetry = {}
    generate = partial(request_chat, cpu_only=args.cpu, telemetry=telemetry)
    result = smoke(args.base_url, args.model, generate=generate, infer=infer)
    result['cpu_only_requested'] = args.cpu
    result['server_timing_ns_and_token_counts'] = telemetry
    with Path(args.output).open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result['nli'] is not None and not result['nli']['fixture_expectations_met']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
