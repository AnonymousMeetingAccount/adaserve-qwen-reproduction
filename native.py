"""Render the native TP4 command or run it with an existing build and FP16 cache."""
import argparse
import json
import shlex
import subprocess
from pathlib import Path

from audit import TRACES, read_trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('exe', 'cache', 'trace-root', 'out'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.add_argument('--rps', choices=TRACES, required=True)
    p.add_argument('--prefix', type=int, choices=[150])
    p.add_argument('--execute', action='store_true', help='start GPU execution')
    a = p.parse_args()
    if a.prefix and a.rps != '4.2':
        p.error('the reverse-order prefix is only defined at 4.2')
    cfg = json.loads(Path(__file__).with_name('config.json').read_text())
    c = cfg['native']
    requests, _ = read_trace(a.trace_root, a.rps, a.prefix)
    trace = a.trace_root / f'emission_rps{a.rps}_ol256.json'
    if a.prefix:
        trace = a.out / trace.name
    table = c['latency_ms_by_key']
    items = [v for k, ms in table.items() for v in (k, float(ms))]
    # Match case in the upstream shell command. The FP16 cache uses lowercase paths.
    args = [a.exe, '-ll:gpu', cfg['target_tp'], '-ll:cpu', 8, '-ll:fsize', 38000,
            '-ll:zsize', 200000, '-ll:csize', 100000, '-ll:util', 8, '--fusion',
            '-cache-folder', str(a.cache).rstrip('/')+'/',
            '-llm-model', cfg['target'].replace('Instruct','instruct'),
            '-ssm-model', c['draft'].replace('Instruct','instruct'),
            '-trace', trace, '-output-file', a.out/'engine.log',
            '-tensor-parallelism-degree', cfg['target_tp'],
            '--max-sequence-length', cfg['context_limit'], '--max-output-length', cfg['output_limit'],
            '--max-requests-per-batch', c['max_requests'], '--max-tokens-per-batch', c['max_tokens_per_batch'],
            '--chunked-prefill', '--chunk-size', c['chunked_prefill_size'],
            '--spec-batch-size', c['spec_batch_size'],
            '--chunked-prefill-buffer-size', c['chunked_prefill_buffer_size'],
            '--batch-size-2-latency-ms', len(table), *items,
            '--max-tree-depth', c['tree_max_depth'], '--max-tree-width', c['tree_max_width'],
            '--min-tree-depth', c['tree_min_depth'], '--baseline-latency-ms', c['baseline_ms'],
            '--ssm-spec-latency-ms', c['ssm_spec_latency_ms'],
            '--max-tokens-per-ssm-batch', c['max_tokens_per_ssm_batch'],
            '--max-tokens-per-ssm-spec-batch', c['max_tokens_per_ssm_spec_batch']]
    cmd = [str(value) for value in args]
    print(shlex.join(cmd))
    if not a.execute:
        return
    a.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    if a.prefix:
        trace.write_text(json.dumps(requests))
    (a.out/'command').write_text(shlex.join(cmd)+'\n')
    with (a.out/'native.txt').open('x') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
