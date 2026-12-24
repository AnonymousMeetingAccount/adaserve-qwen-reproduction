"""Verify public tables without the original requests, a GPU or third-party packages."""
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def check(observed, expected, field, tolerance=1e-7):
    if not math.isclose(float(observed), float(expected), abs_tol=tolerance, rel_tol=0):
        raise ValueError(f'{field}: observed {observed}, expected {expected}')


def unique(rows, **match):
    matches = [r for r in rows if all(r[k] == v for k, v in match.items())]
    if len(matches) != 1:
        raise ValueError(f'expected one match for {match}')
    return matches[0]


def count(bins, field):
    return sum(int(b[field]) for b in bins)


def audit_run(run, classes, bins):
    name, service = run['run'], float(run['service_s'])
    selected = [b for b in bins if b['run'] == name]
    for limit in ('33.6', '50', '150', 'all'):
        group = [b for b in selected if limit == 'all' or float(b['slo_ms']) == float(limit)]
        passed = [b for b in group if float(b['upper_ms']) <= float(b['slo_ms'])]
        n, met = count(group, 'requests'), count(passed, 'requests')
        tokens, earned = count(group, 'tokens'), count(passed, 'tokens')
        score, goodput = 100 * met / n, earned / service
        published = unique(classes, run=name, limit=limit)
        for k, v in dict(n=n, met=met, tokens=earned, met_pct=score, goodput=goodput,
                         mean_output=tokens/n, eos=count(group,'eos')).items():
            check(published[k], v, f'{name}/{limit}/{k}')
        if limit != 'all':
            check(run[f'class_{limit}_pct'], score, limit)
    raw_time = float(run['source_elapsed_s'])
    native = run['method'] == 'native'
    net = tokens - n if native else tokens
    metrics = dict(n=n, completed=n, failed=0, tokens=tokens, common_met=met, common_tokens=earned,
                   common_attainment_pct=score, common_goodput=goodput, throughput=tokens/service,
                   eos=count(group,'eos'), mean_length=tokens/n, overrun_tokens=count(group,'excess_tokens'),
                   overrun_requests=count(group,'excess_requests'),
                   mean_generated_tokens_per_step=(tokens-n)/count(group,'decode_steps'))
    for k, v in metrics.items():
        check(run[k], v, f'{name}/{k}')
    for k, v in [('raw_throughput', net/raw_time), ('raw_attainment_pct', score), ('raw_goodput', earned/raw_time)]:
        check(run[k], v, f'{name}/{k}', 0.00501 if native else 1e-7)
    print(f'{name:5} {met:4}/{n:<4} {score:7.2f}%  {earned:6} / {service:.6f} s = {goodput:7.2f} tokens/s')
    return score, goodput


def verify():
    config = json.loads((HERE / 'config.json').read_text())
    bins = read('bins.csv')
    labels = config['full_run_order'] + config['diagnostic_order']
    if set(labels) != {b['run'] for b in bins}:
        raise ValueError('unexpected run labels')
    keys = set()
    for b in bins:
        key = (b['run'], float(b['slo_ms']), float(b['upper_ms']))
        limits = list(config['slo_ms'].values())
        if key in keys or key[1] not in limits or key[2] not in limits + [math.inf]:
            raise ValueError(f'invalid bin {key}')
        keys.add(key)
    for prefix, order, expected in [('', labels[:6], {'2.4':900, '3.4':1200, '4.2':1500}),
                                    ('prefix-', labels[6:], {'4.2':150})]:
        runs, classes, pairs = [read(prefix + f + '.csv') for f in ('summary','by_class','pairs')]
        check(len(runs), len(order), 'runs')
        check(len(classes), 4*len(order), 'classes')
        check(len(pairs), len(expected), 'pairs')
        measured = {name:audit_run(unique(runs, run=name), classes, bins) for name in order}
        for label, n in expected.items():
            pair = unique(pairs, rps=label)
            sides = [unique(runs, rps=label, method=m) for m in ('native', 'ar')]
            for side in sides:
                check(side['n'], n, 'trace size')
                if not prefix:
                    check(side['scheduled_last_s'], 360, 'trace span')
            left, right = [measured[r['run']] for r in sides]
            check(pair['n'], n, 'paired size')
            check(pair['prompt_hash_mismatches'], 0, 'input mismatches')
            check(pair['common_attainment_delta_pp'], left[0]-right[0], 'attainment difference')
            check(pair['common_goodput_delta'], left[1]-right[1], 'goodput difference')
            check(pair['output_hash_mismatches'], n-int(pair['identical']), 'output mismatches')
            check(pair['capped_mismatch_n'], n-int(pair['identical'])-int(pair['suffix_beyond_cap']), 'capped')
    smoke = json.loads((HERE / 'tp2-smoke.json').read_text())
    classes = list(smoke['slo_attainment_by_scale'].values())
    check(count(classes, 'completed'), 32, 'smoke requests')
    check(100 * count(classes, 'met')/32, smoke['unrounded_checks']['slo_attainment'], 'smoke attainment')
    check(count(classes, 'tokens')/smoke['observed_elapsed_s'], smoke['unrounded_checks']['goodput'], 'smoke goodput')
    print('TP2 smoke check passed separately.')
    for line in (HERE / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'checksum mismatch for {name}')
    print('Public totals, class counts, paired deltas and file checksums verified.')


if __name__ == '__main__':
    verify()
