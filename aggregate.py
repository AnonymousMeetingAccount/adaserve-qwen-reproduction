"""Generate a TPOT histogram from private reconcile.py request tables."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

LIMITS = (33.6, 50.0, 150.0)


def aggregate(folder):
    grouped = defaultdict(Counter)
    with (folder / 'summary.csv').open() as stream:
        runs = list(csv.DictReader(stream))
    for run in runs:
        filename = "{method}-rps{rps}-{repeat}-requests.csv".format(**run)
        with (folder / filename).open() as stream:
            records = list(csv.DictReader(stream))
        if not records or len(records) != int(run['n']):
            raise ValueError('incomplete run')
        span = max(float(r['finish_s']) for r in records) - min(float(r['submit_s']) for r in records)
        if abs(span - float(run['service_s'])) > 1e-8:
            raise ValueError('clock mismatch')
        for r in records:
            n, slo = int(r['generated_tokens']), float(r['slo_ms'])
            dt = 1000 * (float(r['finish_s']) - float(r['first_s'])) if n > 1 else 0
            if n < 1 or dt < 0 or r['error'] or slo not in LIMITS:
                raise ValueError('invalid request')
            upper = next((limit for limit in LIMITS if dt <= limit * n + 1e-8), float('inf'))
            if str(upper <= slo) != r['common_met'] or abs(dt/n - float(r['common_tpot_ms'])) > 1e-8:
                raise ValueError('score mismatch')
            key = (run['run'], slo, upper)
            grouped[key].update(requests=1, tokens=n, eos=int(r['eos'] == 'True'),
                                decode_steps=int(r['request_steps']),
                                excess_tokens=int(r['overrun_tokens']),
                                excess_requests=int(int(r['overrun_tokens']) > 0))
    return grouped


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('usage: python aggregate.py RECONCILED_DIR [...] > bins.csv')
    writer = csv.writer(sys.stdout, lineterminator='\n')
    fields = 'requests tokens eos decode_steps excess_tokens excess_requests'.split()
    writer.writerow(['run', 'slo_ms', 'upper_ms'] + fields)
    for path in sys.argv[1:]:
        for key, counts in sorted(aggregate(Path(path)).items()):
            writer.writerow([*key] + [counts[k] for k in fields])
