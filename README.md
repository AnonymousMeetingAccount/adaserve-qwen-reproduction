# AdaServe on Qwen2.5 — a TP4 reproduction study

**Native AdaServe completed every full trace. In these runs, the adapted vLLM AR control had higher request attainment and goodput at all three loads.** At the 4.2 RPS label, AdaServe met 311 of 1,500 deadlines and delivered 179.17 qualifying tokens/s. The control met 1,498 and delivered 869.97 qualifying tokens/s.

We investigated the Qwen comparison in [Figures 8 and 9](https://www.pdl.cmu.edu/PDL-FTP/BigLearning/AdaServe_EuroSys_26.pdf#page=10) of [AdaServe, EuroSys 2026](https://doi.org/10.1145/3767295.3769315). Two differences limit what we can conclude.

* [Table 1](https://www.pdl.cmu.edu/PDL-FTP/BigLearning/AdaServe_EuroSys_26.pdf#page=9) reports Qwen TP2. We followed the public [Qwen experiment script](https://github.com/zikun-li/AdaServe-Artifact-Evaluation/blob/dbae1c30319f70c73b0f512ba2e5710003382786/exps/fig8%2C9/run_qwen_rps.sh#L12), which sets TP4.
* The [AR launch command](https://github.com/zikun-li/AdaServe-Artifact-Evaluation/blob/dbae1c30319f70c73b0f512ba2e5710003382786/exps/test.sh#L93) references a benchmark client we could not locate in the pinned artifact tree. We used a [local streaming client](replay.py) with vLLM 0.8.4 V0, bypassing HTTP. The two systems have different batching, timing and stopping behavior.

These measurements establish a discrepancy worth investigating under the released TP4 settings. They leave the paper's paired TP2 result unresolved.

## Complete traces

One run per method and trace, on a single node with four A100-SXM4-80GB GPUs. Both systems completed 3,600 of 3,600 requests. We ran AdaServe first at each load, in the order 4.2, 2.4, 3.4. There are no full-run repeats from which to estimate run-to-run variance.

| Trace label (RPS) | AdaServe met | Adapted AR met | AdaServe goodput (tokens/s) | Adapted AR goodput (tokens/s) |
|---:|---:|---:|---:|---:|
| 2.4 | 184/900 (20.44%) | 900/900 (100%) | 116.33 | 517.11 |
| 3.4 | 254/1,200 (21.17%) | 1,199/1,200 (99.92%) | 158.57 | 695.70 |
| 4.2 | 311/1,500 (20.73%) | 1,498/1,500 (99.87%) | 179.17 | 869.97 |

![Request attainment, qualifying token goodput and class attainment by nominal arrival rate](results.png)

The labels come from the original trace filenames. Each last scheduled arrival is at 360 s. Dividing request counts by that span gives 2.50, 3.33 and 4.17 requests/s. The three traces share requests, so the points are dependent.

### Where the difference appears

| 4.2 RPS class | AdaServe met | Adapted AR met | Mean AdaServe TPOT |
|---|---:|---:|---:|
| 33.6 ms | 0/887 | 885/887 | 77.45 ms |
| 50 ms | 0/302 | 302/302 | 99.51 ms |
| 150 ms | 311/311 | 311/311 | 108.71 ms |

All AdaServe goodput at this load came from the 150 ms class. The strictest class had the lowest mean TPOT of the three, yet no request in that class met its limit. Request content and class vary together. A causal test of priority would require controlling for request content.

One possible follow-up concerns the latency table. At 4.2 RPS, 752 rounds with an **inferred** lookup key of 256 had a median target-stage duration of 166.72 ms. The script's estimate is 66 ms. The measured stage includes host and runtime work. The key was reconstructed from counts, and the comparison cannot establish the source of the gap. See [diagnostics](METHODS.md#diagnostics).

### How to check the numbers

Run from a fresh checkout with Python 3.11. The first command uses the standard library. Plotting separately requires Matplotlib.

```sh
python3 -B verify.py
python3 -B plot.py --output check.png
```

[verify.py](verify.py) reconstructs pass counts and qualifying token sums from [TPOT bins](bins.csv), divides by measured service windows, checks class and paired totals, and verifies the [file hashes](SHA256SUMS). For example, AdaServe at 4.2 RPS produced 74,240 qualifying tokens over 414.353992 s. The control produced 317,494 over 364.946871 s. Goodput is calculated directly from the tokens of passing requests.

* [Full summary](summary.csv) · [Class counts](by_class.csv) · [Input, output and metric differences](pairs.csv)
* [Settings and source revisions](config.json) · [Trace and script hashes](upstream.sha256) · [Definitions, launch instructions and limitations](METHODS.md)

The public tables allow independent arithmetic checks. The event timings and token streams underlying the tables require a separate replay. This release omits request text, per-request records, token sequences, raw logs and weights.

## Separate checks

* **Reversed execution order, TP4.** On just the first 150 requests of the 4.2 file, the control ran first and met 150/150 (499.91 tokens/s). AdaServe met 31/150 (95.66 tokens/s). The shorter arrival window and drain change the workload. [Summary](prefix-summary.csv) · [Classes](prefix-by_class.csv) · [Paired counts](prefix-pairs.csv)
* **Native TP2 smoke test.** The first 32 requests of the 2.4 file completed on two GPUs. AdaServe met 5/32 (15.625%) and reported 23.25 tokens/s. We retained the example latency table and ran no matching AR control. This checks functionality only. [Counters and timing](tp2-smoke.json)

## Remaining reproducibility questions

Which target TP degree, vLLM client and engine revision, latency calibration, and timing endpoints produced the Qwen curves in Figures 8 and 9? A paired TP2 run with that client, checks on token sequences and repeated runs in both orders would help distinguish configuration effects from implementation effects.
