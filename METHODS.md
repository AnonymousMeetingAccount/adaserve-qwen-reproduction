# Methods and evidence boundaries

## Scope

The experiment includes prompt prefill and decoding. Both methods used the original ordered prompts and class labels, FP16 Qwen2.5-32B-Instruct TP4 and greedy generation. Native [FlexFlow spec_infer](https://github.com/flexflow/flexflow-serve/blob/7f07ba2bf98c505c86dd4c1bacb6384454fa37a5/inference/spec_infer/spec_infer.cc) also ran Qwen2.5-0.5B-Instruct TP1 on a shared GPU. Weights were checked against the revisions in [config.json](config.json).

| Setting | Native AdaServe | Adapted vLLM AR |
|---|---|---|
| Maximum requests | 80 | 512 |
| Prefill | Chunks of 1,024 | Chunking and prefix cache off |
| Speculation | Budget 256, SSM speculative positions 80, depth 3–5, maximum width 3 | None |
| Emission | Relative sleeps in the artifact | Absolute time targets, asynchronous in-process submission |
| Stop test | After a tree commit | After each token |
| Observation | Instrumented host timestamps | Receipt of nonempty token packets |

The scheduled traces are identical within each pair. Actual enqueue times differ. At 4.2 RPS the spans from first to last enqueue are 363.465 s and 360.006 s, respectively. The first method also has a smaller concurrency limit. These system comparisons cannot isolate the effect of a scheduling algorithm.

The input is BOS 151643 followed by the literal prompt encoded without extra special tokens. The native [Qwen EOS rule](https://github.com/flexflow/flexflow-serve/blob/7f07ba2bf98c505c86dd4c1bacb6384454fa37a5/inference/spec_infer/spec_infer.cc#L588-L597) uses BOS as the stop ID. The control suppresses default EOS and stops explicitly on 151643. We checked prompt ID hashes for all pairs. No mismatch was observed.

The output limit is min(256, 2048 − input length). At 4.2 RPS, 557 native requests exceeded their limit by 990 tokens in total because the check follows a full tree commit. Clipping only for analysis, retaining the original time, changes native goodput to 178.71 tokens/s. Even after clipping, 971 of 1,500 paired outputs differ. The event streams do not identify the cause. Output differences can affect the work performed by each engine.

## Scoring and fields

Let n include the first generated token and any generated stop token. The common audit uses the following definitions.

```text
TPOT_ms = 1000 × (finish_s − first_s) / n
pass = TPOT_ms ≤ request limit
attainment = passing requests / all requests
service_s = latest finish_s − earliest submit_s
goodput = sum of n for passing requests / service_s
throughput = sum of n for all requests / service_s
```

The three request limits are 1.2 × 28 = 33.6 ms, 50 ms and 150 ms. A single-token request has zero measured decode interval. The floating-point comparison allows 1e−8 ms on total duration. The request test excludes TTFT. The service window covers prefill, execution and drain. Native first and last use the first appended token and the request finish timestamp. AR uses the first and last packets adding tokens. See [native logging](native-logging.patch), [AR streaming](replay.py), [common scoring](audit.py) and [reconciliation](reconcile.py).

* In [summary.csv](summary.csv), raw columns preserve each system's reported measurements. The native SLO decision uses the shared verification end before cleanup. Native printed throughput excludes the first token, but native goodput includes it. AR raw elapsed time runs from replay origin through stream closure. Common columns use the equations above. Interval columns use n−1 for the TPOT test. Capped columns retain duration and clip token counts. Neither sensitivity changed pass counts in these full runs.
* In [by_class.csv](by_class.csv), tokens counts qualifying tokens only. Each class uses the full run duration. In [pairs.csv](pairs.csv), differences are native minus control. The suffix count covers pairs that become identical after clipping. The prefix files use the same schema.
* In [bins.csv](bins.csv), each row is an aggregate for one run, SLO class and TPOT interval. The intervals have inclusive upper bounds of 33.6, 50, 150 ms and infinity. Empty intervals are omitted. Here tokens includes all generated tokens within the interval. The verifier selects intervals at or below the class limit. The mean yield per request step uses (total tokens − request count) / decode steps.
* Native run IDs start with n, AR with a. Digits give the trace label in tenths of a request/s. A leading r marks the reversed 150-request diagnostic. The TP2 file uses native counters, with total_tokens excluding first tokens. TP2 used 65,000 instead of 38,000 for the framebuffer setting.
* The vLLM runs emitted Future state and resource cleanup warnings during shutdown. The streams were complete with successful process exits. We retained the measurements and cannot rule out unmeasured instrumentation or runtime effects.

## Diagnostics

[stages.csv](stages.csv) groups observed verification positions, including prompt positions, into 128-position intervals. The all row covers all rounds. [depth-check.csv](depth-check.csv) groups rounds with draft work by draft step count. The reference window is (draft steps + 1) × 33.6 ms. Neither table measures GPU kernel time alone.

[budget-estimates.csv](budget-estimates.csv) reconstructs a nominal lookup key before clipping. For the settings in this study, put P = Ver.Tok − Spc.Tok. The inferred key is 256 for P = 0, otherwise min(1024, 128 × (3 + floor(P/128))). See [budget selection](https://github.com/flexflow/flexflow-serve/blob/7f07ba2bf98c505c86dd4c1bacb6384454fa37a5/src/runtime/request_manager.cc#L960-L1002), [clipping](https://github.com/flexflow/flexflow-serve/blob/7f07ba2bf98c505c86dd4c1bacb6384454fa37a5/src/runtime/request_manager.cc#L2220-L2249) and [lookup](https://github.com/flexflow/flexflow-serve/blob/7f07ba2bf98c505c86dd4c1bacb6384454fa37a5/src/runtime/request_manager.cc#L4246-L4259). The table keys are inferred from logs. They do not establish the graph size or the exact device execution time.

## Replaying with separate model and build preparation

The public package supplies configuration, instrumentation, the AR client, an equivalent native command generator and analysis code. It assumes access to public upstream dependencies and model weights. It contains no prebuilt executables or prepared caches. Use a separate checkout and private output directory. Logs can contain prompts and generated token IDs.

```bash
export EVIDENCE="$PWD"
git clone https://github.com/zikun-li/AdaServe-Artifact-Evaluation.git artifact
export ART="$PWD/artifact"
git -C "$ART" checkout --detach dbae1c30319f70c73b0f512ba2e5710003382786
git -C "$ART" submodule update --init --recursive adaserve
(cd "$ART" && shasum -a 256 -c "$EVIDENCE/upstream.sha256")
export TRACE_ROOT="$ART/exps/fig8,9"
python3 -B -m unittest discover -v
git -C "$ART/adaserve" apply "$EVIDENCE/native-logging.patch"
git -C "$ART/adaserve" apply "$EVIDENCE/token-ids.patch"
```

The executor was built from [7f07ba2](https://github.com/flexflow/flexflow-serve/tree/7f07ba2bf98c505c86dd4c1bacb6384454fa37a5). Apply the two logging patches in order before building. The patches record timestamps and print ID lists after timing. They leave the scheduler and model operations unchanged. Build characteristics were Ubuntu 22.04, SM80, CUDA 12.4.1, GCC 11.4, CMake 3.27.7, Ninja, cuDNN 9.5.1, NCCL 2.23.4 and Rust 1.82. Only spec_infer and dependencies were built, with NCCL enabled and Python bindings disabled. The build used pre-staged headers, Rust tokenizers 0.13.4 and unicode-segmentation 1.12.0. The environment requires separate installation.

Use the [separate weight exporter revision](https://github.com/flexflow/flexflow-serve/blob/87343f295e41ba5ecc99087da304160b4a2991e5/python/flexflow/serve/models/llama.py#L275-L286). The experiment supplied FP16 tensors by reading the pinned safetensor shards and used the export methods from that revision. The smaller model uses tied embeddings. For AR we used vLLM 0.8.4, transformers 4.51.3 and tokenizers 0.21.4.

After building, set EXE to the spec_infer executable, CACHE to the converted FlexFlow cache, MODEL to the original target directory, AR_PY to the vLLM environment's Python, and OUT to a new private run directory. Use the correct runtime libraries for each process. The following shows one full pair. Run methods separately in the recorded order in config.json.

```bash
set -e
umask 077
export CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
RPS=4.2
python3 native.py --rps "$RPS" --exe "$EXE" --cache "$CACHE" \
  --trace-root "$TRACE_ROOT" --out "$OUT/native" --execute
"$AR_PY" -B replay.py --rps "$RPS" --model "$MODEL" --ff-cache "$CACHE" \
  --trace "$TRACE_ROOT/emission_rps${RPS}_ol256.json" --out "$OUT/ar"
python3 -B reconcile.py --trace-root "$TRACE_ROOT" --output "$OUT/audit" \
  --native "$RPS" "$OUT/native" --ar "$RPS" "$OUT/ar" --no-plots
python3 -B aggregate.py "$OUT/audit" > "$OUT/histogram.csv"
```

Omit --execute to print the native command. The recorded run used the artifact's command generator with isolated paths. The new wrapper was checked against the upstream arguments locally. For the reversed diagnostic, run prefix_ids.py in place of replay.py with --limit 150 first, then native.py with --prefix 150, and add --prefix 150 to reconcile.py. Use a new output directory. The tests use synthetic records only for validation. No synthetic data enter the result tables.
