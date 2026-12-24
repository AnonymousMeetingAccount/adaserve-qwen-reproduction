"""Streaming AR control for the Qwen AdaServe artifact. Never starts an HTTP server."""
import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import struct
import sys
import time

TRACES = {
    "4.2": (1500, "61a9478288114308063cbcb61d764de20d31742ce98e57fbc327dc1641f53d4c"),
    "2.4": (900, "a33e8522ae127df5a57114f4783328e834e7e2acabaa4ef9dc7b6ebe6d9655e4"),
    "3.4": (1200, "14abd99099d76b52577752cf455bb020d143218393e99247f18e4a53ae1ba210"),
}
SLOS = {1.2: 33.6, -50: 50, -150: 150}
# spec_infer.cc:590-596 resets Qwen EOS to the config's BOS, not chat EOS.
BOS = 151643
MAX_LEN = 2048
SAMPLE = dict(temperature=0.0, ignore_eos=True, stop_token_ids=[BOS], detokenize=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(ids):
    return sha(struct.pack(f"<{len(ids)}I", *ids))


def snapshot(out, info):
    tmp = out / "run.json.tmp"
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    tmp.replace(out / "run.json")


def load_trace(path, rate, limit):
    blob = path.read_bytes()
    expected_n, expected_sha = TRACES[rate]
    if sha(blob) != expected_sha:
        raise ValueError(f"wrong trace sha256 for {rate}: {sha(blob)}")
    rows = json.loads(blob)
    if len(rows) != expected_n or not 1 <= (limit if limit is not None else len(rows)) <= len(rows):
        raise ValueError("invalid trace size or prefix")
    times = [row["emission_time_ms"] for row in rows]
    if times[0] != 0 or times[-1] != 360000 or times != sorted(times):
        raise ValueError("unexpected arrival times")
    if not all(row["output_length"] == 256 and row["slo_ratio"] in SLOS for row in rows):
        raise ValueError("invalid output length or SLO class")
    return rows[:limit]


def tokenizer(model, cache, info):
    from tokenizers import Tokenizer, __version__
    config = json.loads((model / "config.json").read_bytes())
    fields = dict(architectures=["Qwen2ForCausalLM"], bos_token_id=BOS,
                  hidden_size=5120, num_hidden_layers=64, vocab_size=152064)
    blob = (model / "tokenizer.json").read_bytes()
    if any(config.get(k) != v for k, v in fields.items()):
        raise ValueError("unexpected target config")
    if cache is not None:
        name = Path("qwen/qwen2.5-32b-instruct")
        ff_cfg = json.loads((cache / "configs" / name / "config.json").read_bytes())
        if any(ff_cfg.get(k) != v for k, v in fields.items()):
            raise ValueError("native target mismatch")
        if blob != (cache / "tokenizers" / name / "tokenizer.json").read_bytes():
            raise ValueError("native tokenizer mismatch")
    info.update(tokenizers_version=__version__, tokenizer_sha256=sha(blob),
                ff_cache_checked=cache is not None, config_eos=config["eos_token_id"],
                config_sha256=sha((model / "config.json").read_bytes()))
    return Tokenizer.from_file(str(model / "tokenizer.json"))


def encode(tok, row):
    # request_manager.cc:655-668 inserts BOS and encodes the literal trace prompt.
    ids = [BOS] + tok.encode(row["prompt"], add_special_tokens=False).ids
    cap = min(row["output_length"], MAX_LEN - len(ids))
    if cap < 1:
        raise ValueError("input exceeds native context")
    return ids, cap


def options(version, model):
    opts = dict(model=str(model), dtype="float16", tensor_parallel_size=4,
                pipeline_parallel_size=1, enable_prefix_caching=False,
                max_num_seqs=512, enable_chunked_prefill=False,
                generation_config="vllm")
    if version.split("+")[0] == "0.8.4":
        opts.update(max_seq_len_to_capture=MAX_LEN, disable_log_requests=True)
    elif version.split("+")[0] == "0.25.1":
        # V1 removed max_seq_len_to_capture. Keep the same request-level cap.
        opts.update(enable_log_requests=False)
    else:
        raise ValueError(f"unverified vLLM {version}")
    return opts


def new_engine(model, info, out):
    version = importlib.metadata.version("vllm")
    opts = options(version, model)
    if version.split("+")[0] == "0.8.4":
        # 0.8.4 V1 overrides enable_chunked_prefill=False.
        os.environ["VLLM_USE_V1"] = "0"
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    info.update(vllm_version=version, engine_options=opts, status="loading")
    snapshot(out, info)
    import torch
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    if torch.cuda.device_count() != 4:
        raise RuntimeError("expected four visible GPUs")
    info.update(torch_version=torch.__version__, cuda=torch.version.cuda)
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**opts))
    info["engine_class"] = type(engine).__module__ + "." + type(engine).__name__
    return engine, SamplingParams


def close_engine(engine):
    if hasattr(engine, "shutdown"):
        engine.shutdown()  # V1
    else:
        engine.shutdown_background_loop()  # V0
        engine.engine.model_executor.shutdown()


def summary(record, output, cap, reason):
    n = len(output)
    if not 1 <= n <= cap or BOS in output[:-1]:
        raise RuntimeError("bad length or output after native EOS")
    eos = output[-1] == BOS
    if not ((reason == "stop" and eos) or (reason == "length" and n == cap)):
        raise RuntimeError(f"unexpected finish {reason}, n={n}, cap={cap}, eos={eos}")
    decode_ms = (record["finish_s"] - record["first_s"]) * 1000
    record.update(eos=eos, output_sha256=digest(output), generated_tokens=n,
                  finish_reason=reason, decode_ms=decode_ms, tpot_ms=decode_ms / n,
                  attained=decode_ms <= n * SLOS[record["slo_ratio"]] + 1e-8,
                  tpot_n_minus_one_ms=decode_ms / (n - 1) if n > 1 else None)


async def stream(i, row, tok, engine, params, now, log, events):
    record = {k: row[k] for k in ("emission_time_ms", "slo_ratio", "input_length", "output_length")}
    record.update(index=i, dispatch_s=now(), submit_s=None, first_s=None, finish_s=None, generated_tokens=0,
                  finish_reason=None, error=None)
    output, times, counts = [], [], []
    final = False
    try:
        ids, cap = encode(tok, row)
        record.update(prompt_tokens=len(ids), prompt_sha256=digest(ids), cap=cap)
        sample = params(**SAMPLE, max_tokens=cap)
        record["submit_s"] = now()
        async for packet in engine.generate({"prompt_token_ids": ids}, sample, str(i)):
            ts = now()
            if final or len(packet.outputs) != 1:
                raise RuntimeError("unexpected stream structure")
            choice = packet.outputs[0]
            current = list(choice.token_ids)  # CUMULATIVE in both pinned versions
            if current[:len(output)] != output:
                raise RuntimeError("non-cumulative token IDs")
            if len(current) > len(output):
                counts.append(len(current) - len(output))
                times.append(ts)
                output = current
                record.update(first_s=times[0], finish_s=ts, generated_tokens=len(output))
            if packet.finished:
                final = True
                record["finish_reason"] = choice.finish_reason
                record["stop_reason"] = choice.stop_reason
        record["stream_end_s"] = now()
        if not final:
            raise RuntimeError("missing final packet")
        summary(record, output, cap, record["finish_reason"])
        record.update(first_packet_tokens=counts[0], max_packet_tokens=max(counts))
    except BaseException as exc:
        record.update(error=f"{type(exc).__name__}: {exc}", stream_end_s=now())
        raise
    finally:
        print(json.dumps(record), file=log, flush=True)
        print(json.dumps(dict(index=i, emission_s=times, new_tokens=counts)), file=events, flush=True)
    return record


async def run_trace(rows, tok, engine, params, out, info):
    with (out / "requests.jsonl").open("x") as log, (out / "emissions.jsonl").open("x") as events:
        info.update(status="running")
        snapshot(out, info)
        print(f"begin replay n={len(rows)}", flush=True)

        def now():
            return (time.monotonic_ns() - origin) / 1e9

        # A gate orders near-simultaneous submissions, never waits for generation.
        gates = [asyncio.Event() for _ in rows]
        gates[0].set()

        async def scheduled(i, row):
            await gates[i].wait()
            target = row["emission_time_ms"] / 1000
            while (wait := target - now()) > 0:
                await asyncio.sleep(wait)
            if i + 1 < len(gates):
                gates[i+1].set()
            return await stream(i, row, tok, engine, params, now, log, events)

        tasks = [asyncio.create_task(scheduled(i, row)) for i, row in enumerate(rows)]
        info["start_utc_ns"] = time.time_ns()
        origin = time.monotonic_ns()
        try:
            records = await asyncio.gather(*tasks)
        finally:
            info.update(client_elapsed_s=now(), elapsed_s=now())
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            info.update(completed=sum(not t.cancelled() and t.exception() is None for t in tasks))
    elapsed = max(r["stream_end_s"] for r in records)
    start = min(r["submit_s"] for r in records)
    tokens = sum(r["generated_tokens"] for r in records)
    met = [r for r in records if r["attained"]]
    info.update(elapsed_s=elapsed, submit_start_s=start, generated_tokens=tokens,
                attainment=len(met) / len(rows), throughput=tokens / elapsed,
                multi_token_first_packets=sum(r["first_packet_tokens"] > 1 for r in records),
                max_packet_tokens=max(r["max_packet_tokens"] for r in records),
                goodput=sum(r["generated_tokens"] for r in met) / elapsed,
                max_submit_lag_ms=max(r["submit_s"] * 1000 - r["emission_time_ms"] for r in records))


async def launch(args, info):
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    rows = load_trace(args.trace, args.rps, args.limit)
    info.update(n=len(rows), status="validated", trace_sha256=TRACES[args.rps][1],
                full=len(rows) == TRACES[args.rps][0], rps=float(args.rps),
                trace_end_ms=rows[-1]["emission_time_ms"], sampling=SAMPLE,
                bos=BOS, max_len=MAX_LEN, baseline_latency_ms=28)
    tok = tokenizer(args.model, args.ff_cache, info)
    if args.dry_run:
        caps = [encode(tok, row)[1] for row in rows]
        info.update(status="dry-run", capped=sum(n < 256 for n in caps), min_cap=min(caps))
        return
    t = time.monotonic()
    engine, params = new_engine(args.model, info, args.out)
    try:
        info.update(engine_init_s=time.monotonic() - t)
        await run_trace(rows, tok, engine, params, args.out, info)
    finally:
        close_engine(engine)
    info["status"] = "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rps", required=True, choices=TRACES)
    parser.add_argument("--limit", type=int, help="exploratory prefix of the verified file")
    parser.add_argument("--ff-cache", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="validate without importing vLLM")
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    info = dict(argv=sys.argv, pid=os.getpid(), python=sys.version, client_sha256=sha(Path(__file__).read_bytes()))
    try:
        asyncio.run(launch(args, info))
    except BaseException as exc:
        info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        snapshot(args.out, info)
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
