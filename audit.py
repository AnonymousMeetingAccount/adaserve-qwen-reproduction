#!/usr/bin/env python3
"""Offline audit of pinned Qwen AdaServe and adapted vLLM AR traces. No GPU dependencies."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import struct
import sys
from collections import Counter
from pathlib import Path

# The label on the artifact, not n / runtime.
TRACES = {
    "2.4": (900, "a33e8522ae127df5a57114f4783328e834e7e2acabaa4ef9dc7b6ebe6d9655e4"),
    "3.4": (1200, "14abd99099d76b52577752cf455bb020d143218393e99247f18e4a53ae1ba210"),
    "4.2": (1500, "61a9478288114308063cbcb61d764de20d31742ce98e57fbc327dc1641f53d4c"),
}
SLOS = {1.2: 1.2 * 28, -50: 50, -150: 150}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def read_trace(root, label, prefix):
    n, digest = TRACES[label]
    path = root / f"emission_rps{label}_ol256.json"
    require(sha(path) == digest, f"unexpected artifact digest: {path}")
    trace = json.loads(path.read_bytes())
    require(len(trace) == n and trace[0]["emission_time_ms"] == 0
            and trace[-1]["emission_time_ms"] == 360000, "bad trace span or length")
    require(all(t["output_length"] == 256 and t["slo_ratio"] in SLOS for t in trace), "bad trace settings")
    if prefix is not None:
        require(1 < prefix < n, "prefix must identify a strict subset")
    return trace[:prefix], digest


def pct(n, total):
    return 100 * n / total if total else None


def stats(values):
    x = sorted(values)
    if not x:
        return {}
    return {"mean": statistics.fmean(x), "min": x[0], "max": x[-1],
            "p50": statistics.median(x), "p95": x[math.ceil(.95 * len(x))-1]}


def extract(text, name):
    items = re.findall(r"^\s*" + name + r"\((.*)\)\s*$", text, re.MULTILINE)
    require(len(items) == 1, f"missing or ambiguous native field {name}")
    return items[0]


def native_summary(text):
    fields = ["slo_attainment", "goodput", "total_time_ms", "throughput_tokens_per_sec",
              "throughput_requests_per_sec", "mean_generated_tokens_per_step"]
    raw = {k: float(extract(text, k).rstrip("%")) for k in fields}
    raw["total_tokens"] = int(extract(text, "total_tokens"))
    raw["completed"], raw["registered"] = map(int, extract(text, "total_requests").split("/"))
    scales = re.findall(r"([-\d.]+)\s*:\s*([\d.]+)%\s*\((\d+)/(\d+)\)",
                        extract(text, "slo_attainment_by_scale"))
    raw["slo_attainment_by_scale"] = {
        float(key): {"pct": float(p), "met": int(m), "completed": int(c)}
        for key, p, m, c in scales
    }
    return raw


def native_steps(text):
    header = re.search(r"^\|\s*Step\s*\|.*$", text, re.MULTILINE)
    require(header, "no native step table")
    columns = [f.strip() for f in header[0].strip("|").split("|")]
    values = []
    for line in text[header.end():].splitlines():
        if not line.startswith("|"):
            if values:
                break
            continue
        fields = [f.strip() for f in line.strip("|").split("|")]
        require(len(fields) == len(columns), f"partial table row {len(values)}")
        row = dict(zip(columns, [float(v) if v != "N/A" else None for v in fields]))
        require(row["Step"] == len(values), "non-contiguous step table")
        values.append(row)
    require(values, "empty step table")
    return values


def common_row(index, source, prompt_n, n, sent, first, finish, eos, steps, error=None):
    row = dict(index=index, slo_ratio=source["slo_ratio"], slo_ms=SLOS[source["slo_ratio"]],
               scheduled_ms=source["emission_time_ms"], prompt_tokens=prompt_n,
               generated_tokens=n, eos=eos, request_steps=steps, submit_s=sent,
               first_s=first, finish_s=finish, error=error)
    if error is not None:
        return row
    require(0 <= sent <= first <= finish and n > 0 and math.isfinite(finish)
            and 0 < prompt_n < 2048, f"invalid times or lengths for {index}")
    duration_ms = (finish - first) * 1000 if n > 1 else 0
    limit = min(source["output_length"], 2048 - prompt_n)
    require(eos or n >= limit, f"short output without EOS for {index}")
    # The absolute tolerance absorbs only floating point cancellation in relative seconds.
    row.update(common_tpot_ms=duration_ms / n,
               common_met=duration_ms <= n * row["slo_ms"] + 1e-8,
               interval_tpot_ms=duration_ms / (n-1) if n > 1 else None,
               interval_met=n == 1 or duration_ms <= (n-1) * row["slo_ms"] + 1e-8,
               overrun_tokens=max(0, n - limit))
    return row


def parse_native(path, trace):
    data = path.read_text(errors="replace")
    require(data.count("[Profiling Statistics]") == 1, "missing/duplicate native profile")
    body = data.split("[Profiling Statistics]")[1]
    require("----------inference finished--------------" in body, "unclean native termination")
    raw = native_summary(body)
    steps = native_steps(body)
    clock = re.findall(r"^ADA_CLOCK (\d+) (\d+)$", body, re.MULTILINE)
    require(len(clock) == 1, "missing/duplicate ADA_CLOCK")
    start, stop = map(int, clock[0])
    audit = re.findall(r"^ADA_REQ (.*)$", body, re.MULTILINE)
    require(len(audit) == len(trace) == raw["completed"] == raw["registered"],
            f"incomplete coverage: audit={len(audit)}, expected={len(trace)}")
    streams = re.findall(r"^ADA_IDS (\d+) (.*)$", body, re.MULTILINE)
    token_streams = dict(streams)
    require(not streams or len(token_streams) == len(streams) == len(audit), "partial or duplicate ADA_IDS")
    rows = []
    for index, line in enumerate(sorted(audit, key=lambda x: int(x.split()[0]))):
        (guid, ratio, done, queued, admitted, first, decode, finish, latency,
         prompt, n, count, attained, eos) = line.split()
        queued, admitted, first, decode, finish = map(int, (queued, admitted, first, decode, finish))
        n, count, latency = int(n), int(count), float(latency)
        require(int(guid) == 1000000 + index and float(ratio) == trace[index]["slo_ratio"],
                f"GUID / SLO mismatch for {index}")
        require(done == "1" and 0 < queued <= admitted <= first <= finish <= stop
                and (first <= decode <= finish or (not decode and n == 1))
                and 0 <= latency <= (finish - decode) / 1000.0 + 1e-8, f"native state for {index}")
        if index == 0:
            origin = queued
        row = common_row(index, trace[index], int(prompt), n, (queued-origin)/1e6,
                         (first-origin)/1e6, (finish-origin)/1e6, eos == "1", count)
        if streams:
            ids = list(map(int, token_streams[guid].split()))
            generated = ids[int(prompt):]
            require(len(generated) == n and ids[0] == 151643 and (generated[-1] == 151643) == row["eos"]
                    and 151643 not in generated[:-1], f"native EOS, BOS or length mismatch for {index}")
            row.update(prompt_sha256=digest(ids[:int(prompt)]), output_sha256=digest(generated))
        row.update(guid=int(guid), admit_s=(admitted-origin)/1e6,
                   start_decode_s=(decode-origin)/1e6 if decode else None,
                   official_decode_ms=latency, official_tpot_ms=latency/n,
                   printed_tpot_ms=(finish-decode)/1000/n if decode else 0,
                   official_met=attained == "1")
        require(row["official_met"] == (latency <= row["slo_ms"] * n),
                f"SLO decision mismatch for {index}")
        rows.append(row)
    elapsed = (stop - start) / 1e6
    require(elapsed > 0, "bad service clock")
    checks = {
        "slo_attainment": pct(sum(r["official_met"] for r in rows), len(rows)),
        "total_time_ms": elapsed * 1000,
        "throughput_tokens_per_sec": sum(r["generated_tokens"]-1 for r in rows) / elapsed,
        "throughput_requests_per_sec": len(rows) / elapsed,
        "goodput": sum(r["generated_tokens"] for r in rows if r["official_met"]) / elapsed,
        "mean_generated_tokens_per_step": (sum(r["generated_tokens"]-1 for r in rows)
                                           / sum(r["request_steps"] for r in rows)),
    }
    for field, value in checks.items():
        require(abs(value - raw[field]) <= 0.005001, f"{field} differs: {value} vs {raw[field]}")
    require(set(raw["slo_attainment_by_scale"]) == {r["slo_ratio"] for r in rows}, "missing class")
    for ratio, observed in raw["slo_attainment_by_scale"].items():
        members = [r for r in rows if r["slo_ratio"] == ratio]
        require(observed["completed"] == len(members)
                and observed["met"] == sum(r["official_met"] for r in members)
                and abs(observed["pct"] - pct(observed["met"], len(members))) <= 0.005001,
                f"native class audit failed for {ratio}")
        observed["tokens"] = sum(r["generated_tokens"] for r in members if r["official_met"])
        observed["goodput"] = observed["tokens"] / elapsed
    require(raw["total_tokens"] == sum(r["generated_tokens"]-1 for r in rows)
            == sum(s["Gen.Tok"] or 0 for s in steps), "native generation counters disagree")
    raw["verified_request_steps"] = sum(s["Dec.Req"] or 0 for s in steps)
    require(raw["verified_request_steps"] == sum(r["request_steps"] for r in rows),
            "verification count differs from request records")
    raw.update(clock_start_us=start, clock_end_us=stop, first_enqueue_us=origin,
               observed_elapsed_s=elapsed, unrounded_checks=checks,
               slo_flips_on_common_clock=sum(r["official_met"] != r["common_met"] for r in rows),
               overrun_requests=sum(bool(r["overrun_tokens"]) for r in rows),
               ssm_steps=sum(s.get("SSM.Stp") or 0 for s in steps),
               ssm_latency_ms=stats([s["SSM.Lat"] for s in steps if s.get("SSM.Lat") is not None]),
               llm_latency_ms=stats([s["LLM.Lat"] for s in steps if s.get("LLM.Lat") is not None]),
               multi_token_steps=sum((s["Gen.Tok"] or 0) > (s["Dec.Req"] or 0) for s in steps),
               steps_above_256_spec=sum((s["Spc.Tok"] or 0) > 256 for s in steps),
               max_spec=max(s["Spc.Tok"] or 0 for s in steps),
               max_verify=max(s["Ver.Tok"] or 0 for s in steps),
               speculative_tokens=sum(s["Spc.Tok"] or 0 for s in steps),
               verification_tokens=sum(s["Ver.Tok"] or 0 for s in steps),
               decoded_requests_peak=max(s["Dec.Req"] or 0 for s in steps))
    return rows, raw, steps


def parse_ar(directory, trace, digest, label):
    info = json.loads((directory / "run.json").read_bytes())
    data = [json.loads(line) for line in (directory / "requests.jsonl").read_bytes().splitlines() if line]
    require(info["n"] == len(trace) and float(info["rps"]) == float(label), "AR settings mismatch")
    require(info["trace_sha256"] == digest, "AR artifact hash mismatch")
    events = [json.loads(line) for line in (directory / "emissions.jsonl").read_bytes().splitlines() if line]
    packets = {int(r["index"]): r for r in events}
    require(len(packets) == len(events), "duplicate AR events")
    records = {int(r["index"]): r for r in data}
    require(len(records) == len(data) and set(records) <= set(range(len(trace))), "duplicate or bad AR index")
    rows = []
    for i, source in enumerate(trace):
        if i not in records:
            rows.append(common_row(i, source, None, 0, None, None, None, None, None, "missing"))
            continue
        request = records[i]
        for field in ("emission_time_ms", "slo_ratio", "input_length", "output_length"):
            require(request[field] == source[field], f"AR {field} mismatch for {i}")
        n = request.get("generated_tokens") or 0
        row = common_row(i, source, request.get("prompt_tokens"), n, request.get("engine_submit_s"),
                         request.get("first_s"), request.get("finish_s"), request.get("eos"),
                         n - 1 if n else None, request.get("error"))
        if row["error"] is None:
            require(row["overrun_tokens"] == 0
                    and 0 <= request["submit_s"] <= row["submit_s"] <= row["first_s"]
                    and row["finish_s"] <= request["stream_end_s"],
                    f"bad AR output or clock for {i}")
            require(row["common_met"] == request["attained"] and
                    abs(row["common_tpot_ms"] - request["tpot_ms"]) < 1e-8, f"AR SLO mismatch for {i}")
            event = packets[i]
            ts, counts = event["emission_s"], event["new_tokens"]
            require(len(ts) == len(counts) and ts == sorted(ts) and sum(counts) == n and min(counts) > 0
                    and ts[0] == row["first_s"] and ts[-1] == row["finish_s"], f"AR packets for {i}")
            row.update(packet_count=len(ts), max_tokens_in_packet=max(counts))
        row.update(finish_reason=request.get("finish_reason"), stream_end_s=request.get("stream_end_s"),
                   client_submit_s=request.get("submit_s"), prompt_sha256=request.get("prompt_sha256"),
                   output_sha256=request.get("output_sha256"))
        rows.append(row)
    if info["status"] == "ok":
        require(not any(r["error"] is not None for r in rows), "errors on successful AR run")
        elapsed = max(r["stream_end_s"] for r in rows) - min(r["client_submit_s"] for r in rows)
        require(elapsed > 0 and abs(elapsed-info["elapsed_s"]) < 1e-8, "AR service duration mismatch")
        met = [r for r in rows if r["common_met"]]
        require(abs(len(met)/len(rows) - info["attainment"]) < 1e-10 and
                abs(sum(r["generated_tokens"] for r in met)/elapsed - info["goodput"]) < 1e-8 and
                abs(sum(r["generated_tokens"] for r in rows)/elapsed - info["throughput"]) < 1e-8,
                "AR raw summary mismatch")
    raw = {k: info.get(k) for k in ("vllm_version", "status", "elapsed_s", "n", "trace_sha256",
                                   "completed", "attainment", "throughput", "goodput", "max_submit_lag_ms")}
    return rows, raw


def summarize(rows, source_seconds):
    """Report both full-stream audit and raw-clock effects without hand-aligning any rows."""
    ok = [r for r in rows if r["error"] is None]
    start = min((r["submit_s"] for r in rows if r["submit_s"] is not None), default=0)
    duration = max((r["finish_s"] for r in ok), default=start) - start
    # A partial stream is not a valid shorter measurement interval.
    elapsed = duration if len(ok) == len(rows) and duration > 0 else None
    result = {"n": len(rows), "completed": len(ok), "failed": len(rows)-len(ok),
              "scheduled_last_s": rows[-1]["scheduled_ms"]/1000,
              "service_s": elapsed, "source_elapsed_s": source_seconds,
              "source_minus_service_s": source_seconds - elapsed if elapsed else None,
              "eos": sum(bool(r["eos"]) for r in ok),
              "length": stats([r["generated_tokens"] for r in ok]),
              "overrun_requests": sum(r["overrun_tokens"] > 0 for r in ok),
              "overrun_tokens": sum(r["overrun_tokens"] for r in ok),
              "common_tpot_ms": stats([r["common_tpot_ms"] for r in ok]),
              "interval_tpot_ms": stats([r["interval_tpot_ms"] for r in ok if r["generated_tokens"] > 1]),
              "first_to_last_enqueue_s": max((r["submit_s"] for r in ok), default=start)-start,
              "enqueue_drift_ms": stats([(r["submit_s"]-start)*1000 - r["scheduled_ms"] for r in ok]),
              "tokens": sum(r["generated_tokens"] for r in ok)}
    result["throughput"] = result["tokens"]/elapsed if elapsed else None
    result["mean_generated_tokens_per_step"] = (
        (result["tokens"]-len(ok))/sum(r["request_steps"] for r in ok)
        if sum(r["request_steps"] for r in ok) else None)
    for name in ("common", "interval"):
        hits = [r for r in ok if r[name + "_met"]]
        tokens = sum(r["generated_tokens"] for r in hits)
        result[name] = {"met": len(hits), "attainment_pct": pct(len(hits), len(rows)),
                        "tokens": tokens, "goodput": tokens/elapsed if elapsed else None}
    result["classes"] = {}
    for ratio, slo in SLOS.items():
        count = sum(r["slo_ratio"] == ratio for r in rows)
        members = [r for r in ok if r["slo_ratio"] == ratio]
        hits = [r for r in members if r["common_met"]]
        good_tokens = sum(r["generated_tokens"] for r in hits)
        result["classes"][f"{slo:g}"] = {
            "n": count, "completed": len(members), "met": len(hits),
            "attainment_pct": pct(len(hits), count), "tokens": good_tokens,
            "goodput": good_tokens/elapsed if elapsed else None,
            "mean_tpot_ms": stats([r["common_tpot_ms"] for r in members]).get("mean"),
        }
    return result


def table(path, records):
    if not records:
        return
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, list(dict.fromkeys(k for rec in records for k in rec)))
        writer.writeheader()
        writer.writerows(records)


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def pair(native, ar):
    a, x = native["summary"], ar["summary"]
    require(native["trace_sha256"] == ar["trace_sha256"] and a["n"] == x["n"], "different workloads")
    diffs = sum(i["prompt_tokens"] != j["prompt_tokens"] for i, j in zip(native["rows"], ar["rows"]))
    n0 = min(r["submit_s"] for r in native["rows"])
    a0 = min(r["submit_s"] for r in ar["rows"])
    result = {"rps": native["rps"], "repeat": native["repeat"], "n": a["n"],
              "prompt_length_mismatches": diffs,
              "max_abs_enqueue_difference_ms": max(abs((i["submit_s"]-n0) - (j["submit_s"]-a0)) * 1000
                  for i, j in zip(native["rows"], ar["rows"])),
              "native_overrun_tokens": a["overrun_tokens"]}
    if all(r.get("prompt_sha256") and r.get("output_sha256") for r in native["rows"] + ar["rows"]):
        for field in ("prompt", "output"):
            key = field + "_sha256"
            result[field + "_hash_mismatches"] = sum(
                i[key] != j[key] for i, j in zip(native["rows"], ar["rows"]))
    if diffs or result.get("prompt_hash_mismatches") or "prompt_hash_mismatches" not in result:
        result["status"] = "unmatched or unchecked prompt tokens"
        return result
    result["status"] = "audit only; clock and termination differences require review"
    result["generated_length_mismatches"] = sum(
        i["generated_tokens"] != j["generated_tokens"] for i, j in zip(native["rows"], ar["rows"]))
    for mode in ("common", "interval"):
        result[mode + "_attainment_delta_pp"] = a[mode]["attainment_pct"] - x[mode]["attainment_pct"]
        result[mode + "_goodput_delta"] = a[mode]["goodput"] - x[mode]["goodput"]
    for key, val in a["classes"].items():
        if val["n"]:
            result["class_" + key + "_delta_pp"] = val["attainment_pct"] - x["classes"][key]["attainment_pct"]
    return result


def charts(cases, directory, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.titlelocation": "left"})
    series = {"native": ("AdaServe TP4", "#216086", "o"), "ar": ("vLLM AR TP4", "#B7461F", "^")}
    ticks = sorted({c["rps"] for c in cases})
    for name, panels, ylabel in [
        ("attainment-rps", [None], "Requests meeting SLO (%)"),
        ("goodput-rps", [None], "SLO-qualified output (tokens/s)"),
        ("class-attainment-rps", ["33.6", "50", "150"], "Requests meeting SLO (%)"),
    ]:
        fig, axes = plt.subplots(1, len(panels), figsize=(10 if len(panels) > 1 else 6, 4.4),
                                 sharey=True, squeeze=False)
        legend = {}
        for idx, (key, ax) in enumerate(zip(panels, axes[0])):
            for method, (title, color, marker) in series.items():
                for rep in sorted({x["repeat"] for x in cases if x["method"] == method}):
                    cells = sorted([x for x in cases if x["method"] == method and x["repeat"] == rep],
                                   key=lambda x: x["rps"])
                    points = []
                    for x in cells:
                        info = x["summary"]
                        y = (info["classes"][key]["attainment_pct"] if key else
                             info["common"]["goodput" if name == "goodput-rps" else "attainment_pct"])
                        if y is not None:
                            points.append((x["rps"], y))
                    if not points:
                        continue
                    line, = ax.plot(*zip(*points), ls=("-" if method == "native" else (0,(4,3))) if rep==1 else ":",
                                    marker=marker, color=color, lw=1.9 if method=="native" else 1.6,
                                    ms=10 if method=="native" else 5.6, markeredgewidth=1.5, clip_on=False,
                                    markerfacecolor="white" if method=="native" else color)
                    if key is None and rep==1 and len(points)>1:
                        for label, y in points:
                            high = (name=="attainment-rps" and y>65) or (name=="goodput-rps" and method=="ar")
                            ax.annotate(f"{y:.2f}" if name=="attainment-rps" else f"{y:,.1f}",
                                        (label,y), xytext=(0,-16 if high else 10),
                                        textcoords="offset points", ha="center", fontsize=9, color=color)
                    legend[title + (f" #{rep}" if rep > 1 else "")] = line
            if key:
                ax.set_title(f"{key} ms per token")
            ax.set_xticks(ticks, [f"{x:.1f}" for x in ticks])
            ax.set_xlabel("Trace RPS label")
            ax.grid(axis="y", alpha=.22)
            ax.margins(x=.115)
            ax.set_axisbelow(True)
            if "attainment" in name:
                ax.set_ylim(-4,104)
                ax.set_yticks([0,20,40,60,80,100])
            else:
                ax.set_ylim(bottom=0)
            if key=="150" and len(legend)==2 and len(cases)==2*len(ticks) and all(
                    x["summary"]["classes"][key]["attainment_pct"]==100 for x in cases):
                ax.text(.5,.85,"Both methods at 100%",transform=ax.transAxes,ha="center",fontsize=9)
            if idx == 0:
                ax.set_ylabel(ylabel)
        fig.subplots_adjust(left=.08 if len(panels)>1 else .15, right=.965,
                            bottom=.25, top=.78 if len(panels)>1 else .86)
        fig.legend(legend.values(), legend.keys(), loc="upper center", ncol=3, frameon=False)
        caption = f"Exploratory prefix (n={prefix})" if prefix else "Full traces, one replay per point"
        fig.text(.5, .04, f"{caption}  ·  Offline audit, first to last token divided by n\n"
                 "Original RPS labels. Native in-process clock and adapted vLLM streaming client.",
                 ha="center", fontsize=8, color="#485569")
        fig.savefig(directory / (name + ".pdf"), metadata={"CreationDate": None})
        plt.close(fig)


def native_files(directory, label, trace):
    names = ["native.txt", f"results/fig8,9/qwen/adaserve/rps{label}_ol256.txt"]
    logs = [p for p in names if (directory / p).is_file()]
    require(len(logs) == 1, "expected exactly one native log")
    copy = f"exps/fig8,9/emission_rps{label}_ol256.json"
    if (directory / copy).is_file():
        require(json.loads((directory / copy).read_bytes()) == trace, "deployed trace differs")
        logs.append(copy)
    if (directory / "command").is_file():
        logs.append("command")
    return logs


def failure_evidence(directory, label, expected):
    """Counts are log markers only. Missing lines do not establish request failures."""
    info = {"expected": expected, "raw_sha256": {}}
    for name in ("native.txt", f"results/fig8,9/qwen/adaserve/rps{label}_ol256.txt",
                 "run.jsonl", "run.json", "requests.jsonl", "emissions.jsonl", "console.log"):
        path = directory / name
        if not path.is_file():
            continue
        info["raw_sha256"][name] = sha(path)
        if name.endswith(".txt"):
            text = path.read_text(errors="replace")
            ids = set(re.findall(r"^Registered as request\[(\d+)\] with slo ", text, re.MULTILINE))
            done = set(re.findall(r"^Request (\d+) completed:", text, re.MULTILINE))
            info.update(registered_markers=len(ids), completion_markers=len(ids & done))
        elif name == "requests.jsonl":
            records = {}
            for line in path.read_text(errors="replace").splitlines():
                try:
                    row = json.loads(line)
                    records[row["index"]] = row["error"]
                except (ValueError, TypeError, KeyError):
                    continue
            info.update(written_request_records=len(records),
                        recorded_errors=sum(v is not None for v in records.values()))
    return info


def run(args):
    cases, failures, counters = [], [], Counter()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    for method, entries in (("native", args.native), ("ar", args.ar)):
        for label, raw in entries:
            directory = Path(raw)
            counters[method, label] += 1
            rep = counters[method, label]
            slug = f"{method}-rps{label}-{rep}"
            try:
                trace, digest = read_trace(args.trace_root, label, args.prefix)
                if method == "native":
                    files = native_files(directory, label, trace)
                    rows, source, steps = parse_native(directory / files[0], trace)
                    table(output / (slug + "-steps.csv"), steps)
                    seconds = source["observed_elapsed_s"]
                else:
                    files = ["run.json", "requests.jsonl", "emissions.jsonl"]
                    rows, source = parse_ar(directory, trace, digest, label)
                    seconds = source["elapsed_s"]
                result_path = directory / "run.jsonl"
                rc = None
                if result_path.is_file():
                    files.append("run.jsonl")
                    log = [json.loads(row) for row in result_path.read_bytes().splitlines() if row]
                    rc = log[-1].get("rc") if log else None
                    require(rc == 0, f"nonzero or missing launcher exit: {rc}")
                table(output / (slug + "-requests.csv"), rows)
                summary = summarize(rows, seconds)
                case = {"run": directory.name, "method": method, "rps": float(label), "repeat": rep,
                        "trace_sha256": digest, "prefix": args.prefix, "exit_code": rc,
                        "raw_sha256": {k: sha(directory / k) for k in files},
                        "source": source, "summary": summary}
                write_json(output / (slug + ".json"), case)
                require(not summary["failed"] and summary["service_s"] and source.get("status", "ok") == "ok",
                        f"incomplete: {summary['completed']} of {len(trace)}")
                cases.append({**case, "rows": rows})
            except (ValueError, OSError, KeyError, IndexError, TypeError, ArithmeticError, struct.error) as err:
                expected = args.prefix or TRACES.get(label, (None,))[0]
                failures.append({"case": slug, "run": directory.name, "problem": str(err),
                                 **failure_evidence(directory, label, expected)})
    write_json(output / "unscored.json", failures)
    flat = []
    for c in cases:
        row = {k: c[k] for k in ("run", "method", "rps", "repeat", "prefix")}
        s = c["summary"]
        row.update({k: v for k, v in s.items() if not isinstance(v, dict)})
        row.update({k: c["source"].get(k) for k in ("slo_attainment", "goodput", "throughput_tokens_per_sec")})
        for mode in ("common", "interval"):
            row.update({f"{mode}_{k}": v for k, v in s[mode].items()})
        row.update({f"class_{k}_pct": v["attainment_pct"] for k, v in s["classes"].items()})
        flat.append(row)
    table(output / "summary.csv", flat)
    pairs = [pair(n, v) for n in cases for v in cases if n["method"] == "native" and v["method"] == "ar"
             and (n["rps"], n["repeat"]) == (v["rps"], v["repeat"])]
    table(output / "pairs.csv", pairs)
    if cases and not args.no_plots:
        charts(cases, output, args.prefix)
    print(f"{len(cases)} audited, {len(pairs)} candidate pairs, {len(failures)} unscored")
    for err in failures:
        print(err, file=sys.stderr)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", required=True, type=Path, help="artifact exps/fig8,9 directory")
    parser.add_argument("--output", required=True, type=Path, help="new directory, never overwrites")
    parser.add_argument("--prefix", type=int, help="strict prefix length for smoke only")
    for method in ("native", "ar"):
        parser.add_argument("--" + method, nargs=2, action="append", metavar=("RPS", "DIR"), default=[])
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if not args.native and not args.ar:
        parser.error("at least one raw unit required")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
