#!/usr/bin/env python3
"""Independent checks for the final AR stream protocol, native counters and fixed-clock sensitivities."""
import argparse
import json
import re
import struct
import sys
from collections import Counter
from pathlib import Path

import audit
from audit import digest, pct, require, stats


def lines(path):
    return [json.loads(v) for v in path.read_bytes().splitlines() if v]


def indexed(path, size):
    records = lines(path)
    values = {r["index"]: r for r in records}
    require(len(values) == len(records) and set(values) == set(range(size)), f"incomplete {path.name}")
    return values


def ar_case(path, trace, checksum, label, full):
    meta = json.loads((path / "run.json").read_bytes())
    require(meta["status"] == "ok" and meta["full"] == full and meta["n"] == meta["completed"] == len(trace)
            and meta["trace_sha256"] == checksum and float(meta["rps"]) == float(label),
            "AR status, trace, RPS or completion mismatch")
    records = indexed(path / "requests.jsonl", len(trace))
    events = indexed(path / "emissions.jsonl", len(trace))
    rows = []
    for i, src in enumerate(trace):
        q, ev = records[i], events[i]
        require(q["error"] is None and all(q[k] == src[k] for k in
                ("emission_time_ms", "slo_ratio", "input_length", "output_length")), f"AR input #{i}")
        n, times, counts = q["generated_tokens"], ev["emission_s"], ev["new_tokens"]
        require(len(times) == len(counts) and sum(counts) == n and min(counts) > 0 and times == sorted(times)
                and times[0] == q["first_s"] and times[-1] == q["finish_s"]
                and q["first_packet_tokens"] == counts[0] and q["max_packet_tokens"] == max(counts),
                f"bad AR packet count or timestamp #{i}")
        require(0 <= q["emission_time_ms"]/1000 <= q["dispatch_s"] <= q["submit_s"] <= times[0]
                <= times[-1] <= q["stream_end_s"], f"bad AR event order #{i}")
        cap = min(256, 2048 - q["prompt_tokens"])
        require(1 <= n <= cap and q["cap"] == cap and ((q["eos"] and q["finish_reason"] == "stop")
                or (q["finish_reason"] == "length" and n == cap)), f"AR stop #{i}")
        row = audit.common_row(i, src, q["prompt_tokens"], n, q["submit_s"], times[0], times[-1], q["eos"], n-1)
        require(row["common_met"] == q["attained"] and abs(row["common_tpot_ms"] - q["tpot_ms"]) <= 1e-8,
                f"AR decision #{i}")
        row.update({k: q[k] for k in ("dispatch_s", "stream_end_s", "finish_reason", "prompt_sha256",
                                       "output_sha256", "first_packet_tokens", "max_packet_tokens")})
        require(all(re.fullmatch("[a-f0-9]{64}", row[k]) for k in ("prompt_sha256", "output_sha256")),
                f"bad digest #{i}")
        row.update(packet_count=len(times), capped_sha256=q["output_sha256"])
        rows.append(row)
    elapsed = max(r["stream_end_s"] for r in rows)
    hits = [r for r in rows if r["common_met"]]
    checks = dict(elapsed_s=elapsed, submit_start_s=min(r["submit_s"] for r in rows),
                  attainment=len(hits)/len(rows), goodput=sum(r["generated_tokens"] for r in hits)/elapsed,
                  throughput=sum(r["generated_tokens"] for r in rows)/elapsed,
                  multi_token_first_packets=sum(r["first_packet_tokens"] > 1 for r in rows),
                  max_packet_tokens=max(r["max_packet_tokens"] for r in rows))
    for key, value in checks.items():
        require(abs(meta[key] - value) < 1e-8, f"AR {key} mismatch")
    raw = {k: meta[k] for k in (*checks, "vllm_version", "status", "full", "n", "completed")}
    raw["first_dispatch_s"] = rows[0]["dispatch_s"]
    raw["first_enqueue_s"] = rows[0]["submit_s"]
    return rows, raw, elapsed


def native_case(path, trace):
    rows, raw, steps = audit.parse_native(path, trace)
    text = path.read_text(errors="replace").split("[Profiling Statistics]")[-1]
    by_guid = {int(key): list(map(int, ids.split()))
               for key, ids in re.findall(r"^ADA_IDS (\d+) (.*)$", text, re.MULTILINE)}
    require(len(by_guid) == len(rows), "missing native ID records")
    # Compare the printed tpot_per_request_ms array in its own iteration order, not GUID or arrival order.
    order = [int(s) for s in re.findall(r"^ADA_REQ (\d+) ", text, re.MULTILINE)]
    reported = list(map(float, audit.extract(text, "tpot_per_request_ms").split()))
    require(len(order) == len(reported) == len(rows), "bad native printed TPOT count")
    per_id = dict(zip(order, reported))
    for r in rows:
        ids, p = by_guid[r["guid"]], r["prompt_tokens"]
        cap = min(256, 2048 - p)
        r["capped_sha256"] = digest(ids[p:p+cap])
        require(len(ids)-p == r["generated_tokens"] and abs(per_id[r["guid"]] - r["printed_tpot_ms"]) <= .000501,
                f"native output length or printed TPOT #{r['index']}")
        require(r["request_steps"] <= r["generated_tokens"]-1 <= r["request_steps"]*6
                and r["overrun_tokens"] <= 5, f"outside depth-five commit bound #{r['index']}")
    counts = [int(s["Dec.Req"] or 0) for s in steps]
    generated = [int(s["Gen.Tok"] or 0) for s in steps]
    require(sum(generated) == sum(len(by_guid[r["guid"]])-r["prompt_tokens"]-1 for r in rows)
            and sum(counts) == sum(r["request_steps"] for r in rows), "step totals disagree")
    raw["commits_per_request_step"] = sum(generated)/sum(counts)
    raw["commit_steps"] = len(generated)
    raw["first_enqueue_to_native_start_us"] = raw["clock_start_us"] - raw["first_enqueue_us"]
    raw["last_finish_to_native_end_s"] = (raw["clock_end_us"]-raw["first_enqueue_us"])/1e6 - max(
        r["finish_s"] for r in rows)
    return rows, raw, raw["observed_elapsed_s"], steps


def tally(rows, token_key, met_key, elapsed):
    valid = [r for r in rows if r[met_key]]
    tokens = sum(r[token_key] for r in valid)
    return dict(met=len(valid), attainment_pct=pct(len(valid), len(rows)), tokens=tokens, goodput=tokens/elapsed)


def outstanding(rows, key):
    # Jobs in the half-open [submit, last token) window, including internal queues.
    active = peak = 0
    over = 0.0
    last = 0
    for t, increment in sorted((t, sign) for r in rows for t,sign in ((r[key],1),(r["finish_s"],-1))):
        if active > 80:
            over += t - last
        active += increment
        peak = max(peak,active)
        last = t
    return {"peak": peak, "above_80_s": over}


def sensitivity(rows, raw, duration, native):
    # Do not alter the original pass flags, token counts, event times or run duration.
    starts = [r["submit_s"] for r in rows]
    require(starts == sorted(starts), "enqueue order changed")
    for r in rows:
        n = r["generated_tokens"]
        r["cap"] = min(256, 2048-r["prompt_tokens"])
        capped = r["capped_n"] = min(n, r["cap"])
        r["capped_met"] = n == 1 or (r["finish_s"]-r["first_s"])*1000 <= capped*r["slo_ms"]+1e-8
        if native:
            r["printed_met"] = r["printed_tpot_ms"] <= r["slo_ms"]+1e-8
            r["official_capped_met"] = r["official_decode_ms"] <= capped*r["slo_ms"]+1e-8
            if n > 1:
                r["first_to_decode_start_ms"] = 1000*(r["start_decode_s"]-r["first_s"])
                r["decision_to_cleanup_ms"] = r["printed_tpot_ms"]*n-r["official_decode_ms"]
    result = dict(capped=tally(rows, "capped_n", "capped_met", duration),
                  shorter_context_caps=sum(r["cap"]<256 for r in rows),
                  overrun_out_256=sum(r["generated_tokens"]>256 for r in rows),
                  overrun_total_2048=sum(r["generated_tokens"]+r["prompt_tokens"]>2048 for r in rows),
                  cap_flips=sum(r["common_met"] != r["capped_met"] for r in rows),
                  interval_flips=sum(r["common_met"] != r["interval_met"] for r in rows),
                  duplicate_prompt_occurrences=len(rows)-len({r["prompt_sha256"] for r in rows}),
                  first_enqueue_origin_s=starts[0],
                  enqueue_gap_error_ms=stats([(b["submit_s"]-a["submit_s"])*1000 -
                                             (b["scheduled_ms"]-a["scheduled_ms"]) for a,b in zip(rows,rows[1:])]))
    result["outstanding"] = outstanding(rows,"submit_s")
    if native:
        result["admitted"] = outstanding(rows,"admit_s")
        result.update(
            printed=tally(rows, "generated_tokens", "printed_met", duration),
            official_clock_capped=tally(rows, "capped_n", "official_capped_met", raw["observed_elapsed_s"]),
            official_decision_common_window=tally(rows, "generated_tokens", "official_met", duration),
            decision_to_cleanup_flips=sum(r["official_met"] != r["printed_met"] for r in rows),
            earlier_first_token_flips=sum(r["printed_met"] != r["common_met"] for r in rows),
            first_to_decode_start_ms=stats([r["first_to_decode_start_ms"] for r in rows if r["generated_tokens"]>1]),
            decision_to_cleanup_ms=stats([r["decision_to_cleanup_ms"] for r in rows if r["generated_tokens"]>1]))
    return result


def matched_sensitivity(a, b):
    report = audit.pair(a,b)
    if "common_attainment_delta_pp" not in report:
        return report, []
    x, y = a["rows"], b["rows"]
    matched = []
    for left, right in zip(x,y):
        require(left["index"] == right["index"] and left["slo_ms"] == right["slo_ms"]
                and left["scheduled_ms"] == right["scheduled_ms"], "pair order mismatch")
        kind = ("identical" if left["output_sha256"] == right["output_sha256"]
                else "suffix_beyond_cap" if left["capped_sha256"] == right["capped_sha256"]
                else "different_same_length" if left["capped_n"] == right["capped_n"]
                else "different_length")
        matched.append(dict(index=left["index"], slo_ms=left["slo_ms"], group=kind,
                            native_n=left["generated_tokens"], ar_n=right["generated_tokens"],
                            native_cap_n=left["capped_n"], native_met=left["common_met"],
                            ar_met=right["common_met"], native_cap_met=left["capped_met"]))
    totals = Counter(m["group"] for m in matched)
    for key in ("identical", "suffix_beyond_cap", "different_same_length", "different_length"):
        report[key] = totals[key]
    for key, suffix in (("attainment_pct","attainment_delta_pp"), ("goodput","goodput_delta")):
        report["capped_"+suffix] = a["sensitivity"]["capped"][key] - b["sensitivity"]["capped"][key]
    report["native_raw_clock_goodput_minus_ar_client"] = a["source"]["unrounded_checks"]["goodput"]-b["source"]["goodput"]
    report["native_raw_attainment_minus_ar_client_pp"] = (a["source"]["unrounded_checks"]["slo_attainment"]-
                                                          b["source"]["attainment"]*100)
    # The equal-output subset is descriptive. Hold full durations fixed and let
    # mismatches range from zero to the request cap, independently on each side.
    same = [i for i,m in enumerate(matched) if m["group"] in ("identical","suffix_beyond_cap")]
    unknown = len(x)-len(same)
    max_tokens = sum(m["cap"] for m in x)-sum(x[i]["cap"] for i in same)
    ta, tb = a["summary"]["service_s"], b["summary"]["service_s"]
    matched_net = sum(int(x[i]["capped_met"])-int(y[i]["capped_met"]) for i in same)
    matched_goodput = (sum(x[i]["capped_n"] for i in same if x[i]["capped_met"])/ta -
                       sum(y[i]["capped_n"] for i in same if y[i]["capped_met"])/tb)
    report.update(capped_mismatch_n=unknown, matched_net_met=matched_net,
                  matched_goodput_contribution=matched_goodput,
                  fixed_time_lo_pp=pct(matched_net-unknown,len(x)),
                  fixed_time_hi_pp=pct(matched_net+unknown,len(x)),
                  fixed_time_lo_goodput=matched_goodput-max_tokens/tb,
                  fixed_time_hi_goodput=matched_goodput+max_tokens/ta)
    for threshold in audit.SLOS.values():
        members = [m for m in matched if m["slo_ms"] == threshold]
        report[f"capped_mismatch_{threshold:g}ms"] = sum(m["group"].startswith("different") for m in members)
    return report, matched


def check_launch(folder):
    runner = folder.parent / "run.jsonl" if folder.name == "cell" else folder / "run.jsonl"
    if not runner.exists():
        return {}
    log = lines(runner)
    require(log and log[-1].get("rc") == 0 and not any(x.get("stop_requested") for x in log),
            "launcher failed / interrupted / unfinished")
    return {str(runner.relative_to(folder.parent if folder.name == "cell" else folder)): audit.sha(runner)}


def process(args):
    output = args.output
    output.mkdir(parents=True,exist_ok=False)
    cases, flat, pairs, rejected = [], [], [], []
    runs = Counter()
    for method, entries in (("native", args.native), ("ar", args.ar)):
        for label, source in entries:
            folder = Path(source)
            if (folder/"cell").is_dir():
                folder = folder/"cell"
            runs[method, label] += 1
            rep = runs[method, label]
            key = f"{method}-rps{label}-{rep}"
            name = folder.parent.name if folder.name == "cell" else folder.name
            try:
                trace, checksum = audit.read_trace(args.trace_root,label,args.prefix)
                launcher = check_launch(folder)
                if method == "native":
                    files = audit.native_files(folder, label, trace)
                    rows, raw, elapsed, steps = native_case(folder/files[0], trace)
                    audit.table(output/(key+"-steps.csv"), steps)
                else:
                    files = ["requests.jsonl", "emissions.jsonl", "run.json"]
                    rows, raw, elapsed = ar_case(folder, trace, checksum, label, args.prefix is None)
                summary = audit.summarize(rows, elapsed)
                sens = sensitivity(rows, raw, summary["service_s"], method == "native")
                identity = dict(method=method, run=name, rps=float(label), repeat=rep, prefix=args.prefix)
                detail = dict(**identity, trace_sha256=checksum, source=raw, summary=summary,
                              sensitivity=sens, launcher_sha256=launcher,
                              raw_sha256={f:audit.sha(folder/f) for f in files})
                audit.write_json(output/(key+".json"), detail)
                audit.table(output/(key+"-requests.csv"), rows)
                cases.append(dict(**detail, rows=rows))
                fields = {k:v for k,v in summary.items() if not isinstance(v,dict)}
                fields.update(raw_attainment_pct=(raw["slo_attainment"] if method=="native" else raw["attainment"]*100),
                              raw_goodput=raw["goodput"],
                              raw_throughput=(raw["throughput_tokens_per_sec"] if method=="native" else raw["throughput"]),
                              clip_flips=sens["cap_flips"], mean_length=summary["length"]["mean"],
                              mean_common_tpot_ms=summary["common_tpot_ms"]["mean"],
                              enqueue_drift_p95_ms=summary["enqueue_drift_ms"]["p95"])
                for mode, values in (("common",summary["common"]), ("interval",summary["interval"]),
                                     ("capped",sens["capped"])):
                    fields.update({f"{mode}_{k}":v for k,v in values.items()})
                fields.update({f"class_{k}_pct":v["attainment_pct"] for k,v in summary["classes"].items()})
                flat.append(dict(**identity,**fields))
            except (ValueError,OSError,KeyError,IndexError,ArithmeticError,TypeError,struct.error) as error:
                problem = dict(case=key,run=name,problem=str(error),
                               **audit.failure_evidence(folder,label,args.prefix or audit.TRACES.get(label,(None,))[0]))
                rejected.append(problem)
                print(problem, file=sys.stderr)
    for a in cases:
        for b in cases:
            if a["method"]!="native" or b["method"]!="ar" or (a["rps"],a["repeat"])!=(b["rps"],b["repeat"]):
                continue
            report, matched = matched_sensitivity(a,b)
            audit.table(output/f"pair-rps{a['rps']}-{a['repeat']}.csv",matched)
            pairs.append(report)
    audit.table(output/"summary.csv",flat)
    audit.table(output/"pairs.csv",pairs)
    audit.write_json(output/"unscored.json",rejected)
    if cases and not args.no_plots:
        audit.charts(cases,output,args.prefix)
    print(f"{len(cases)} audited, {len(pairs)} candidate pairs, {len(rejected)} unscored")
    return int(bool(rejected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prefix",type=int)
    parser.add_argument("--no-plots",action="store_true")
    for mode in ("native","ar"):
        parser.add_argument("--"+mode, nargs=2, action="append", default=[], metavar=("RPS","DIR"))
    conf = parser.parse_args()
    if not conf.native and not conf.ar:
        parser.error("no units supplied")
    sys.exit(process(conf))
