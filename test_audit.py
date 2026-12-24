"""Fictional edge cases for the parser only. No benchmark observations are generated."""
import json
import contextlib
import io
from types import SimpleNamespace
import os
import tempfile
import unittest
from pathlib import Path

import audit


TRACE = [dict(input_length=1, output_length=256, slo_ratio=ratio, emission_time_ms=i*1000.0)
         for i, ratio in enumerate((1.2, -150., -50.))]

# Deliberately unsorted GUIDs. First request exactly meets 33.6 at the native
# decision point but misses it when using post-cleanup TPOT. Third is EOS-only.
PROFILE = """[Profiling Statistics]
total_time_ms(3000.00)
total_requests(3/3)
total_tokens(3)
throughput_requests_per_sec(1.00)
throughput_tokens_per_sec(1.00)
| Step | Tot.Pre | Pre.Req | Dec.Req | Tot.Req | SSM.Stp | SSM.Lat | LLM.Lat | Spc.Tok | Gen.Tok | Ver.Tok |
+-----+
| 0 | 0 | 0 | 2 | 2 | 3 | 10 | 20 | 8 | 3 | 8 |
+-----+
slo_attainment(66.67%)
slo_attainment_by_scale(-150.00 : 0.00% (0/1) 1.20 : 100.00% (1/1) -50.00 : 100.00% (1/1) )
goodput(1.00)
mean_generated_tokens_per_step(1.50)
ADA_CLOCK 1000000 4000000
ADA_REQ 1000001 -150 1 2000000 2000002 2010000 2010010 2490020 480 2 3 1 0 1
ADA_IDS 1000001 151643 123 80 81 151643
ADA_REQ 1000000 1.2 1 1000000 1000002 1010000 1010010 1077220 67.2 2 2 1 1 1
ADA_IDS 1000000 151643 123 80 151643
ADA_REQ 1000002 -50 1 3000000 3000002 3010000 0 3010010 0 2 1 0 1 1
ADA_IDS 1000002 151643 123 151643
----------inference finished--------------
"""


class Tests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name)

    def parse(self, profile=PROFILE):
        p = self.path / "native.txt"
        p.write_text(profile)
        return audit.parse_native(p, TRACE)

    def prepare_ar(self):
        info = dict(status="ok", n=3, trace_sha256="test", rps=4.2, elapsed_s=2.25,
                    completed=3, throughput=6/2.25, attainment=1., goodput=6/2.25)
        (self.path / "run.json").write_text(json.dumps(info))
        records, packets = [], []
        for i, source in enumerate(TRACE):
            tokens = [[80, 151643], [80, 81, 151643], [151643]][i]
            n = len(tokens)
            times = [10.01+i+j*.05 for j in range(n)]
            packets.append(dict(index=i, emission_s=times, new_tokens=[1]*n))
            records.append(dict(**source, index=i, submit_s=10+i, engine_submit_s=10+i+.001,
                                first_s=times[0], finish_s=times[-1], stream_end_s=10+i+.25,
                                prompt_tokens=2, generated_tokens=n, error=None, eos=True, attained=True,
                                tpot_ms=(n-1)*50/n, prompt_sha256=audit.digest([151643, 123]),
                                output_sha256=audit.digest(tokens)))
        for name, rows in (("requests", records), ("emissions", packets)):
            (self.path / f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in reversed(rows)))

    def test_native(self):
        rows, source, steps = self.parse()
        self.assertEqual(source["slo_flips_on_common_clock"], 1)
        self.assertEqual([r["index"] for r in rows], [0, 1, 2])
        self.assertEqual(source["total_tokens"], 3)
        self.assertEqual(steps[0]["SSM.Stp"], 3)
        self.assertGreater(rows[0]["printed_tpot_ms"], rows[0]["official_tpot_ms"])
        s = audit.summarize(rows, 3)
        self.assertEqual((s["tokens"], s["common"]["tokens"]), (6, 1))
        self.assertAlmostEqual(s["common"]["goodput"], 1/2.01001)
        self.assertTrue(rows[2]["interval_met"])
        self.assertIsNone(rows[2]["interval_tpot_ms"])

    def test_short_overshoot_or_illegal(self):
        r = audit.common_row(0, TRACE[0], 22, 258, 0, 1, 2, False, 100)
        self.assertEqual(r["overrun_tokens"], 2)
        with self.assertRaises(ValueError):
            audit.common_row(0, TRACE[0], 22, 254, 0, 1, 2, False, 100)

    def test_invalid_native(self):
        for profile in (PROFILE.replace("inference finished", "incomplete"),
                        PROFILE.replace("1.2 1 1000", "-50 1 1000"),
                        PROFILE.replace("1000000 1.2", "1000001 1.2"),
                        PROFILE.replace("goodput(1.00)", "goodput(2.00)"),
                        PROFILE.replace("67.2 2", "68.0 2"),
                        PROFILE.replace("ADA_IDS 1000001", "missing"),
                        PROFILE.replace("123 80 81", "123 151643 81")):
            with self.assertRaises(ValueError):
                self.parse(profile)

    def test_ar_and_pair(self):
        self.prepare_ar()
        rows, _ = audit.parse_ar(self.path, TRACE, "test", "4.2")
        s = audit.summarize(rows, 2.25)
        self.assertEqual(s["common"]["met"], 3)
        self.assertEqual(s["interval"]["met"], 2)
        native, _, _ = self.parse()
        def case(method, records):
            return dict(method=method, rps=4.2, repeat=1, trace_sha256="test", rows=records,
                        summary=audit.summarize(records, 2.25))
        a, b = case("native", native), case("ar", rows)
        paired = audit.pair(a, b)
        self.assertAlmostEqual(paired["common_attainment_delta_pp"], -200/3)
        self.assertEqual(paired["prompt_hash_mismatches"], 0)
        rows[1]["prompt_sha256"] = "incorrect"
        self.assertNotIn("common_goodput_delta", audit.pair(a, b))
        if os.getenv("CHECK_PLOTS"):
            audit.charts([a, b], self.path, 3)
            self.assertEqual(len(list(self.path.glob("*.pdf"))), 3)

    def test_native_paths_and_hash(self):
        name = "exps/fig8,9/emission_rps4.2_ol256.json"
        path = self.path / name
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(TRACE))
        log = self.path / "results/fig8,9/qwen/adaserve/rps4.2_ol256.txt"
        log.parent.mkdir(parents=True)
        log.write_text(PROFILE)
        self.assertIn(name, audit.native_files(self.path, "4.2", TRACE))
        with self.assertRaises(ValueError):
            audit.native_files(self.path, "4.2", TRACE[:-1])

    @unittest.skipUnless(os.getenv("TRACE_ROOT"), "optional CLI check with pinned input metadata")
    def test_cli_preserves_nonzero_exit(self):
        path = self.path / "native.txt"
        path.write_text(PROFILE)
        runner = self.path / "run.jsonl"
        runner.write_text('{"rc": 1}')
        args = SimpleNamespace(trace_root=Path(os.environ["TRACE_ROOT"]), output=self.path / "rejected",
                               prefix=3, native=[("4.2", self.path)], ar=[], no_plots=True)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(audit.run(args), 1)
            self.assertFalse((args.output / "summary.csv").exists())
            self.assertTrue(json.loads((args.output / "unscored.json").read_text()))
            runner.write_text('{"rc": 0}')
            args.output = self.path / "accepted"
            self.assertEqual(audit.run(args), 0)
            self.assertTrue((args.output / "summary.csv").exists())
            with self.assertRaises(FileExistsError):
                audit.run(args)

    def test_failure_visibility(self):
        self.prepare_ar()
        path = self.path / "requests.jsonl"
        path.write_text("\n".join(path.read_text().splitlines()[1:]))
        with self.assertRaises(ValueError):
            audit.parse_ar(self.path, TRACE, "test", "4.2")
        path = self.path / "run.json"
        path.write_text(path.read_text().replace('"ok"', '"failed"'))
        records, _ = audit.parse_ar(self.path, TRACE, "test", "4.2")
        s = audit.summarize(records, None)
        self.assertEqual(s["failed"], 1)
        self.assertIsNone(s["common"]["goodput"])

    @unittest.skipUnless(os.getenv("TRACE_ROOT"), "optional artifact hash check")
    def test_frozen_traces(self):
        for label in audit.TRACES:
            rows, digest = audit.read_trace(Path(os.environ["TRACE_ROOT"]), label, None)
            self.assertEqual((len(rows), digest), audit.TRACES[label])
            self.assertTrue(all(a["emission_time_ms"] <= b["emission_time_ms"]
                                for a, b in zip(rows, rows[1:])))


if __name__ == "__main__":
    unittest.main()
