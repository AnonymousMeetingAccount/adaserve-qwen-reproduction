"""Local regression tests. Fabricated timings exist only in temporary test directories."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import audit
import reconcile as rec
import test_audit as fixed


class Check(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.nat, self.ar = self.root / "native/cell", self.root / "ar/cell"
        for path in (self.nat, self.ar):
            path.mkdir(parents=True)
            (path.parent / "run.jsonl").write_text('{"rc":0}')
        profile = fixed.PROFILE.replace("ADA_CLOCK ", " tpot_per_request_ms(160.003 33.605 0.000)\nADA_CLOCK ")
        (self.nat / "native.txt").write_text(profile)
        self.trace = fixed.TRACE
        self.make_ar("test")

    def make_ar(self,checksum):
        packets, requests = [], []
        for i, src in enumerate(self.trace):
            t = src["emission_time_ms"]/1000
            ids = [[80,151643],[80,81,151643],[151643]][i]
            n = len(ids)
            times = [t+.2+.05*j for j in range(n)]
            packets.append(dict(index=i, emission_s=times, new_tokens=[1]*n))
            requests.append(dict(**src,index=i, dispatch_s=t+.05, submit_s=t+.1, prompt_tokens=2,
                                 first_s=times[0], finish_s=times[-1], stream_end_s=t+.4, generated_tokens=n,
                                 prompt_sha256=audit.digest([151643,123]),output_sha256=audit.digest(ids),
                                 error=None, first_packet_tokens=1, max_packet_tokens=1,
                                 eos=True, cap=256, finish_reason="stop", attained=True,tpot_ms=(n-1)*50/n))
        for name,records in (("emissions",packets),("requests",requests)):
            (self.ar / (name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in reversed(records)))
        elapsed = requests[-1]["stream_end_s"]
        meta = dict(status="ok", vllm_version="test", full=False, completed=3, n=3, trace_sha256=checksum,
                    elapsed_s=elapsed, attainment=1, goodput=6/elapsed, throughput=6/elapsed, rps=4.2,
                    multi_token_first_packets=0, max_packet_tokens=1, submit_start_s=.1)
        (self.ar / "run.json").write_text(json.dumps(meta))

    def test_reconcile_native_clock(self):
        rows, source, elapsed, steps = rec.native_case(self.nat/"native.txt", self.trace)
        sens = rec.sensitivity(rows, source, elapsed, True)
        self.assertEqual(source["commits_per_request_step"], 1.5)
        self.assertEqual(sens["decision_to_cleanup_flips"], 1)
        self.assertAlmostEqual(sens["first_to_decode_start_ms"]["max"], .01)

    def test_ar_dispatch_clock(self):
        rows, source, elapsed = rec.ar_case(self.ar, self.trace, "test", "4.2", False)
        self.assertAlmostEqual(elapsed, 2.4)
        self.assertAlmostEqual(audit.summarize(rows, elapsed)["service_s"], 2.1)
        self.assertAlmostEqual(source["first_dispatch_s"], .05)
        self.assertAlmostEqual(source["first_enqueue_s"], .1)

    def test_overshoot(self):
        row = audit.common_row(0, self.trace[0], 20, 259, 0, .2, .2+8.65, False, 75)
        row.update(prompt_sha256="x")
        sens = rec.sensitivity([row], {}, 8.85, False)
        self.assertTrue(row["common_met"])
        self.assertEqual(sens["cap_flips"],1)
        self.assertEqual(sens["capped"]["tokens"],0)
        self.assertEqual(row["generated_tokens"],259)

    def test_uncertainty(self):
        cases = []
        for native, subset in ((True,rec.native_case(self.nat/"native.txt", self.trace)[:3]),
                               (False,rec.ar_case(self.ar,self.trace,"test","4.2",False))):
            rows, raw, elapsed = subset
            summary = audit.summarize(rows,elapsed)
            sensitivity = rec.sensitivity(rows,raw,summary["service_s"],native)
            cases.append(dict(rows=rows,source=raw,summary=summary,sensitivity=sensitivity,
                              rps=4.2,repeat=1,trace_sha256="test"))
        a, b = cases
        paired,_ = rec.matched_sensitivity(a,b)
        self.assertEqual(paired["identical"],3)
        self.assertAlmostEqual(paired["fixed_time_lo_goodput"],paired["capped_goodput_delta"])
        a["rows"][0]["output_sha256"] = "changed"
        paired,_ = rec.matched_sensitivity(a,b)
        self.assertEqual(paired["suffix_beyond_cap"],1)
        a["rows"][0]["capped_sha256"] = "changed"
        paired,_ = rec.matched_sensitivity(a,b)
        self.assertEqual(paired["capped_mismatch_n"],1)
        self.assertLess(paired["fixed_time_lo_goodput"],paired["capped_goodput_delta"])
        self.assertGreater(paired["fixed_time_hi_goodput"],paired["capped_goodput_delta"])
        a["rows"][0]["prompt_sha256"] = "changed"
        paired,_ = rec.matched_sensitivity(a,b)
        self.assertNotIn("common_goodput_delta",paired)

    def test_interrupted(self):
        (self.ar.parent/"run.jsonl").write_text('{"stop_requested":true}\n{"rc":0}')
        with self.assertRaises(ValueError):
            rec.check_launch(self.ar)

    @unittest.skipUnless(os.getenv("TRACE_ROOT"), "optional pinned metadata")
    def test_command_line(self):
        trace_root = Path(os.environ["TRACE_ROOT"])
        self.trace, checksum = audit.read_trace(trace_root,"4.2",3)
        self.make_ar(checksum)
        args = SimpleNamespace(output=self.root/"reports",prefix=3,native=[("4.2",self.nat.parent)],
                               ar=[("4.2",self.ar)],trace_root=trace_root,no_plots=not os.getenv("CHECK_PLOTS"))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(rec.process(args),0)
        self.assertTrue((args.output/"pairs.csv").is_file())
        self.assertEqual(json.loads((args.output/"native-rps4.2-1.json").read_text())["run"],"native")


if __name__ == "__main__":
    unittest.main()
