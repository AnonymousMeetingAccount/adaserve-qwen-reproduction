"""CPU tests with synthetic packets. No generated stream is a benchmark result."""
import asyncio
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay as ar

TRACE = dict(emission_time_ms=0.0, input_length=9, output_length=256, prompt="A", slo_ratio=1.2)


class Tokenizer:
    def encode(self, prompt, add_special_tokens):
        assert not add_special_tokens
        return NS(ids=[17] * len(prompt))


def packet(ids, reason=None):
    return NS(outputs=[NS(token_ids=ids, finish_reason=reason, stop_reason=None)], finished=bool(reason))


class CPU(unittest.TestCase):
    def test_options(self):
        for v in ("0.8.4", "0.25.1+cu130"):
            opts = ar.options(v, "model")
            self.assertEqual(opts["tensor_parallel_size"], 4)
            self.assertEqual(opts["max_num_seqs"], 512)
            self.assertEqual(opts["dtype"], "float16")
            self.assertFalse(opts["enable_chunked_prefill"])
            self.assertFalse(opts["enable_prefix_caching"])
            self.assertEqual(opts["generation_config"], "vllm")
            self.assertEqual("max_seq_len_to_capture" in opts, v == "0.8.4")
        self.assertRaises(ValueError, ar.options, "0.9.0", "model")

    def test_real_hash_required(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "trace"
            f.write_text(json.dumps([TRACE]))
            self.assertRaisesRegex(ValueError, "sha256", ar.load_trace, f, "4.2", 1)

    def test_context(self):
        ids, cap = ar.encode(Tokenizer(), TRACE)
        self.assertEqual(ids, [ar.BOS, 17])
        self.assertEqual(cap, 256)
        self.assertEqual(ar.encode(Tokenizer(), dict(TRACE, prompt="A"*1885))[1], 162)
        self.assertRaises(ValueError, ar.encode, Tokenizer(), dict(TRACE, prompt="A"*2047))

    def test_stop_validation(self):
        r = dict(first_s=1.5, finish_s=1.6, slo_ratio=-50)
        for ids, reason, cap in [([], "stop", 2), ([1], "length", 2), ([1], "stop", 2),
                                 ([ar.BOS, 3], "length", 2), ([1, 2], "length", 1)]:
            self.assertRaises(RuntimeError, ar.summary, r, ids, cap, reason)
        ar.summary(r, [1, 2], 2, "length")
        self.assertFalse(r["eos"])

    def test_two_cleanup_paths(self):
        closed = []
        ar.close_engine(NS(shutdown=lambda: closed.append(1)))
        ar.close_engine(NS(shutdown_background_loop=lambda: closed.append(2),
                           engine=NS(model_executor=NS(shutdown=lambda: closed.append(3)))))
        self.assertEqual(closed, [1, 2, 3])


class Streaming(unittest.IsolatedAsyncioTestCase):
    async def test_clock_and_eos(self):
        async def generate(prompt, sample, rid):
            self.assertEqual(prompt["prompt_token_ids"], [ar.BOS, 17])
            self.assertEqual(sample.stop_token_ids, [151643])
            self.assertTrue(sample.ignore_eos)
            self.assertEqual(sample.max_tokens, 256)
            yield packet([])
            yield packet([151645])  # chat EOS alone does not stop the Qwen artifact
            yield packet([151645, 151643])
            yield packet([151645, 151643], "stop")
        clock = iter([0., .001, .5, .6, .66, .7, .8])
        log, events = io.StringIO(), io.StringIO()
        r = await ar.stream(0, TRACE, Tokenizer(), NS(generate=generate), NS, clock.__next__, log, events)
        self.assertEqual(r, json.loads(log.getvalue()))
        self.assertEqual(json.loads(events.getvalue())["new_tokens"], [1, 1])
        self.assertEqual((r["first_s"], r["finish_s"], r["stream_end_s"]), (.6, .66, .8))
        self.assertAlmostEqual(r["tpot_ms"], 30)
        self.assertAlmostEqual(r["tpot_n_minus_one_ms"], 60)
        self.assertTrue(r["attained"] and r["eos"])

    async def test_open_loop(self):
        ready = asyncio.Event()
        async def generate(prompt, sample, rid):
            if rid == "0":
                await asyncio.wait_for(ready.wait(), 1)
            else:
                ready.set()
            yield packet([151643], "stop")
        with TemporaryDirectory() as d:
            info = {}
            await ar.run_trace([TRACE, dict(TRACE, emission_time_ms=4)], Tokenizer(),
                               NS(generate=generate), NS, Path(d), info)
            records = [json.loads(s) for s in (Path(d)/"requests.jsonl").read_text().splitlines()]
            self.assertEqual([r["index"] for r in records], [1, 0])
            self.assertGreaterEqual(records[0]["submit_s"], .004)
            self.assertGreaterEqual(info["elapsed_s"], records[1]["finish_s"])
            self.assertIsNone(records[0]["tpot_n_minus_one_ms"])
            self.assertEqual(info["completed"], 2)
            self.assertAlmostEqual(info["goodput"] * info["elapsed_s"], 2)

    async def test_broken_stream_not_scored(self):
        async def generate(*args):
            yield packet([1])
            yield packet([2, ar.BOS], "stop")
        with TemporaryDirectory() as d:
            info = {}
            with self.assertRaisesRegex(RuntimeError, "non-cumulative"):
                await ar.run_trace([TRACE, dict(TRACE, emission_time_ms=10000)], Tokenizer(),
                                   NS(generate=generate), NS, Path(d), info)
            self.assertIn("non-cumulative", (Path(d)/"requests.jsonl").read_text())
            self.assertEqual(info["completed"], 0)
            self.assertNotIn("goodput", info)


if __name__ == "__main__":
    unittest.main()
