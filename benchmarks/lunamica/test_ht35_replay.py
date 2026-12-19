"""Offline controls. Never open a model or issue HTTP."""
import argparse
import hashlib
import json
import math
import struct
import unittest

import ht35_replay as r


class ReplayTests(unittest.TestCase):
    def test_file_and_boundaries(self):
        ids = struct.pack("<4i", 8, 6, 0, 1)
        self.assertEqual(r.canonical(b"8,6, 0,1\n", "csv"), ids)
        self.assertEqual(r.canonical(ids, "i32le"), ids)
        for raw, fmt in [(b"", "i32le"), (ids[:-1], "i32le"), (b"03,,2", "csv"),
                         (b"-1,2", "csv"), (b"1.0", "csv"), (b"1\n2", "csv"),
                         (b"\xff"*4, "i32le"), (bytes(50001*4), "i32le")]:
            with self.assertRaises(ValueError):
                r.canonical(raw, fmt)
        for prefix, segment, limit in [(0, 1, 8), (4, 1, 8), (2, 0, 8), (2, 1, 3)]:
            with self.assertRaises(ValueError):
                r.validate(ids, prefix, segment, limit)
        self.assertEqual(r.validate(ids, 2, 1, 4), hashlib.sha256(ids).hexdigest())

    def test_windows(self):
        first, parts = r.windows([(x, x/2) for x in range(1, 7)], 2)
        self.assertEqual(first["wall_ms"], 1)
        self.assertEqual([(a["first"], a["last"], a["wall_ms"]) for a in parts],
                         [(2, 3, 5), (4, 5, 9), (6, 6, 6)])
        self.assertEqual(r.windows([(2, 1)], 2)[1], [])
        for bad in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                r.windows([(bad, 1)], 2)

    def test_summary_only_and_incomplete(self):
        args = argparse.Namespace(prefix_len=2, segment=1, context=128, ane_models="off",
                                  ane_rows=256, ht35="off")
        raw = struct.pack("<4i", 5, 1, 8, 9)
        log = ("secret-diagnostic\nREPLAY_OK 300 40 128 4\nREPLAY_MS 50 48\n"
               "REPLAY_MS 10 9\nREPLAY_MS 12 8\n")
        data = r.report(log, "private-model-path", args, raw)
        self.assertNotIn("secret", json.dumps(data))
        self.assertNotIn("private", json.dumps(data))
        self.assertEqual(data["prefill_ms"], 50)
        self.assertEqual(data["decode"]["wall_ms"], 22)
        self.assertEqual(data["first_decode"]["wall_ms"], 10)
        self.assertEqual(data["later_segments"][0]["wall_ms"], 12)
        for malformed in (log.replace("128 4", "128 3"), log.replace("10 9", "nan 9"),
                          log.split("REPLAY_MS 12")[0]):
            with self.assertRaises(ValueError):
                r.report(malformed, "", args, raw)

    def test_shadow_without_dispatch(self):
        lines = [
            "[ht35] ready mode=shadow rows=512 min=1 layers=40 gain=0 explicit_sigmoid=1",
            "[ht35] shadow layer=0 slot=1 tokens=2048 expert=12 count=128 evaluated=128 "
            "placed=0 compared=128 core_us=1 blocks=1 gain=0 gpu_rows=16384 drop64=0 drop32=0",
            "[ht35] batch_done", "[qwen4 mixed ane] 120 CoreML projections completed",
        ]
        plan = "shadow-sg/512/1/0:12"
        self.assertEqual(r.telemetry(lines, plan, True)["compared"], 128)
        lines[1] = lines[1].replace("128", "0").replace("blocks=1", "blocks=0")
        with self.assertRaises(ValueError):
            r.telemetry(lines, plan, True)

    def test_require_actual_dispatch(self):
        lines = [
            "[ht35] ready mode=split rows=2048 min=1 layers=40 gain=3 explicit_sigmoid=0",
            "[ht35] split layer=7 slot=0 tokens=2048 expert=12 count=513 evaluated=513 "
            "placed=513 compared=0 core_us=5.1 blocks=2 gain=3 gpu_rows=15871 drop64=8 "
            "drop32=1 keep64=245 keep32=31",
            "[ht35] batch_done",
            "[qwen4 mixed ane] 100 CoreML projections completed",
        ]
        plan = "split/2048/1/7:12@3"
        out = r.telemetry(lines, plan, True)
        self.assertEqual((out["placed"], out["blocks"], out["projections"]), (513, 2, 100))
        for old, new in [("placed=513", "placed=0"), ("evaluated=513", "evaluated=0"),
                         ("expert=12", "expert=13"), ("drop32=1", "drop32=0"),
                         ("blocks=2", "blocks=0"), ("gpu_rows=15871", "gpu_rows=16384"),
                         ("batch_done", "interrupted"), ("100 CoreML", "0 CoreML")]:
            with self.assertRaises(ValueError):
                r.telemetry([s.replace(old, new) for s in lines], plan, True)
        with self.assertRaises(ValueError):
            r.telemetry(lines[:1]+lines[-1:], plan, True)
        with self.assertRaises(ValueError):
            r.telemetry(lines, "off", True)
        self.assertEqual(r.telemetry([], "off", False)["placed"], 0)


if __name__ == "__main__":
    unittest.main()
