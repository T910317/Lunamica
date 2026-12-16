"""No model. Check the SSD cost curve against hand-computed cases and the Rust rule."""

import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import mock_open, patch

import disk_cost

RATES = {"prefill_tok_s": 1000, "kv_bytes_per_tok": 1000, "write_mb_s": 1000, "read_mb_s": 2000}


class DiskCost(unittest.TestCase):
    def test_costs(self):
        c = disk_cost.costs(RATES, 1000)
        self.assertEqual(c, {"tokens": 1000, "bytes": 1_000_000, "prefill_us": 1_000_000,
                             "write_us": 1000, "read_us": 500})

    def test_break_even_matches_rule(self):
        for write, read in [(1000, 500), (1200, 300), (0, 0), (5, 899), (900, 900), (1, 2000)]:
            c = {"prefill_us": 900, "write_us": write, "read_us": read}
            be = disk_cost.break_even(c)
            for reuse in range(0, 2000):
                want = reuse * max(900 - read, 0) > write
                self.assertEqual(be is not None and reuse >= be, want)
                self.assertEqual(disk_cost.worth(c, reuse), want, (write, read, reuse))

    def test_never_when_restore_slow(self):
        c = disk_cost.costs({**RATES, "read_mb_s": 0.5}, 4096)
        self.assertIsNone(disk_cost.break_even(c))
        self.assertFalse(any(disk_cost.curve({**RATES, "read_mb_s": 0.5})[0]["save"].values()))

    def test_rejects_missing_rates(self):
        with self.assertRaises(ValueError):
            disk_cost.costs({**RATES, "read_mb_s": 0}, 1024)

    def test_decimal_rate_tie(self):
        rates = dict(prefill_tok_s=9900, kv_bytes_per_tok=7, write_mb_s=0.07, read_mb_s=7)
        row, = disk_cost.curve(rates, [1], [1, 2])
        self.assertEqual(row["write_us"], 100)
        self.assertEqual(row["break_even_reuse"], 2)
        self.assertEqual(row["save"], {"1": False, "2": True})

    def test_overheads_and_partial_bytes(self):
        rates = dict(RATES, kv_bytes_per_tok=1.25, write_mb_s=2, read_mb_s=4,
                     write_fixed_us=1.5, read_fixed_us=0.75)
        self.assertEqual(disk_cost.costs(rates, 4),
                         dict(tokens=4, bytes=5, prefill_us=4000, write_us=4, read_us=2))
        self.assertEqual(disk_cost.costs(rates, 1)["bytes"], 2)

    def test_invalid_measurements(self):
        for key in (*disk_cost.FIELDS, "write_fixed_us", "read_fixed_us"):
            for value in (True, -0.1, "2", None, float("inf"), float("nan")):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    disk_cost.costs({**RATES, key: value}, 10)
        for bad in ([], None, {}, {"prefill_tok_s": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                disk_cost.costs(bad, 10)

    def test_abi_limits(self):
        for n in (0, -1, True, 1.5, 2**64):
            with self.subTest(n=n), self.assertRaises(ValueError):
                disk_cost.costs(RATES, n)
        for bad in ({"prefill_tok_s": 1e-20}, {"write_fixed_us": 2**64},
                    {"read_mb_s": 1e-20}, {"kv_bytes_per_tok": 2**64}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                disk_cost.costs({**RATES, **bad}, 1)
        c = dict(prefill_us=1, read_us=0, write_us=2**32 - 1)
        self.assertIsNone(disk_cost.break_even(c))
        self.assertFalse(disk_cost.worth(c, 2**32 - 1))
        c["write_us"] -= 1
        self.assertEqual(disk_cost.break_even(c), 2**32 - 1)
        self.assertTrue(disk_cost.worth(c, 2**32 - 1))
        for reuse in (-1, 0.5, True, 2**32):
            with self.subTest(reuse=reuse), self.assertRaises(ValueError):
                disk_cost.worth(c, reuse)

    def test_cli_invalid_input(self):
        for text in ("{", "[]", '{"prefill_tok_s":NaN}'):
            error = StringIO()
            with patch("builtins.open", mock_open(read_data=text)), redirect_stderr(error):
                with self.assertRaises(SystemExit) as exit_status:
                    disk_cost.main(["rates.json"])
            self.assertEqual(exit_status.exception.code, 2)
            self.assertNotIn("Traceback", error.getvalue())


if __name__ == "__main__":
    unittest.main()
