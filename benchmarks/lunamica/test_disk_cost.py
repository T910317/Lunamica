"""No model. Check the SSD cost curve against hand-computed cases and the Rust rule."""

import unittest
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
                want = be is not None and reuse >= be
                self.assertEqual(disk_cost.worth(c, reuse), want, (write, read, reuse))

    def test_never_when_restore_slow(self):
        c = disk_cost.costs({**RATES, "read_mb_s": 0.5}, 4096)
        self.assertIsNone(disk_cost.break_even(c))
        self.assertFalse(any(disk_cost.curve({**RATES, "read_mb_s": 0.5})[0]["save"].values()))

    def test_rejects_missing_rates(self):
        with self.assertRaises(ValueError):
            disk_cost.costs({**RATES, "read_mb_s": 0}, 1024)


if __name__ == "__main__":
    unittest.main()
