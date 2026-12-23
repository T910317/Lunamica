"""Cross-check all 80 CPU fixture runs against the independent row counters."""
import csv
from decimal import Decimal
import math
from pathlib import Path
import statistics
import tempfile
import unittest

import verify_queue


DATA = Path(__file__).with_name("queue.csv")


class Schedule(unittest.TestCase):
    def test_recompute(self):
        data = verify_queue.load(DATA)
        self.assertEqual(len(data), 80)
        self.assertEqual(sum(int(t["short_count"]) + int(t["long_count"]) for t in data.values()), 132160)
        for name, counts in (("Timed", (2, 1)), ("Turn", (0, 0))):
            pool = [r for (_, _, a), r in data.items() if a == name]
            self.assertEqual(counts, tuple(sum(int(r[c + "_over30"]) for r in pool) for c in ("short", "long")))
        compared = list(verify_queue.results(data))
        self.assertEqual(len(compared), 14)
        for size, field, base, turn, change, pct, wins in compared:
            sets = [[Decimal(data[size, i, a][field]) for i in range(1, 21)] for a in ("Timed", "Turn")]
            before, after = sets
            self.assertAlmostEqual(base, float(statistics.median(before)))
            self.assertAlmostEqual(turn, float(statistics.median(after)))
            diffs = [b - a for a, b in zip(before, after)]
            self.assertAlmostEqual(change, float(statistics.median(diffs)))
            self.assertAlmostEqual(pct, float(100 * statistics.median(d / x for d, x in zip(diffs, before))))
            self.assertEqual(wins, sum(v < 0 for v in diffs))
            self.assertTrue(all(math.isfinite(n) for n in (base, turn, change, pct)))

    def test_arrivals(self):
        records = list(verify_queue.arrivals())
        self.assertEqual(len(records), 15)
        with DATA.with_name("arrivals.csv").open(encoding="utf-8", newline="") as fp:
            values = list(csv.DictReader(fp))
        self.assertEqual(sum(int(v["count"]) for v in values), 8480)
        for name, m, first, second, diff, wins in records:
            d = {(v["lock"], int(v["pair"])): Decimal(v[m]) for v in values if v["mode"] == name}
            x, y = ([d[a, i] for i in range(1, 21)] for a in ("Timed", "Turn"))
            self.assertAlmostEqual(first, float(statistics.median(x)))
            self.assertAlmostEqual(second, float(statistics.median(y)))
            self.assertAlmostEqual(diff, float(statistics.median(b - a for a, b in zip(x, y))))
            self.assertEqual(wins, sum(b < a for a, b in zip(x, y)))

    def test_reject_malformed_data(self):
        with DATA.open(encoding="utf-8", newline="") as src:
            original = list(csv.DictReader(src))

        def invalid(mutate):
            records = [r.copy() for r in original]
            mutate(records)
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "trial.csv"
                with p.open("w", newline="", encoding="utf-8") as out:
                    w = csv.DictWriter(out, fieldnames=list(original[0]))
                    w.writeheader()
                    w.writerows(records)
                with self.assertRaises(ValueError):
                    verify_queue.load(p)

        invalid(lambda rows: rows.pop())
        invalid(lambda rows: rows.append(rows[0]))
        for column, val in [("short_count", "0"), ("lock", "Missing"), ("long_clients", "0"),
                            ("long_median_s", "NaN"), ("wall_s", "inf"), ("short_p95_s", "0.000001"),
                            ("short_worst_s", "1000"), ("short_over30", "9999"), ("long_over30", "-1")]:
            with self.subTest(column=column):
                invalid(lambda rows: rows[0].__setitem__(column, val))


if __name__ == "__main__":
    unittest.main()
