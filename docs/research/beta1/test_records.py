"""Extra integrity checks for the numeric export. Does not require models."""
import csv
from decimal import Decimal
import math
from pathlib import Path
import re
import statistics
import tempfile
import unittest

import verify


ROOT = Path(__file__).resolve().parent
HEADER = ["trial", "arm", "pair", "exact_pass", "exact_total", "read_hits", "retained", *verify.FIELDS]


def exact_count(trial, pair):
    if trial == "device":
        return 8 if pair <= 3 else 6
    return {"stock": 69, "standard": 73, "native": 66, "tile": 3, "revision": 10}[trial]


def read_table(folder):
    with (folder / "trials.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != HEADER:
            raise ValueError("Unexpected header")
        for index, row in enumerate(reader, 2):
            if None in row or any(q is None for q in row.values()):
                raise ValueError(("Shape", index))
            if any(not re.fullmatch(r"[0-9]+", row[k]) for k in HEADER[2:6]):
                raise ValueError(("Counter", index))
            if row["retained"] and not re.fullmatch(r"[0-3]", row["retained"]):
                raise ValueError(("Reuse", index))
            if any(v and not re.fullmatch(r"[0-9]+\.[0-9]{6}", v)
                   for v in (row[k] for k in verify.FIELDS)):
                raise ValueError(("Value", index))
            if row["trial"] not in verify.ARMS or int(row["exact_total"]) != exact_count(row["trial"], int(row["pair"])):
                raise ValueError(("Answer count", index))
    return verify.load(folder)


class RecordedPairs(unittest.TestCase):
    def test_every_pair_and_ratio(self):
        data = read_table(ROOT)
        self.assertEqual(236, len(data))
        total = 0
        for scenario, old, new, col, count, x, y, ratio, wins, p95, worst in verify.contrasts(data):
            total += 1
            size = 3 if (scenario == "device" and col in {"read128", "read192"}) else verify.PAIRS[scenario]
            self.assertEqual(size, count)
            refs = [Decimal(data[scenario, old, i][col]) for i in range(1, size + 1)]
            tests = [Decimal(data[scenario, new, i][col]) for i in range(1, size + 1)]
            self.assertAlmostEqual(x, float(statistics.median(refs)))
            self.assertAlmostEqual(y, float(statistics.median(tests)))
            speed = col in {"decode", "warm4", "warm16"}
            factors = [(b/a if speed else a/b) for a, b in zip(refs, tests)]
            self.assertAlmostEqual(ratio, float(statistics.median(factors)))
            self.assertEqual(wins, sum(q > 1 for q in factors))
            self.assertEqual(p95, float(sorted(tests)[math.ceil(size * .95) - 1]))
            self.assertEqual(worst, float(max(tests)))
        self.assertEqual(87, total)

    def test_mixed_requests(self):
        sessions = read_table(ROOT)
        with (ROOT / "mixed.csv").open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, [
                "arm", "pair", "send1", "wait1", "send2", "wait2", "send3", "wait3", "last_from_batch"
            ])
            rows = list(reader)
        by_key = {(r["arm"], int(r["pair"])): r for r in rows}
        self.assertEqual(len(rows), 54)
        self.assertEqual(set(by_key), {(a, i) for a in verify.ARMS["stock"] for i in range(1, 19)})
        for (arm, i), row in by_key.items():
            self.assertNotIn(None, row)
            for key, value in row.items():
                if key not in ("arm", "pair"):
                    self.assertRegex(value, r"^[0-9]+\.[0-9]{6}$")
            offsets = [float(row[f"send{j}"]) for j in range(1, 4)]
            waits = [float(row[f"wait{j}"]) for j in range(1, 4)]
            self.assertTrue(0 < offsets[0] < offsets[1] < offsets[2])
            self.assertGreater(min(waits), 0)
            self.assertAlmostEqual(max(waits), float(sessions["stock", arm, i]["shorts"]))
            self.assertGreaterEqual(float(row["last_from_batch"]) + .000003,
                                    max(x + y for x, y in zip(offsets, waits)))

        observed, changes = verify.mixed_order(sessions)
        self.assertEqual(54, len(observed))
        # Recalculate in decimal using exactly the values released in this CSV.
        def quantities(arm, i):
            record = by_key[arm, i]
            waits = [Decimal(record[f"wait{j}"]) for j in range(1, 4)]
            return waits + [max(waits), Decimal(record["last_from_batch"])]

        diffs = [[b - a for a, b in zip(quantities("Alpha", i), quantities("Beta", i))]
                 for i in range(1, 19)]
        self.assertEqual(5, len(changes))
        for column, measured in zip(zip(*diffs), changes):
            self.assertAlmostEqual(float(statistics.median(column)), measured, places=12)

    def test_reject_bad_records(self):
        data = read_table(ROOT)
        order = sorted(data)

        def rejects(patch):
            rows = [data[key].copy() for key in order]
            patch(rows)
            with tempfile.TemporaryDirectory() as path:
                folder = Path(path)
                with (folder / "trials.csv").open("w", encoding="utf-8", newline="") as out:
                    writer = csv.DictWriter(out, fieldnames=HEADER)
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaises(ValueError):
                    read_table(folder)

        rejects(lambda r: r.pop())
        rejects(lambda r: r[0].__setitem__("pair", "12"))
        rejects(lambda r: r[0].__setitem__("trial", "unknown"))
        rejects(lambda r: r.append(r[0].copy()))
        for key, value in [("exact_total", "45"), ("pair", "999"), ("read_hits", "1"),
                           ("read4", "NaN"), ("read4", "0.000000"), ("read4", ""),
                           ("read4", "2.45454123"), ("exact_pass", "99"), ("retained", "2")]:
            with self.subTest(key=key, value=value):
                rejects(lambda r: r[0].__setitem__(key, value))


if __name__ == "__main__":
    unittest.main()
