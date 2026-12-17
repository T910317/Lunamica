import unittest

from paired_prefill import compare


def wave(index, slow, primed):
    rows = [dict(slot=j, start=0 if j == 0 else 0.1 if j <= 3 else 2,
                 wall=10 if not j else (slow if j == 6 else 1),
                 correct=True, cached=0, prompt=332, body=f"{index}.{j}") for j in range(7)]
    return dict(index=index, lead=1.25 if primed else 0, rows=rows, joined=0, park=[],
                primer=dict(body=f"warm.{index}") if primed else None)


class PairedPrefill(unittest.TestCase):
    def test_separate_first_use_from_deliberate_warming(self):
        data = {k: [wave(0, wait, False), wave(1, 1, True)] for k, wait in (("off", 10), ("on", 4))}
        data["on"][0]["rows"][5]["correct"] = False
        p = compare(data)
        self.assertEqual(p["cold"]["off"]["guest_max"], 10)
        self.assertEqual(p["cold"]["on"]["guest_max"], 4)
        self.assertEqual(p["cold"]["on"]["correct"], 6)
        self.assertEqual(p["cold"]["on"]["early_correct"], 5)
        self.assertEqual(p["primed"]["off"]["execution_seconds"], [11.25])

    def test_unpaired_wave_and_changed_body_are_not_comparable(self):
        for fault in ("missing", "changed", "reordered", "priming", "unsent", "hit"):
            data = {k: [wave(0, 2, False), wave(1, 1, True)] for k in ("off", "on")}
            changed = data["on"][0]
            if fault == "missing":
                data["off"].pop()
            if fault == "changed":
                changed["rows"][1]["body"] += "!"
            if fault == "reordered":
                data["on"].reverse()
            if fault == "priming":
                changed["lead"] = 1
            if fault == "unsent":
                del changed["rows"][1]["body"]
            if fault == "hit":
                changed["rows"][6]["cached"] = 123
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                compare(data)
