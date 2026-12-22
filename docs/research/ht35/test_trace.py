"""Negative controls for the archived proof. No model or request client."""
import copy
import json
import unittest

from verify import HERE, one


class Trace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials=json.loads((HERE/"trace.json").read_text())["runs"]

    def test_live_counter_and_masks(self):
        r=copy.deepcopy(self.trials["r10-eight"])
        one("valid",r)
        for field in ("gpu_rows","written","placed","marked_blocks"):
            x=copy.deepcopy(r)
            x["routed"][field]-=1
            with self.assertRaises(ValueError):
                one("invalid",x)

    def test_prompt_and_digest(self):
        for key,edit in (("request_sha","0"*64),("answer_sha","0"*64),
                         ("correct",False),("hit",6),("first_s",-1)):
            t=copy.deepcopy(self.trials["r10-p1w"])
            t["results"][0][key]=edit
            with self.assertRaises(ValueError):
                one("mismatch",t)

    def test_edit_and_previous_quality_miss(self):
        t=copy.deepcopy(self.trials["r8-w-cap"])
        t["results"][1]["hit"]=196543
        with self.assertRaises(ValueError):
            one("bad hit",t)
        failed=copy.deepcopy(self.trials["r10a-q0"])
        failed["results"][0]["correct"]=True
        with self.assertRaises(ValueError):
            one("inflated score",failed)


if __name__=="__main__":
    unittest.main()
