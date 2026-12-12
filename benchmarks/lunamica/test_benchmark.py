"""No model or network. Verify the request set and recomputation against fixed inputs."""

import contextlib
import hashlib
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import client
import eight
import finalbench
import report


def mock_request(prompt, effort, cap, bar=None):
    if bar:
        bar.wait(timeout=2)
    text = prompt[-1]["content"] if isinstance(prompt, list) else prompt
    if isinstance(prompt, list):
        obj = json.loads(prompt[1]["content"])
        obj["ticket"] = int(re.search(r"改為 (\d+)", text)[1])
        answer = json.dumps(obj)
    elif "唯一的 batch" in text:
        answer = json.dumps(
            {
                "batch": int(re.search(r"batch 為 (\d+)", text)[1]),
                "ticket": int(re.search(r"ticket = (\d+)", text)[1]),
            }
        )
    elif cap == 224:
        answer = "中文樣本"
    else:
        answer = re.search(r"(?:取件代碼為 |取件代碼是 |四位數字 )(\d+)", text)[1]
    return dict(
        answer=answer,
        elapsed=1.5,
        visible=0.5,
        finish="length" if cap == 224 else "stop",
        usage=dict(
            prompt_tokens=16433,
            completion_tokens=cap,
            prompt_tokens_details=dict(
                cached_tokens=8217
                if "唯一的 batch" in text and "分組 1，" not in text
                else 0
            ),
        ),
    )


class BenchmarkTest(unittest.TestCase):
    def test_replay_and_fail_closed(self):
        old = Path.cwd()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(client, "invoke", mock_request),
            patch.object(eight.time, "sleep", lambda _: None),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            try:
                os.chdir(tmp)
                for tag in "ABC":
                    finalbench.counts[tag] = eight.counts[tag] = 0
                    for _ in range(5):
                        finalbench.run(tag, ["warm"], "finalbench")
                result = report.score([Path(tmp)])
                for tag in "ABC":
                    self.assertEqual(result[tag]["correct"], 155)
                    self.assertEqual(result[tag]["hits"], 35)
                self.assertEqual(
                    result["input_digest"],
                    "42545f4d0a9feeeb69f7e93610ef48bea2a1dcbcaed55ec8cbfc12a35e40ad95",
                )
                p = Path("task.jsonl")
                rows = list(map(json.loads, p.read_text().splitlines()))
                rows[0]["answer"] = "wrong"

                def replace():
                    p.write_text("".join(json.dumps(x) + "\n" for x in rows))

                replace()
                self.assertEqual(report.score([Path(tmp)])["A"]["correct"], 154)
                rows[2]["sha"] = hashlib.sha256(b"different").hexdigest()
                replace()
                with self.assertRaisesRegex(ValueError, "prompt hash"):
                    report.score([Path(tmp)])
                rows.pop()
                replace()
                with self.assertRaisesRegex(ValueError, "expect exactly"):
                    report.score([Path(tmp)])
            finally:
                os.chdir(old)
