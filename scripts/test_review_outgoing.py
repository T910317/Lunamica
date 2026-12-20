import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import review_outgoing as gate
else:
    import review_outgoing as gate


class LocalChecks(unittest.TestCase):
    def test_rules(self):
        gate.scan("127.0.0.1 name@users.noreply.github.com")
        for sample in ("ghp" + "_" + "Z" * 32, "192." + "168.1.1", "/Us" + "ers/guest",
                       "dev@" + "example.org", "Binary files " + "a and b differ",
                       "password=" + "x" * 14, "hidden" + chr(0)):
            with self.subTest(length=len(sample)), self.assertRaises(ValueError):
                gate.scan(sample)

    def test_boundaries(self):
        data = "abc" * 9000
        a, b, c = gate.parts(data)
        self.assertEqual(a + b[256:] + c[256:], data)
        self.assertEqual(a[-256:], b[:256])

    def test_destinations(self):
        for dest in ("main", "develop/bypass", "dev", "release/alpha", "feature/evil name"):
            with self.assertRaises(ValueError):
                gate.outgoing("base", "head", dest)

    def test_intermediate_content(self):
        with tempfile.TemporaryDirectory() as d:
            old = os.getcwd()
            try:
                os.chdir(d)
                def git(*args):
                    return subprocess.check_output(["git", "-c", "user.name=Test",
                        "-c", "user.email=test@users.noreply.github.com",
                        "-c", "commit.gpgsign=false", *args], text=True)
                git("init", "-q")
                git("commit", "-qm", "base", "--allow-empty")
                with open("example", "w") as f:
                    f.write("10." + "12.34.56")
                git("add", "example")
                git("commit", "-qm", "add")
                git("rm", "example")
                git("commit", "-qm", "remove")
                with self.assertRaisesRegex(ValueError, "local address"):
                    gate.outgoing("HEAD~2", "HEAD", "research/test")
            finally:
                os.chdir(old)

    @patch.object(gate, "local_server")
    @patch.object(gate.http.client, "HTTPConnection")
    def test_verdict(self, http, listener):
        reply = http.return_value.getresponse.return_value
        reply.status = 200
        for text, stop in [("PASS", "length"), ("BLOCK MACHINE 4", "stop"),
                           ("maybe", "stop"), ("PASS", "stop")]:
            reply.read.return_value = json.dumps(dict(model="model", choices=[
                dict(finish_reason=stop, message=dict(content=text))]))
            if text == "PASS" and stop == "stop":
                gate.review("127.0.0.1", 8080, "model", "data")
            else:
                with self.assertRaises(ValueError):
                    gate.review("127.0.0.1", 8080, "model", "data")
        self.assertEqual(listener.call_count, 4)

    @patch.object(gate.subprocess, "check_output", return_value=b"p1\ncproxy\nn127.0.0.1:8080\n")
    def test_local_only(self, _):
        for addr in ["127.0.0.1", "8.8.8.8"]:
            with self.assertRaises(ValueError):
                gate.local_server(addr, 8080)
