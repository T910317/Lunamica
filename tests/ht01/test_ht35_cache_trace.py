"""Offline checks for the synthetic snapshot failure report."""
import contextlib
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ane_parents import report_cache_failure


class Diagnostics(unittest.TestCase):
    def test_empty_and_failed_capture(self):
        keep = ["[snapshot-miss] reason=empty status=0 code=0",
                "[snapshot-miss] reason=capture status=5 code=-1"]
        other = ["[snapshot-miss] reason=empty note=private", "[snapshot-miss] status=oops"]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            report_cache_failure("\n".join(keep + other))
        self.assertEqual(output.getvalue().splitlines(), keep)

    def test_drop_and_truncated_input(self):
        keep = ["[document-tail] prefix=12160 prompt=12310 saved=1",
                "[night] slots=6 bytes=2195456 target=0 old=-1 old_priority=-1 new=12309 priority=1",
                "[snapshot-drop] pos=12160 kind=prior reason=restore-unavailable",
                "[document-pair] select=12160"]
        other = ["[night] user=foo", "[document-pair] select=0 prompt=hello",
                 "[document-parents] original=0 chosen=1 extra=secret",
                 "text", "[night] target=" + "0"*400, "[night-auto] {}"]
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            report_cache_failure("\n".join(keep + other))
        self.assertEqual(output.getvalue().splitlines(), keep)
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            report_cache_failure("\n".join(keep * 90))
        self.assertEqual(output.getvalue().splitlines(), keep * 24)


if __name__ == "__main__":
    unittest.main()
