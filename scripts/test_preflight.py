"""Offline fixtures. These tests never query a running service."""

import unittest
import preflight


class PreflightTest(unittest.TestCase):
    def test_lms(self):
        self.assertEqual(preflight.lms_count("[]"), 0)
        self.assertEqual(preflight.lms_count('[{"id":"test"}]'), 1)
        with self.assertRaises(ValueError):
            preflight.lms_count('{"error":"not connected"}')

    def test_file_evidence(self):
        rows = [
            "p3",
            "n/a/model.GGUF",
            "n/a/weights.safetensors",
            "p9",
            "n/b/notes.txt",
            "p12",
            "n/model.mlmodelc/data",
        ]
        self.assertEqual(dict(preflight.parse_files(rows)), {3: 2, 12: 1})

    def test_ports(self):
        rows = ["p1", "n127.0.0.1:8089", "n[::1]:8089", "p2", "n*:8000"]
        self.assertEqual(dict(preflight.parse_listeners(rows)), {1: {8089}, 2: {8000}})
