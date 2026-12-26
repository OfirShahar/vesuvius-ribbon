"""No download is permitted in the default demo or the unit tests."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json
from benchmark.demo import compare, demo, HERE


class DemoTests(unittest.TestCase):
    def test_detect_drift(self):
        expected = json.loads((HERE / "metrics/wide.json").read_text())
        actual = {k: dict(expected[k]) for k in ("front", "checked", "selected")}
        compare(actual, expected)
        actual["selected"]["far"] += 1
        with self.assertRaisesRegex(ValueError, "selected far"):
            compare(actual, expected)

    def test_no_network_or_overwrite(self):
        with tempfile.TemporaryDirectory() as root, patch(
            "benchmark.demo.urlopen"
        ) as get, patch("benchmark.cache.urllib.request.urlopen") as remote:
            p = Path(root)
            with self.assertRaises(FileNotFoundError):
                demo(p, p / "out")
            with self.assertRaises(FileExistsError):
                demo(p, p, fetch=True)
            self.assertFalse((p / "out").exists())
            get.assert_not_called()
            remote.assert_not_called()

    def test_seed_only_and_scoring_paths(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as root, patch(
            "benchmark.demo.prepare"
        ), patch("benchmark.demo.read", return_value=np.zeros((80, 300, 3))), patch(
            "benchmark.demo.track"
        ) as tracker, patch(
            "benchmark.demo.run", autospec=True
        ) as scorer:
            inputs = Path(root)
            out = inputs / "out"

            def score(inputs, data, local, report, **kwargs):
                self.assertEqual(local, out / "track")
                report.mkdir(parents=True)
                (report / "scores.json").write_bytes(
                    (HERE / "metrics/wide.json").read_bytes()
                )

            scorer.side_effect = score
            demo(inputs, out)
            self.assertEqual(tracker.call_args.args[0].shape, (3, 280, 3))
