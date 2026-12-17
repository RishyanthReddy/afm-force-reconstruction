import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from afm.benchmark import map_statistics
from afm.evidence import verify
from afm.example import surface
from afm.metrics import passed
from afm.viewer import write_viewer
from reproduce import demo


class ReleaseTests(unittest.TestCase):
    def test_evidence(self):
        with contextlib.redirect_stdout(io.StringIO()):
            verify()

    def test_every_start(self):
        x = surface(24, 30)[1][:512]
        rows = list(map_statistics(x, 16, [6]))
        self.assertEqual([r["start"] for r in rows], ["selected", 0, 1, 2, 3, 4])
        for row in rows:
            self.assertEqual(row["hidden"], 256 * 24)
            self.assertLessEqual(row["hidden_p50_nN"], row["hidden_p95_nN"])

    def test_viewer(self):
        z, x = surface(64)
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = Path(folder)
            demo(x, out)
            result = write_viewer(out, z, x).read_text()
            self.assertNotIn("__DATA__", result)
            self.assertNotIn("https://", result)
            with np.load(out / "adaptive-30.npz") as run:
                good = passed(run["errors"])
                self.assertTrue(good.any() and not good.all())
                self.assertIn(3597, run["rows"])
                self.assertEqual(len(run["positions"]), 30)
