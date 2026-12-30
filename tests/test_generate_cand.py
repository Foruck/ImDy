import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np


class CandidateIndexTest(unittest.TestCase):
    def test_indices_match_converted_samples_and_loader_paths(self):
        script = Path(__file__).resolve().parents[1] / "generate_cand.py"
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            for split, frames in (("train", 20), ("test", 30)):
                directory = data / ("imdy_" + split)
                directory.mkdir(parents=True)
                joblib.dump({"mpos": np.zeros((frames, 2, 3))}, directory / "0.pkl")
                (directory / ".DS_Store").touch()

            # A second run must not treat an existing index as a sample.
            for _ in range(2):
                subprocess.run([sys.executable, str(script)], cwd=tmp, check=True)
                for split, frames in (("train", 20), ("test", 30)):
                    directory = data / ("imdy_" + split)
                    candidates = joblib.load(directory / "cand.pkl")
                    self.assertEqual(candidates, [("0.pkl", frames)])
                    sample = joblib.load(directory / candidates[0][0])
                    self.assertEqual(sample["mpos"].shape[0], frames)
