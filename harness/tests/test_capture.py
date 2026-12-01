"""Exercise Parquet I/O for a synthetic capture."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import capture  # noqa: E402


def test_capture_save_and_load(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "DONORS", tmp_path)
    weights = np.array([1.0, 2.0])
    table = pd.DataFrame({"x": [1.0, 2.0], "y": [2.0, 3.0]})
    spec = capture.CapturedSpec(table, ["x"], ["y"], weights, 2, 0, 0.0, None, "synthetic")
    spec.recipients.append({"table": table, "index": np.array([0, 1])})
    capture.save(spec, "synthetic")

    donors, metadata = capture.load("synthetic")
    pd.testing.assert_frame_equal(donors, table.assign(__weight__=weights))
    assert metadata["recipients"][0]["n"] == len(table)
    pd.testing.assert_frame_equal(capture.load_recipients("synthetic"),
                                  table.assign(__index__=[0, 1]))
