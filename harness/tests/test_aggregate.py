"""The complete twin fit supersedes the original when both runs exist."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import aggregate  # noqa: E402


@pytest.mark.parametrize("old_exists,folds,expected", [
    (False, 4, []),
    (False, 5, ["puf_chain_twin"]),
    (True, 4, ["puf_chain"]),
    (True, 5, ["puf_chain_twin"]),
])
def test_twin_fit_replaces_original_only_when_complete(tmp_path, monkeypatch,
                                                       old_exists, folds, expected):
    results = tmp_path / "results"
    results.mkdir()
    if old_exists:
        (results / "selection_puf_chain.json").touch()
    (results / "selection_puf_chain_twin.json").write_text(json.dumps({"folds": list(range(folds))}))
    monkeypatch.setattr(aggregate, "ROOT", tmp_path)
    assert aggregate.keys() == expected
