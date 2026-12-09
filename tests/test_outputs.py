"""Contract tests for the submission files, using the provided score.py's own
validators. Skipped until scripts/train_predict.py has produced the outputs."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

score = importlib.import_module("score")
from freight import config  # noqa: E402

PRED = config.PREDICTIONS_PATH


@pytest.mark.skipif(not PRED.exists(), reason="run scripts/train_predict.py first")
def test_submission_passes_scorer_validation():
    score.validate_predictions(pd.read_csv(PRED))


@pytest.mark.skipif(not PRED.exists(), reason="run scripts/train_predict.py first")
def test_submission_follows_template_order_and_plain_format():
    sub = pd.read_csv(PRED)
    template = pd.read_csv(config.TEMPLATE_PATH)
    assert sub["load_id"].tolist() == template["load_id"].tolist()
    raw = PRED.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "no BOM"
    assert b"\r\n" not in raw, "LF line endings like the provided files"


@pytest.mark.skipif(not config.DECEMBER_PATH.exists(), reason="no December file")
def test_december_file_passes_scorer_validation():
    dec = pd.read_csv(config.DECEMBER_PATH)
    if dec["predicted_rate"].isna().all():
        pytest.skip("December predictions not filled yet")
    score.validate_december(dec)


def test_hyphenated_attachment_names_are_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "train-test.csv").write_text("x\n")
    assert config._data_file("train_test.csv").name == "train-test.csv"
    (tmp_path / "train_test.csv").write_text("x\n")
    assert config._data_file("train_test.csv").name == "train_test.csv"
