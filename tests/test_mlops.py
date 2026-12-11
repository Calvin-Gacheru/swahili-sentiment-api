import json

import pandas as pd
import pandera.errors
import pytest
import yaml

from swsent import quality_gate
from swsent.drift import read_log
from swsent.model import build_candidates
from swsent.monitoring import text_stats, word_vocabulary
from swsent.validate import validate_split
from tests.test_pipeline import NEG, NEU, POS


def frame():
    return pd.DataFrame({"text": POS + NEG + NEU,
                         "label": ["positive"] * 8 + ["negative"] * 8 + ["neutral"] * 8})


def test_validation_ok_and_bad():
    validate_split(frame())
    bad = frame()
    bad.loc[0, "label"] = "angry"
    bad.loc[1, "text"] = "x"
    with pytest.raises(pandera.errors.SchemaErrors) as e:
        validate_split(bad)
    assert "angry" in str(e.value) and "str_length" in str(e.value)
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_split(frame(), "train")          # far fewer rows than the real train split


def test_text_stats_detect_unknown_words():
    pipe = build_candidates()["logreg_word_char"].fit(frame().text, frame().label)
    vocab = word_vocabulary(pipe)
    assert "nzuri" in vocab
    s = text_stats(["nzuri sana asante", "ẹ kú àárọ̀ ọ̀rẹ́ mi"], vocab)
    assert s.unk_rate[0] < 0.5 < s.unk_rate[1]


def test_api_logs_without_raw_text(tmp_path, monkeypatch):
    import joblib
    from fastapi.testclient import TestClient

    from swsent import api
    pipe = build_candidates()["logreg_word"].fit(frame().text, frame().label)
    joblib.dump({"pipeline": pipe, "metrics": {"best_model": "x", "test_macro_f1": 1}},
                tmp_path / "m.joblib")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "m.joblib"))
    api.load_bundle.cache_clear()
    c = TestClient(api.app)
    c.post("/predict", json={"text": "huduma nzuri sana asante"})
    log = read_log()
    assert len(log) == 1 and "text" not in log.columns and log.n_words[0] == 4
    assert "http_requests_total" in c.get("/metrics").text
    api.load_bundle.cache_clear()


def test_quality_gate(tmp_path):
    (tmp_path / "m.json").write_text(json.dumps({"test_macro_f1": 0.3}))
    cfg = tmp_path / "g.yaml"
    cfg.write_text(yaml.safe_dump({"gates": [{"description": "f1", "file": str(tmp_path / "m.json"),
                                              "metric": "test_macro_f1", "op": ">=",
                                              "threshold": 0.45}]}))
    assert quality_gate.check(cfg)[0]["passed"] is False
