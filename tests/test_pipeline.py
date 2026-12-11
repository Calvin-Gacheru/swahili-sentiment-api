import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from swsent import api
from swsent.model import build_candidates
from swsent.preprocess import normalize

POS = ["nzuri sana asante", "nimefurahi leo", "hongera kwa ushindi", "safi sana huduma bora",
       "napenda hii", "asanteni sana marafiki", "furaha kubwa leo", "kazi nzuri sana"]
NEG = ["mbaya sana", "nimechoka na shida hii", "umeme umekatika tena", "huduma mbovu kabisa",
       "sipendi hii", "hasira tupu leo", "wizi mtupu", "tumechoka na uongo"]
NEU = ["mkutano utafanyika kesho", "bunge litakaa saa tatu", "ripoti imetolewa leo",
       "habari za mchana", "rais atahutubia taifa", "basi linaondoka saa nne",
       "matokeo yatatangazwa", "soma zaidi hapa"]


@pytest.fixture(scope="module")
def toy() -> pd.DataFrame:
    rows = [(t, "positive") for t in POS] + [(t, "negative") for t in NEG] + \
           [(t, "neutral") for t in NEU]
    return pd.DataFrame(rows * 3, columns=["text", "label"])


def test_normalize_masks_noise():
    out = normalize("@kibet Angalia https://t.co/x SANAAAAA 2023 gtgt #Kenya")
    assert "<user>" in out and "<url>" in out and "<num>" in out
    assert "sanaa" in out and "aaaa" not in out
    assert "gtgt" not in out and "kenya" in out


def test_slang_expansion():
    assert normalize("cjui") == "sijui"


@pytest.mark.parametrize("name", ["logreg_word", "logreg_word_char", "complement_nb_word"])
def test_candidates_fit_and_predict(toy, name):
    pipe = build_candidates()[name].fit(toy.text, toy.label)
    assert set(pipe.predict(["nzuri sana", "mbaya sana"])) <= {"positive", "negative", "neutral"}
    assert pipe.score(toy.text, toy.label) > 0.8


@pytest.fixture()
def client(toy, tmp_path, monkeypatch):
    pipe = build_candidates()["logreg_word"].fit(toy.text, toy.label)
    path = tmp_path / "m.joblib"
    joblib.dump({"pipeline": pipe, "metrics": {"best_model": "logreg_word",
                                               "test_macro_f1": 1.0}}, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    api.load_bundle.cache_clear()
    yield TestClient(api.app)
    api.load_bundle.cache_clear()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict(client):
    r = client.post("/predict", json={"text": "huduma nzuri sana asante"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "positive"
    assert abs(sum(body["scores"].values()) - 1) < 1e-3


def test_batch_and_validation(client):
    r = client.post("/predict/batch", json={"texts": ["mbaya sana", "kesho saa tatu"]})
    assert len(r.json()) == 2
    assert client.post("/predict", json={"text": ""}).status_code == 422


def test_demo_page(client):
    assert "Swahili Sentiment" in client.get("/").text
