"""Production monitoring for a text model.

Raw text can't be compared directly, so each request is summarised by signals that move when
the input distribution moves:

* `n_words`: message length
* `unk_rate`: share of words the model never saw in training (new slang, a new language,
  a new topic)
* `confidence` and the predicted `label` mix: how the model reacts

    make monitor   # logged traffic vs models/reference_text_stats.csv → reports/drift_report.*
Exit code 2 when major drift is found.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .drift import drift_report, read_log, save_report
from .preprocess import normalize

NUMERIC = ["n_words", "unk_rate", "confidence"]
CATEGORICAL = ["label"]


def word_vocabulary(pipe) -> set[str]:
    """Unigram vocabulary of the first word-level TF-IDF inside a (possibly tuned) pipeline."""
    est = getattr(pipe, "best_estimator_", pipe)
    stack = [est]
    while stack:
        obj = stack.pop()
        if isinstance(obj, TfidfVectorizer) and obj.analyzer == "word":
            return {t for t in obj.vocabulary_ if " " not in t}
        for attr in ("steps", "transformer_list"):
            stack.extend(step for _, step in getattr(obj, attr, []))
    return set()


def text_stats(texts: list[str], vocab: set[str]) -> pd.DataFrame:
    toks = [normalize(t).split() for t in texts]
    return pd.DataFrame({
        "n_words": [len(t) for t in toks],
        "unk_rate": [np.mean([w not in vocab for w in t]) if t else 1.0 for t in toks],
    })


def main() -> None:
    ref = pd.read_csv(Path("models/reference_text_stats.csv"))
    cur = read_log()
    if cur.empty:
        print("No logged predictions yet (logs/predictions.jsonl). Send traffic to the API first.")
        sys.exit(0)
    rep = drift_report(ref, cur, NUMERIC, CATEGORICAL)
    summary = save_report(
        rep, len(ref), len(cur), "Sentiment API: input & prediction drift",
        extra={"label_mix_reference": ref.label.value_counts(normalize=True).round(3).to_dict(),
               "label_mix_current": cur.label.value_counts(normalize=True).round(3).to_dict(),
               "unk_rate_reference": round(float(ref.unk_rate.mean()), 4),
               "unk_rate_current": round(float(cur.unk_rate.mean()), 4)})
    print(rep.round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "features"}, indent=2))
    sys.exit(2 if summary["overall_status"] == "drift" else 0)


if __name__ == "__main__":
    main()
