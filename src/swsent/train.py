"""Train, compare and evaluate sentiment models.

1. Compare every candidate with stratified 5-fold CV on train (macro-F1).
2. Pick the best, refit on train + dev, and score once on the held-out test set.
3. Save the model, metrics, a confusion matrix and the most telling n-grams.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .data import LABELS, load_split
from .model import build_candidates
from .monitoring import text_stats, word_vocabulary
from .tracking import log_run

MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")


def compare(train: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rows = []
    for name, pipe in build_candidates(seed).items():
        scores = cross_val_score(pipe, train.text, train.label, cv=cv,
                                 scoring="f1_macro", n_jobs=-1)
        rows.append({"model": name, "cv_macro_f1": scores.mean(), "cv_std": scores.std()})
        print(f"{name:22s} macro-F1 {scores.mean():.3f} ± {scores.std():.3f}")
    return pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)


def top_ngrams(pipe, k: int = 15) -> dict[str, list[str]]:
    """Strongest word features per class (only for linear models on word features)."""
    if hasattr(pipe, "best_estimator_"):
        pipe = pipe.best_estimator_
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return {}
    feats = pipe.steps[0][1]
    names = feats.get_feature_names_out()
    out = {}
    for i, label in enumerate(clf.classes_):
        order = np.argsort(clf.coef_[i])[::-1]
        words = [n.split("__")[-1] for n in names[order] if not n.startswith("char__")]
        out[label] = words[:k]
    return out


def run(lang: str = "swa", seed: int = 42) -> dict:
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    train, dev, test = (load_split(s, lang) for s in ("train", "dev", "test"))
    print(f"train={len(train):,} dev={len(dev):,} test={len(test):,}")

    leaderboard = compare(train, seed)
    best_name = leaderboard.iloc[0]["model"]
    best = clone(build_candidates(seed)[best_name])

    # Sanity check on dev before touching test.
    best.fit(train.text, train.label)
    dev_f1 = f1_score(dev.label, best.predict(dev.text), average="macro")

    full = pd.concat([train, dev], ignore_index=True)
    best.fit(full.text, full.label)
    pred = best.predict(test.text)

    metrics = {
        "language": lang,
        "best_model": best_name,
        "best_params": getattr(best, "best_params_", None),
        "dev_macro_f1": round(dev_f1, 4),
        "test_macro_f1": round(f1_score(test.label, pred, average="macro"), 4),
        "test_weighted_f1": round(f1_score(test.label, pred, average="weighted"), 4),
        "test_accuracy": round(accuracy_score(test.label, pred), 4),
        "per_class": classification_report(test.label, pred, output_dict=True,
                                           zero_division=0),
        "leaderboard": leaderboard.round(4).to_dict(orient="records"),
        "label_distribution_train": train.label.value_counts().to_dict(),
    }

    joblib.dump({"pipeline": best, "metrics": metrics}, MODEL_DIR / f"sentiment_{lang}.joblib")
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(test.label, pred, labels=list(LABELS),
                                            normalize="true", values_format=".2f",
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{best_name} | test macro-F1 {metrics['test_macro_f1']:.3f}")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    lb = leaderboard.iloc[::-1]
    ax.barh(lb.model, lb.cv_macro_f1, xerr=lb.cv_std, color="#2a6f97")
    ax.set_xlabel("5-fold CV macro-F1")
    ax.set_title("Model comparison")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "model_comparison.png", dpi=150)

    ngrams = top_ngrams(best)
    if ngrams:
        (REPORT_DIR / "top_ngrams.json").write_text(json.dumps(ngrams, indent=2,
                                                               ensure_ascii=False))
    # Reference statistics for production monitoring. They must come from text the final model
    # never trained on: the even rows of the test set. The odd rows are kept for replay demos.
    vocab = word_vocabulary(best)
    ref_texts = test.text.iloc[::2]
    proba = best.predict_proba(ref_texts)
    text_stats(ref_texts.tolist(), vocab).assign(
        label=np.asarray(best.classes_)[proba.argmax(1)], confidence=proba.max(1)
    ).to_csv(MODEL_DIR / "reference_text_stats.csv", index=False)

    log_run(
        experiment=f"afrisenti-sentiment-{lang}", run_name=best_name,
        params={"language": lang, "model": best_name, "best_params": metrics["best_params"] or {},
                "cv_folds": 5, "seed": seed, "train_rows": len(train), "dev_rows": len(dev)},
        metrics={k: v for k, v in metrics.items() if k not in ("leaderboard", "best_params",
                                                               "label_distribution_train")},
        artifacts=[REPORT_DIR / "metrics.json", REPORT_DIR / "confusion_matrix.png",
                   REPORT_DIR / "model_comparison.png", REPORT_DIR / "top_ngrams.json"],
        sk_model=best, registered_name=f"swahili-sentiment-{lang}",
    )
    print(json.dumps({k: v for k, v in metrics.items()
                      if k not in ("per_class", "leaderboard")}, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", default="swa")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.lang, args.seed)


if __name__ == "__main__":
    main()
