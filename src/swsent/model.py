"""Candidate models. All are scikit-learn pipelines that take raw text."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .preprocess import normalize


def _word_tfidf(**kw) -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=normalize, ngram_range=(1, 2), min_df=2, sublinear_tf=True, **kw
    )


def _char_tfidf() -> TfidfVectorizer:
    # Character n-grams inside word boundaries handle spelling variation,
    # Sheng, and agglutinative Swahili morphology (ni-li-ku-ona ...).
    return TfidfVectorizer(
        preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5),
        min_df=2, sublinear_tf=True, max_features=150_000,
    )


def _word_char() -> FeatureUnion:
    return FeatureUnion([("word", _word_tfidf()), ("char", _char_tfidf())])


def build_candidates(seed: int = 42) -> dict:
    return {
        "majority_baseline": Pipeline([
            ("tfidf", _word_tfidf()),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "complement_nb_word": Pipeline([
            ("tfidf", _word_tfidf()),
            ("clf", ComplementNB(alpha=0.3)),
        ]),
        "logreg_word": Pipeline([
            ("tfidf", _word_tfidf()),
            ("clf", LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced",
                                       random_state=seed)),
        ]),
        "logreg_word_char": Pipeline([
            ("features", _word_char()),
            ("clf", LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced",
                                       random_state=seed)),
        ]),
        # Linear SVM + Platt-style calibration so the API can return probabilities.
        "svm_word_char": Pipeline([
            ("features", _word_char()),
            ("clf", CalibratedClassifierCV(
                LinearSVC(C=0.1, class_weight="balanced", random_state=seed), cv=3)),
        ]),
        # Same features, regularisation strength picked by an inner CV loop.
        "logreg_word_char_tuned": GridSearchCV(
            Pipeline([
                ("features", _word_char()),
                ("clf", LogisticRegression(max_iter=3000, class_weight="balanced",
                                           random_state=seed)),
            ]),
            param_grid={"clf__C": [0.25, 0.5, 1.0]},
            scoring="f1_macro", cv=3, n_jobs=1,
        ),
    }
