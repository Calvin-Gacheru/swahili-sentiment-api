# Swahili Sentiment Analysis: From Raw Tweets to a Production API

![CI](https://github.com/Calvin-Gacheru/swahili-sentiment-api/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Data](https://img.shields.io/badge/data-AfriSenti%203%2C011%20tweets-orange)

End-to-end sentiment analysis for **Swahili, Sheng and code-mixed tweets**. It covers real data, text normalisation built for East African social media, rigorous model comparison, honest evaluation and error analysis, and a containerised REST API with a web demo.

> **Full analysis with outputs and interpretation:** [`notebooks/swahili_sentiment_analysis.ipynb`](notebooks/swahili_sentiment_analysis.ipynb)

---

## Table of contents
1. [Problem](#1-problem)
2. [Key results](#2-key-results)
3. [Data science lifecycle](#3-data-science-lifecycle)
4. [Data](#4-data)
5. [Methodology](#5-methodology)
6. [Results and interpretation](#6-results-and-interpretation)
7. [Deployment: API and web demo](#7-deployment-api-and-web-demo)
8. [MLOps](#8-mlops)
9. [Reproducing the project](#9-reproducing-the-project)
10. [Project structure](#10-project-structure)
11. [Testing and CI](#11-testing-and-ci)
12. [Limitations and future work](#12-limitations-and-future-work)
13. [References](#13-references)

---

## 1. Problem
Brands, media houses and public agencies in East Africa monitor social media in **Swahili**, yet most sentiment tools only work for English. They fail on text like *"cjawahi kuona huduma mbovu hivi"* ("I've never seen such poor service"), which mixes SMS spelling, Swahili's prefix-built words and borrowed English. The goal is a classifier that:
- works on real, noisy Swahili tweets;
- reports its accuracy honestly, **especially on the minority negative class** that businesses care about most;
- is fast, explainable and deployable on a CPU.

## 2. Key results
| Metric (held-out test, 748 tweets) | Value |
|---|---|
| Macro-F1 (selection metric) | **0.492** (majority baseline: 0.248) |
| Weighted-F1 | 0.561 |
| Negative-class recall | 42.5% (34 of 80 complaints found) |
| Accuracy on the most confident predictions (>0.65) | 83% |
| Training time / inference | ~30 s on a laptop CPU / milliseconds per tweet |

## 3. Data science lifecycle
Every stage of the lifecycle is implemented, tested and documented:

| # | Stage | What was done | Where |
|---|---|---|---|
| 1 | **Problem framing** | Sentiment for noisy Swahili social media; macro-F1 chosen because complaints are the minority class | README §1 |
| 2 | **Data acquisition** | AfriSenti official splits downloaded at run time (any of 14 languages) | `data.py` |
| 3 | **Validation & cleaning** | pandera schema (labels, text length, split sizes, class presence); tweet normalisation | `validate.py`, `preprocess.py` |
| 4 | **Exploratory analysis** | Class balance, length, vocabulary overlap, leakage check (no train/test overlap) | notebook §1–2 |
| 5 | **Feature engineering** | Word 1–2-grams + character 2–5-grams with sublinear TF-IDF | `model.py` |
| 6 | **Modelling** | 6 candidates, 5-fold stratified CV, inner-CV tuning of C | `train.py` |
| 7 | **Evaluation** | Single held-out test pass; per-class report; confidence vs accuracy | notebook §5 |
| 8 | **Interpretation** | Error analysis of confident mistakes; strongest n-grams per class | notebook §6–7 |
| 9 | **Deployment** | FastAPI + web demo, Docker image published to GHCR | `api.py`, `release.yml` |
| 10 | **Monitoring** | Privacy-preserving request logging, PSI drift report, Prometheus metrics | `monitoring.py` |

## 4. Data
| | |
|---|---|
| **Dataset** | AfriSenti (SemEval-2023 Task 12), Swahili subset |
| **Size** | 3,011 tweets: train 1,810 · dev 453 · test 748 (official splits) |
| **Labels** | negative 10.6% · neutral 59.2% · positive 30.2% (the same in every split) |
| **Quality** | No overlap between train and test; 8 duplicate texts in train |
| **Source** | [afrisenti-semeval/afrisent-semeval-2023](https://github.com/afrisenti-semeval/afrisent-semeval-2023). The pipeline downloads the data and doesn't store it in this repo. |

The pipeline works for **any AfriSenti language**: `make all SENT_LANG=hau` (Hausa), `yor`, `kin`, `amh`, `pcm`…

## 5. Methodology
```
AfriSenti ─► data.py ─► preprocess.py ─► 6 candidate pipelines ─► 5-fold stratified CV (macro-F1)
                                                                        │
     reports/ ◄── test evaluation + error analysis ◄── refit best on train+dev
                                                                        │
                                                     models/*.joblib ─► FastAPI ─► Docker
```
**Text normalisation** (`preprocess.py`): mask `@users`, URLs and numbers; split hashtags; squash stretched letters (*sanaaaa → sanaa*); remove HTML leftovers (`gtgt`); expand SMS spellings (*cjui → sijui*).

**Candidate models**
| Model | Features |
|---|---|
| Majority class | baseline |
| Complement Naive Bayes | word 1–2-grams |
| Logistic regression | word 1–2-grams |
| Logistic regression | word 1–2-grams + char 2–5-grams |
| Linear SVM (calibrated) | word + char |
| **Logistic regression, tuned C** | word + char, C picked by inner 3-fold CV |

All models use class-balanced weights. **Macro-F1** is the selection metric because accuracy rewards ignoring the minority negative class. The test set is used **once**, after selection.

## 6. Results and interpretation

### 6.1 Model comparison
| Model | 5-fold CV macro-F1 |
|---|---|
| Majority class | 0.248 |
| Linear SVM, word + char (calibrated) | 0.359 |
| Complement NB, word | 0.459 |
| LogReg, word | 0.463 |
| LogReg, word + char | 0.477 |
| **LogReg, word + char, tuned (C = 0.25)** | **0.497** |

![Model comparison](reports/model_comparison.png)

- **Character n-grams help** (+1.4 pts): they capture spelling variation and Swahili's prefix-built words.
- **Stronger regularisation helps** (+2 pts): with 1.8k tweets and about 150k features, simpler weights generalise better.
- **Calibration hurt the SVM.** Calibrating its probabilities undid the class weighting, so negative recall collapsed. Logistic regression gives good probabilities without this problem.

### 6.2 Test-set performance
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.330 | 0.425 | 0.372 | 80 |
| neutral | 0.669 | 0.628 | 0.648 | 444 |
| positive | 0.452 | 0.460 | 0.456 | 224 |
| **macro avg** | 0.484 | 0.504 | **0.492** | 748 |

![Confusion matrix](reports/confusion_matrix.png)

- The test macro-F1 (0.492) matches the CV estimate (0.497), so the evaluation is trustworthy.
- **Accuracy (0.556) is slightly below always predicting "neutral" (0.594).** This is deliberate: balanced weights trade some neutral accuracy for finding complaints and praise. A neutral-only model catches zero complaints.
- **Confidence is useful.** Accuracy rises from 48% to 62%, 72% and 83% across confidence bands. Confident predictions can be automated and uncertain ones sent to people.

### 6.3 Error analysis
1. **Politeness isn't positivity.** Most confident errors are customer-care and promotional tweets (*"Habari, Ahsante kwa kuwasiliana nasi…"*) that are labelled neutral but full of gratitude words.
2. **Label ambiguity.** Some opinionated political tweets are labelled neutral.
3. **Topic ≠ opinion.** Words for bad events (*mauaji*, killings; *amefariki*, has died) drive negative predictions even in neutral news.

### 6.4 What the model learned (strongest words per class)
| Negative | Neutral | Positive |
|---|---|---|
| mauaji, polisi, kosa, amefariki, wizi, sio | je, nini, wapi, nani, kama | asante, hongera, Mungu, sana, upendo, zawadi |

The model has learned sensible patterns: gratitude and blessings are positive, and questions are neutral. It has also picked up topic shortcuts.

## 7. Deployment: API and web demo
```bash
make serve    # demo: http://localhost:8000 · Swagger: http://localhost:8000/docs
```
```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "Mechi ya leo ilikuwa moto sana! Hongera Harambee Stars"}'
```
```json
{"text": "...", "label": "positive", "confidence": 0.4483,
 "scores": {"negative": 0.2251, "neutral": 0.3266, "positive": 0.4483}}
```
| Endpoint | Purpose |
|---|---|
| `GET /` | Web demo page |
| `GET /health` | Liveness, plus the loaded model and its test score |
| `POST /predict` | One text (1–2,000 characters, validated) |
| `POST /predict/batch` | Up to 256 texts |

**Docker:** `make all && make docker` builds a slim image with the trained model and a health check.

## 8. MLOps
The project runs like a production ML system, not just a notebook.

```
 git push ─► CI: lint ─► unit tests ─► full pipeline on real data ─► quality gates ─┐
                                        (validation → training → evaluation)        │ pass
                                        MLflow logs every run + registers model     ▼
                                                                 Release: build Docker image ─► push ghcr.io/<owner>/swahili-sentiment-api
```

| Capability | Implementation | Try it |
|---|---|---|
| **Experiment tracking & model registry** | MLflow logs parameters, metrics, plots and the model on every run, and registers `swahili-sentiment-swa` with a new version each time | `make all && make mlflow-ui` |
| **Reproducible pipeline** | DVC pipeline (`dvc.yaml`) with data, models and metrics as tracked outputs. Only changed stages re-run | `dvc repro` · `dvc metrics diff` |
| **Data validation** | pandera schemas run on every load: label set, text length 2–2,000 characters, minimum split sizes, every class present | runs automatically in `make data` |
| **Quality gates** | Versioned thresholds in `mlops/quality_gates.yaml`. CI fails, and nothing is published, if any metric regresses | `make gate` |
| **CI/CD** | `ci.yml` (lint, tests, real-data pipeline, gates) · `release.yml` retrains, re-checks the gates, then builds and pushes the serving image to GitHub Container Registry | GitHub Actions tab |
| **Serving observability** | Prometheus `/metrics` (request counts, latency histograms); every prediction is logged as summary statistics only (no raw text) | `curl localhost:8000/metrics` |
| **Drift monitoring** | `make monitor` compares logged traffic with a held-out reference: word count, **unknown-word rate**, confidence and label mix (PSI). Exit code 2 on drift | `python scripts/replay_traffic.py --fresh --lang hau && make monitor` |
| **Model card** | Intended use, data, metrics, limitations and risks | [`MODEL_CARD.md`](MODEL_CARD.md) |

**Drift monitoring, demonstrated on real data** (`scripts/replay_traffic.py`):

| Traffic replayed | Unknown-word rate | Verdict |
|---|---|---|
| 374 unseen Swahili test tweets | 0.29 → 0.31 | ✅ no drift (inputs stable; confidence at "watch", PSI 0.11, normal for a 374-tweet sample) |
| 700 real **Hausa** tweets (a language the model never saw) | 0.29 → **0.83** (PSI 6.6) | 🚨 drift: label mix and length also shift |

![Drift report](reports/drift_report.png)
*Drift report from the drift scenario above (green = stable, amber = watch, red = drift).*

## 9. Reproducing the project
```bash
git clone https://github.com/Calvin-Gacheru/swahili-sentiment-api.git
cd swahili-sentiment-api
python -m venv .venv && source .venv/bin/activate
make install        # editable install + dev tools
make all            # download → compare → train → evaluate (~30 s)
make test           # 9 unit/API tests
jupyter lab notebooks/swahili_sentiment_analysis.ipynb
```

## 10. Project structure
```
├── src/swsent/
│   ├── data.py         download + load AfriSenti (any language)
│   ├── preprocess.py   tweet normalisation
│   ├── model.py        candidate pipelines
│   ├── train.py        CV comparison, final fit, test evaluation, plots
│   ├── api.py          FastAPI service (+ /metrics, prediction logging)
│   ├── static/         web demo page
│   ├── validate.py     pandera data-validation schema
│   ├── tracking.py     MLflow experiment tracking + model registry
│   ├── drift.py        PSI drift statistics + prediction logging
│   ├── monitoring.py   production drift report (`make monitor`)
│   └── quality_gate.py CI quality gates (`make gate`)
├── scripts/replay_traffic.py   replays real held-out data through the API (monitoring demo)
├── notebooks/          executed analysis notebook
├── reports/            metrics, figures, drift report
├── mlops/quality_gates.yaml    versioned metric thresholds
├── dvc.yaml            reproducible pipeline (`dvc repro`)
├── tests/              unit, API, validation and MLOps tests
├── .github/workflows/  ci.yml (lint → tests → real-data pipeline → gates) · release.yml (image → GHCR)
├── MODEL_CARD.md · Dockerfile · Makefile · pyproject.toml
```

## 11. Testing and CI
`pytest` covers the normalisation rules, every candidate model and the API (validation, batch, health, demo page). The tests train on a few hand-written sentences so they run offline in about 2 seconds. GitHub Actions runs lint, then the tests, then the **full pipeline on the real AfriSenti data**, and uploads the reports as an artifact.

**MLOps tests** cover data validation (clean data passes, and bad categories, ranges and sizes are rejected with readable errors), PSI drift maths, prediction logging (including that raw text is never logged), the Prometheus `/metrics` endpoint and the quality-gate logic.

## 12. Limitations and future work
- **Small data:** 1.8k training tweets limit what any model can learn. **Next step:** fine-tune an Africa-centric transformer (AfroXLMR, Serengeti) on a GPU and compare it with this baseline.
- **Labels mix opinion with event polarity**, which caps achievable accuracy.
- **Sarcasm** and Sheng slang beyond the small normalisation dictionary aren't handled.
- **Brand and customer-care posts** could be detected and handled separately, which would fix the most common error type.

## 13. References
- Muhammad, S. H. et al. (2023). *AfriSenti: A Twitter Sentiment Analysis Benchmark for African Languages.* EMNLP.
- Muhammad, S. H. et al. (2023). *SemEval-2023 Task 12: Sentiment Analysis for African Languages.*

---
**Author:** Calvin Gacheru · Licence: MIT (code). AfriSenti data is subject to its own licence.
