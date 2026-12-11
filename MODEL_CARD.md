# Model Card: Swahili Tweet Sentiment Classifier

| | |
|---|---|
| **Model** | Logistic regression on word 1–2-gram + character 2–5-gram TF-IDF, C tuned by inner CV (C = 0.25), balanced class weights |
| **Version** | Registered in MLflow as `swahili-sentiment-swa` |
| **Owner** | Calvin Gacheru |
| **Code** | `src/swsent/` · `dvc.yaml` · `mlops/quality_gates.yaml` |

## Intended use
- **Primary use:** aggregate sentiment monitoring of Swahili, Sheng and code-mixed social-media posts (brand tracking, public-service feedback), with low-confidence items routed to people.
- **Out of scope:** judging individuals, moderation decisions without human review, and languages other than Swahili.

## Training data
AfriSenti (SemEval-2023 Task 12) Swahili: 2,263 train + dev tweets (59% neutral, 30% positive, 11% negative). Evaluated once on the official 748-tweet test set.

## Evaluation (test)
| Metric | Value |
|---|---|
| Macro-F1 | 0.492 (majority baseline 0.248) |
| Weighted-F1 | 0.561 |
| F1 by class | negative 0.37 · neutral 0.65 · positive 0.46 |
| Accuracy at confidence > 0.65 | 83% |

## Limitations and risks
- Small training set. Labels mix opinion with event polarity.
- Polite customer-care language is often mistaken for positive sentiment, and sarcasm isn't handled.
- Accuracy (0.556) is slightly below the majority class (0.594), by design, to favour minority-class recall.

## Monitoring and privacy
The API **never logs raw text**. It logs only word count, unknown-word rate, predicted label and confidence. On unseen Swahili tweets these stay stable. Sending real Hausa tweets raises the unknown-word rate from 0.29 to 0.83 (PSI 6.6) and is flagged as drift.
