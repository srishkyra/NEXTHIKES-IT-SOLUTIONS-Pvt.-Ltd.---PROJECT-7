# Model card: disaster tweet classifier

## Model details

- **Name and version:** `nb2-LR-L2-sigmoid-1fe17ea1a1ee`; model hash `1fe17ea1a1ee` (full: `1fe17ea1a1eec816d7844727b78388e2ce7df9e144b9e78fcd4f3de536ee68fd`).
- **Model file:** `models/serving/tweetclf-nb2-LR-L2-sigmoid-1fe17ea1a1ee.joblib`, SHA-256 `c2ae32936e16176e7d44838c5702bc99548938e45bf5f4646cf9d2a25071c62f`; the service refuses any other file.
- **Input:** the tweet text only (no keyword, location or metadata).
- **Features:** word TF-IDF (unigrams) and character 2- to 5-gram TF-IDF, 10000 features kept.
- **Classifier:** logistic regression with L2 penalty (C = 1.0), sigmoid, three internal fits averaged.
- **Libraries:** python 3.13.18, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0; Python 3.13.
- **Author:** Srishti Sharma, for NextHikes IT Solutions (Project 7), December 2026.

## Intended use

- Triage of English-language tweets for disaster-response teams and newsrooms: flag tweets that likely report a real disaster.
- Confident predictions can be acted on automatically; tweets in the uncertainty band go to a person.

## Out of scope

- Languages other than English; non-tweet text such as news articles; emergency decisions without human review.
- Deciding whether a disaster is current, where it is, or how severe it is.

## Training and evaluation data

- 7,613 hand-labelled tweets (3,271 disaster (43.0%) and 4,342 not a disaster); see [DATA_STATEMENT.md](DATA_STATEMENT.md).
- The test set of 1,360 tweets was sealed in notebook 1 and opened once, in notebook 2 (Section 11). Model choice used 15 grouped cross-validation splits that keep near-duplicate tweets and keyword families together.

## Performance

|  | Predicted: not a disaster | Predicted: disaster |
|---|---|---|
| **Actual: not a disaster** | TN 635 | FP 173 |
| **Actual: disaster** | FN 131 | TP 421 |

| Measure | Value | Source |
|---|---|---|
| Accuracy | 0.776 (95% CI 0.750 to 0.802) | results.json (test set) |
| Precision, disaster class | 0.709 (95% CI 0.661 to 0.755) | results.json (test set) |
| Recall, disaster class | 0.763 (95% CI 0.727 to 0.800) | results.json (test set) |
| F1, disaster class | 0.735 (95% CI 0.703 to 0.768) | results.json (test set) |
| Specificity (ordinary tweets kept as ordinary) | 0.786 | results.json (test set) |
| False alarms | 173 of 808 ordinary tweets (21.4%) | confusion matrix |
| Missed disasters | 131 of 552 disaster tweets (23.7%) | confusion matrix |
| Test tweets in the uncertainty band (0.107 to 0.737) | 54.1% | test predictions |
| Accuracy outside the band (automatic decisions) | 0.896 | test predictions |
| Accuracy inside the band (sent to a person) | 0.675 | test predictions |
| Errors that fall inside the band | 239 of 304 (78.6%) | test predictions |
| PR-AUC over 15 grouped splits | 0.841 (0.826 to 0.856) | notebook 2, Findings 10.9 |
| PR-AUC on keyword families never seen in training | 0.794 (best network 0.773) | notebook 2, Findings 10.9 |
| Latency under load, p95 | 188 ms at 80 requests/s, no errors | 12.7 container report |

Test metrics with bootstrap intervals:

| Metric (test set) | Estimate (95% interval) |
|---|---|
| Brier | 0.147 |
| Cohen kappa | 0.542 |
| ECE (10 bins) | 0.041 |
| F1 | 0.735 |
| F2 | 0.751 |
| MCC | 0.543 |
| PR-AUC | 0.837 |
| ROC-AUC | 0.853 |
| accuracy | 0.776 |
| accuracy on automatic labels | 0.896 |
| coverage of automatic labels | 0.459 |
| false-positive rate | 0.214 |
| log-loss | 0.457 |
| precision | 0.709 |
| recall | 0.763 |
| specificity | 0.786 |

## Decision rule and trade-offs

- The threshold 0.42 was fixed on validation data before the test set was opened.
- Probabilities between 0.107 and 0.737 are flagged as unsure; on the test set, automatic decisions are correct 0.896 of the time and the unsure ones 0.675.
- Lowering the threshold catches more real disasters at the cost of more false alarms. Users who must not miss events should lower it; users who must avoid false alarms should keep or raise it, re-checked on validation data.

## Ethical considerations

- **False alarms** waste responders' attention; **missed disasters** delay help. The uncertainty band keeps a person in the loop where the model is least sure.
- Tweets are public but can contain names, handles and places; the service logs only text lengths and predictions, and the app stores no tweet text.
- The model reflects the topics, period and English usage of its training tweets; groups who write differently may be served worse.

## Caveats and limitations

- Data size: 7,613 labelled tweets, not the 10,000 stated in the brief.
- Label noise: hand labels are inconsistent for some near-identical tweets, which caps the accuracy any model can reach.
- Keyword shortcut: disaster words drive many predictions, so figurative uses ('on fire', 'bombed my exam') cause false alarms.
- English only: other languages are accepted without error but are not modelled.
- No time or reliable location: the model cannot tell a current event from a past or remote one.
- Pre-trained GloVe and sentence-transformer embeddings were prepared but not run; Word2Vec was trained on the project data only.
- BERTweet and DistilBERT fine-tuning is written and unit-tested but was not executed (it needs a GPU).
- Neural results agree within a stated tolerance across seeds, not bit for bit.
- The fresh-run reproduction of notebook 2 (AC-04, AC-05) is pending.
- The public app runs on Streamlit Community Cloud's free tier, which sleeps when idle.
- Drift monitoring is validated on simulated drift only; there is no live traffic or labelled production sample yet.
- Review load: 54.1% of test tweets fall in the uncertainty band and go to a person.

## Monitoring and retraining

- Run `scripts/drift_check.py` on every weekly batch; label about 200 tweets each month; retrain when an alert fires, or at least every quarter.
- A real disaster legitimately raises the share of disaster tweets, so an alert should combine input drift, prediction drift and labelled precision.
