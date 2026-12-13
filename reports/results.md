# Results of the final evaluation

Model: LR-L2 + sigmoid (nb2-LR-L2-sigmoid-a0a9c6c396eb); sha256 of the model file a0a9c6c396ebbd1c643e208cbf878ead9a403740bb8d6d5bd78873fb12ea63cb.
The sealed test set was opened 1 time. Everything in this file is derived from results.json.

## Data
7,613 raw rows; 6,796 after de-duplication; 5,436 for training (2,205 disasters) and 1,360 sealed for the test (552 disasters).

## Threshold
0.42 (objective: F1); uncertain band 0.1067 to 0.7367.

## Test metrics (95% paired cluster-bootstrap interval)
| metric | estimate | 95% low | 95% high |
|---|---|---|---|
| Brier | 0.1468 | 0.1354 | 0.1585 |
| Cohen kappa | 0.5420 | 0.4905 | 0.5947 |
| ECE (10 bins) | 0.0408 | 0.0291 | 0.0653 |
| F1 | 0.7347 | 0.7030 | 0.7678 |
| F2 | 0.7512 | 0.7200 | 0.7845 |
| MCC | 0.5431 | 0.4926 | 0.5955 |
| PR-AUC | 0.8365 | 0.8103 | 0.8645 |
| ROC-AUC | 0.8534 | 0.8324 | 0.8747 |
| accuracy | 0.7765 | 0.7496 | 0.8021 |
| accuracy on automatic labels | 0.8958 | 0.8714 | 0.9199 |
| coverage of automatic labels | 0.4588 | 0.4295 | 0.4885 |
| false-positive rate | 0.2141 | 0.1777 | 0.2550 |
| log-loss | 0.4566 | 0.4250 | 0.4871 |
| precision | 0.7088 | 0.6614 | 0.7552 |
| recall | 0.7627 | 0.7271 | 0.7997 |
| specificity | 0.7859 | 0.7450 | 0.8223 |

## Confusion matrix (counts)
| | predicted not a disaster | predicted disaster |
|---|---|---|
| true not a disaster | 635 | 173 |
| true disaster | 131 | 421 |

## Baselines
| model | threshold | F1 | precision | recall | accuracy | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|---|---|
| final model | 0.4200 | 0.7347 | 0.7088 | 0.7627 | 0.7765 | 0.8365 | 0.8534 |
| Dummy most_frequent | 0.0500 | 0.0000 |  | 0.0000 | 0.5941 | 0.4059 | 0.5000 |
| Dummy stratified | 0.0500 | 0.3978 | 0.3953 | 0.4004 | 0.5081 | 0.4017 | 0.4910 |
| Keyword lookup | 0.3000 | 0.6756 | 0.5751 | 0.8188 | 0.6809 | 0.6970 | 0.7818 |
| Meta-features LR | 0.3800 | 0.6281 | 0.5585 | 0.7174 | 0.6551 | 0.5806 | 0.6968 |
| SGD-log tuned [A] | 0.4200 | 0.7373 | 0.7250 | 0.7500 | 0.7831 | 0.8396 | 0.8566 |
| MultinomialNB tuned [B] | 0.2700 | 0.7270 | 0.6871 | 0.7717 | 0.7647 | 0.8331 | 0.8485 |

## Generalisation gaps
| gap | estimate | 95% low | 95% high | locked limit | status |
|---|---|---|---|---|---|
| PR-AUC: training minus cross-validation (AC-08) | 0.0742 | 0.0678 | 0.0800 | 0.1000 | met |
| PR-AUC: cross-validation minus test (AC-08) | 0.0019 | -0.0291 | 0.0327 | 0.0400 | met |
| F1: cross-validation minus test (AC-08) | 0.0075 | -0.0306 | 0.0439 | 0.0400 | met |

## Robustness (drop in F1)
| perturbation | F1 drop | 95% low | 95% high | locked limit | status |
|---|---|---|---|---|---|
| URLs removed | -0.0038 | -0.0142 | 0.0068 | 0.0200 | met |
| hashtags removed | 0.0024 | -0.0035 | 0.0085 | 0.0200 | met |
| mentions removed | -0.0011 | -0.0067 | 0.0039 | 0.0200 | met |
| 10% of words with a typo | 0.0051 | -0.0033 | 0.0142 | 0.0200 | met |
| keyword removed (test time only) | 0.0511 | 0.0274 | 0.0755 | 0.0700 | met |
| 5% of words with a typo | -0.0011 | -0.0072 | 0.0053 |  | not in AC-09 |
| 20% of words with a typo | -0.0056 | -0.0186 | 0.0074 |  | not in AC-09 |
| all lower case | 0.0000 | 0.0000 | 0.0000 |  | not in AC-09 |
| ALL UPPER CASE | 0.0000 | 0.0000 | 0.0000 |  | not in AC-09 |
| URLs, hashtags and mentions all removed | -0.0026 | -0.0151 | 0.0098 |  | not in AC-09 |
| a smiling emoji appended | 0.0000 | 0.0000 | 0.0000 |  | not in AC-09 |
| a fire emoji appended | 0.0000 | 0.0000 | 0.0000 |  | not in AC-09 |
| slang spellings (u, ur, cuz, gonna, ...) | 0.0050 | -0.0029 | 0.0127 |  | not in AC-09 |
| truncated to the first 70% of the words | -0.0075 | -0.0261 | 0.0107 |  | not in AC-09 |
| truncated to the first 50% of the words | 0.0488 | 0.0225 | 0.0761 |  | not in AC-09 |

## Performance (one machine: Apple M2, 8 logical cores)
| statistic | estimate | 95% low | 95% high |
|---|---|---|---|
| median latency, one tweet per call (ms) | 6.9817 | 6.9371 | 7.0225 |
| p90 latency, one tweet per call (ms) | 8.7755 | 8.5555 | 9.0181 |
| p95 latency, one tweet per call (ms) | 10.3855 | 9.7057 | 11.3989 |
| p99 latency, one tweet per call (ms) | 24.0517 | 16.0640 | 32.4704 |
| maximum latency (ms) | 154.5546 |  |  |
| first call after loading (ms, median of 7 loads) | 7.4040 | 7.0139 | 9.3822 |

| batch size | median tweets/s | slowest repeat | fastest repeat |
|---|---|---|---|
| 1.0000 | 149.3999 | 143.7154 | 151.6527 |
| 32.0000 | 3406.1392 | 3340.5589 | 3428.7580 |
| 256.0000 | 8576.0499 | 8472.4667 | 8719.7024 |

## Acceptance criteria
| id | title | status | measured | limit |
|---|---|---|---|---|
| AC-01 | Data integrity | met | 42 manifest files checked, 0 problems; data hash equals the frozen hash | exact match |
| AC-02 | Data integrity (duplicates and label conflicts) | met | 0 normalised texts in both train and test; 0 normalised texts with conflicting labels; 6796 kept rows all assigned to a split | 0 and 0 |
| AC-03 | Leakage | met | 0 violations: test ids in training, split groups shared, test-set openings other than one, test-id hash mismatch | 0 violations |
| AC-04 | Reproducibility (fresh run) | pending (Section 12) | not measured in the notebook | see the acceptance table of Section 1 |
| AC-05 | Reproducibility (same seed) | pending (Section 12) | not measured in the notebook | see the acceptance table of Section 1 |
| AC-06 | Modelling (beats the baselines) | met | largest FDR-adjusted McNemar p against the four baselines 3.0e-11 | p below 0.05 after FDR |
| AC-07 | Performance | met | F1 0.7347 (limit 0.71); precision 0.7088 (limit 0.69); recall 0.7627 (limit 0.71); coverage of automatic labels 0.4588 (limit 0.41); accuracy on automatic labels 0.8958 (limit 0.87) | limits locked at Gate 9 |
| AC-08 | Generalisation | met | PR-AUC: training minus cross-validation 0.0742 (limit 0.1); PR-AUC: cross-validation minus test 0.0019 (limit 0.04); F1: cross-validation minus test 0.0075 (limit 0.04) | limits locked at Gate 9 |
| AC-09 | Robustness | met | largest F1 drop under the four perturbations 0.0051 (limit 0.02); keyword removed 0.0511 (limit 0.07); unseen-keyword F1 0.6997 (limit 0.67) | limits locked at Gate 9 |
| AC-10 | Scalability | met | p95 10.39 ms; throughput 149 tweets/s or more | p95 at most 50 ms; at least 100 tweets/s |
| AC-11 | Testing | pending (Section 12) | not measured in the notebook | see the acceptance table of Section 1 |
| AC-12 | Serialisation | pending (Section 12) | not measured in the notebook | see the acceptance table of Section 1 |
| AC-13 | Deployment | pending (Section 12) | not measured in the notebook | see the acceptance table of Section 1 |
| AC-14 | Security | pending (Section 12) | not measured in the notebook | see the acceptance table of Section 1 |
| AC-15 | Documentation | pending (Section 12) | not measured in the notebook | see the acceptance table of Section 1 |
| AC-16 | Consistency | pending (Section 12) | not measured in the notebook | see the acceptance table of Section 1 |
| AC-17 | Traceability | pending (Section 12) | not measured in the notebook | see the acceptance table of Section 1 |
| AC-18 | Report and deck | withdrawn | no report or deck is produced | not applicable |
| AC-19 | Repository | pending (Section 12) | not measured in the notebook | see the acceptance table of Section 1 |
| AC-20 | Results file | met | results.json passed the schema, arithmetic and size checks before it was written | valid |
| AC-21 | Live deployment | pending (Section 12) | not measured in the notebook | see the acceptance table of Section 1 |
| AC-22 | Submission | pending (Section 12) | not measured in the notebook | see the acceptance table of Section 1 |
