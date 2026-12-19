# Model Evaluation Report — Credit Card PD Model v1.0

## Champion Model
- **Selected Champion:** XGBoost (Class Weights)
- **Calibration:** Sigmoid (Platt Scaling) (Raw Brier: 0.1792, Calibrated Brier: 0.1349)
- **Protected Attribute Check:** `SEX` excluded from model features; retained only for fairness audit.

## Test-Set Performance (Threshold = 0.14)
| Metric | Value | PRD Minimum | Target |
| :--- | :---: | :---: | :---: |
| ROC-AUC | 0.7827 | ≥ 0.75 | ≥ 0.77 |
| Gini | 0.5655 | — | — |
| KS Statistic | 0.4293 | ≥ 0.35 | ≥ 0.40 |
| Recall (Default Class) | 0.8018 | ≥ 0.60 | ≥ 0.65 |
| Precision (Default Class) | 0.3510 | ≥ 0.40 | ≥ 0.45 |
| F1-Score | 0.4883 | — | — |

## Model Comparison Table
| Model                        |   CV ROC-AUC |   Test ROC-AUC |   Gini |     KS |   Recall@0.5 |   Precision@0.5 |   F1@0.5 |   Brier |
|:-----------------------------|-------------:|---------------:|-------:|-------:|-------------:|----------------:|---------:|--------:|
| XGBoost (Class Weights)      |       0.7886 |         0.7822 | 0.5644 | 0.4305 |       0.6292 |          0.4626 |   0.5332 |  0.1792 |
| RandomForest (Class Weights) |       0.7873 |         0.7768 | 0.5536 | 0.4275 |       0.6134 |          0.4766 |   0.5364 |  0.1767 |
| XGBoost (SMOTE)              |       0.7803 |         0.7743 | 0.5487 | 0.4184 |       0.5441 |          0.5278 |   0.5358 |  0.1646 |
| LogReg (Class Weights)       |       0.7636 |         0.75   | 0.4999 | 0.3916 |       0.5968 |          0.4373 |   0.5048 |  0.1929 |
| LogReg (SMOTE)               |       0.7623 |         0.7471 | 0.4943 | 0.3899 |       0.5938 |          0.4363 |   0.503  |  0.1933 |

## Cost-Based Threshold Selection
- **Cost Assumption:** False Negative (missed default) = `5 ×` False Positive (false alarm).
- **Optimal Threshold:** `0.14` (minimizes expected cost subject to recall ≥ 0.60).
- **Confusion Matrix at Optimal Threshold:** TN=2,706, FP=1,967, FN=263, TP=1,064.

## Fairness Audit (SEX & Age Group)
| Attribute   | Group      |   Count |   Actual Default % |   Flag Rate % |   Recall % |
|:------------|:-----------|--------:|-------------------:|--------------:|-----------:|
| SEX         | Female (2) |    3598 |              21.29 |         49.53 |      79.9  |
| SEX         | Male (1)   |    2402 |              23.36 |         52    |      80.57 |
| Age Group   | 21-25      |     767 |              25.55 |         65.45 |      86.22 |
| Age Group   | 26-35      |    2492 |              19.66 |         44.46 |      77.35 |
| Age Group   | 36-45      |    1775 |              22.37 |         49.46 |      78.59 |
| Age Group   | 46-55      |     788 |              25.13 |         55.96 |      82.83 |
| Age Group   | 56+        |     178 |              25.84 |         57.3  |      86.96 |
