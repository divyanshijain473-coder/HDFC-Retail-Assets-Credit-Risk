# Explainability & Responsible AI Summary

## Top 5 Global SHAP Risk Drivers
1. `months_delayed_6m`
2. `pay_1`
3. `max_delay_6m`
4. `limit_bal`
5. `pay_amt2`

## Individual Customer SHAP Explanations (`docs/evidence/w3_shap.png`)
- **Flagged High-Risk Customer:** `customer_id = 1957` | Predicted PD = `74.2%` | Risk Band = `Very High` | Actual Outcome = `1`
- **Non-Flagged Low-Risk Customer:** `customer_id = 4766` | Predicted PD = `3.4%` | Risk Band = `Low` | Actual Outcome = `0`

## Fairness Audit (`SEX` Excluded from Training Features)
| Attribute   | Group      |   Customers | Actual_Default_%   | Flag_Rate_%   | Recall_%   | Precision_%   | FPR_%   |
|:------------|:-----------|------------:|:-------------------|:--------------|:-----------|:--------------|:--------|
| SEX         | Female (2) |        3598 | 21.3%              | 49.5%         | 79.9%      | 34.3%         | 41.3%   |
| SEX         | Male (1)   |        2402 | 23.4%              | 52.0%         | 80.6%      | 36.2%         | 43.3%   |
| AGE_GROUP   | 21-25      |         767 | 25.6%              | 65.4%         | 86.2%      | 33.7%         | 58.3%   |
| AGE_GROUP   | 26-35      |        2492 | 19.7%              | 44.5%         | 77.3%      | 34.2%         | 36.4%   |
| AGE_GROUP   | 36-45      |        1775 | 22.4%              | 49.5%         | 78.6%      | 35.5%         | 41.1%   |
| AGE_GROUP   | 46-55      |         788 | 25.1%              | 56.0%         | 82.8%      | 37.2%         | 46.9%   |
| AGE_GROUP   | 56+        |         178 | 25.8%              | 57.3%         | 87.0%      | 39.2%         | 47.0%   |

- **SEX Recall Gap (Equal Opportunity):** `0.7 percentage points`
- **Age Group Recall Gap (Equal Opportunity):** `9.7 percentage points`
- **Note:** `sex` was strictly excluded from the training feature matrix (`drop_cols`). Any remaining gap reflects indirect correlation with payment/limit features and should be monitored before real-world deployment.
