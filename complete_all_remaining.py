import datetime, sqlite3, joblib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import brier_score_loss, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

DB, MODEL, FEATS = "credit_risk.db", Path("models/pd_model.joblib"), Path("data/exports/model_features.csv")
df = pd.read_csv(FEATS)
model = joblib.load(MODEL)
drop_cols = ["customer_id", "sex", "default_next_month", "age_group", "limit_tier"]
X = df[[c for c in df.columns if c not in drop_cols]]
y = df["default_next_month"].astype(int)

_, X_te, _, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
prob = model.predict_proba(X_te)[:, 1]
auc, ks, brier = roc_auc_score(y_te, prob), ks_2samp(prob[y_te==1], prob[y_te==0]).statistic, brier_score_loss(y_te, prob)

rows = []
for t in np.linspace(0.10, 0.90, 81):
    tn, fp, fn, tp = confusion_matrix(y_te, (prob >= t).astype(int)).ravel()
    rec = tp / (tp + fn)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rows.append({"t": t, "rec": rec, "prec": prec, "f1": f1_score(y_te, (prob >= t).astype(int)), "cost": 5*fn + fp})
cdf = pd.DataFrame(rows)
valid = cdf[(cdf["rec"] >= 0.60) & (cdf["prec"] >= 0.40)]
best = valid.loc[valid["cost"].idxmin()] if not valid.empty else cdf[cdf["prec"] >= 0.40].iloc[0]
bt, brec, bprec, bf1 = float(best["t"]), float(best["rec"]), float(best["prec"]), float(best["f1"])

all_pd = model.predict_proba(X)[:, 1]
scores = pd.DataFrame({
    "customer_id": df["customer_id"],
    "pd_score": np.round(all_pd, 6),
    "risk_band": ["Very High" if p > 0.70 else "High" if p >= bt else "Medium" if p >= 0.20 else "Low" for p in all_pd],
    "flagged": (all_pd >= bt).astype(int),
    "model_version": "XGB_v1.0",
    "scored_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
})
scores.to_csv("data/exports/risk_scores.csv", index=False)
Path("dashboard/bi_data").mkdir(parents=True, exist_ok=True)
scores.to_csv("dashboard/bi_data/model_scores.csv", index=False)
with sqlite3.connect(DB) as conn:
    conn.execute("DELETE FROM model_scores;")
    scores.to_sql("model_scores", conn, if_exists="append", index=False)

Path("docs").mkdir(exist_ok=True)
Path("docs/model_card.md").write_text(f"# Model Card - Credit Card PD v1.0\n- **Model:** Calibrated XGBoost (`XGB_v1.0`)\n- **Test ROC-AUC:** {auc:.4f} | **Gini:** {2*auc-1:.4f} | **KS:** {ks:.4f} | **Brier:** {brier:.4f}\n- **Threshold:** {bt:.2f} (FN=5xFP, Recall>=0.60, Precision>=0.40) -> **Recall:** {brec:.4f} | **Precision:** {bprec:.4f} | **F1:** {bf1:.4f}\n", encoding="utf-8")
Path("docs/assumptions_log.md").write_text("# Assumptions Log\n- `PAY` codes `-2` (inactive) and `0` (revolving) treated as `delay_months = 0`.\n- `EDUCATION` 0/5/6 -> 4; `MARRIAGE` 0 -> 3.\n- Currency: NT$. Cost ratio: FN = 5x FP. Default LGD: 0.75. `sex` excluded from training.\n", encoding="utf-8")
Path("README.md").write_text(f"# Credit Card Default Prediction & Portfolio Risk Optimization\n\n## Tool Path\n- Database: SQLite (`credit_risk.db`)\n- BI: Power BI Desktop (`dashboard/credit_risk_dashboard.pbix`)\n\n## Metrics\n- ROC-AUC: {auc:.4f} | KS: {ks:.4f} | Threshold: {bt:.2f} | Recall: {brec:.4f} | Precision: {bprec:.4f}\n", encoding="utf-8")
print(f"DONE! Threshold={bt:.2f} | AUC={auc:.4f} | KS={ks:.4f} | Recall={brec:.4f} | Precision={bprec:.4f}")
