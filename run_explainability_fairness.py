from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
MODEL_PATH = Path("models/pd_model.joblib")
FEATURES_PATH = Path("data/exports/model_features.csv")
SCORES_PATH = Path("data/exports/risk_scores.csv")
EVIDENCE_DIR = Path("docs/evidence")
EXPORT_DIR = Path("data/exports")
DOCS_DIR = Path("docs")

def render_fairness_png(df: pd.DataFrame, title: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(11.5, max(3.2, 0.48 * (len(df) + 2))))
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left", pad=12)
    table = ax.table(cellText=df.values, colLabels=df.columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.45)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1f4e78")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 1:
            cell.set_facecolor("#f2f4f8")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

def plot_local_waterfall(ax, shap_vals, feat_vals, feat_names, base_val, title, top_n=10):
    """Draws a clean horizontal local SHAP contribution bar chart on a given matplotlib axis."""
    order = np.argsort(np.abs(shap_vals))[-top_n:]
    vals = shap_vals[order]
    names = [f"{feat_names[i].replace('num__', '').replace('cat__', '')} = {feat_vals[i]:.2f}" for i in order]
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in vals]

    ax.barh(range(top_n), vals, color=colors, edgecolor="none", height=0.65)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(names, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("SHAP Impact on Log-Odds (Red = Higher Risk, Blue = Lower Risk)", fontsize=8)
    for i, v in enumerate(vals):
        ax.text(v + (0.015 if v >= 0 else -0.015), i, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=7.5)

def main():
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load model, features, and scored predictions
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(FEATURES_PATH)
    scores_df = pd.read_csv(SCORES_PATH)

    drop_cols = ["customer_id", "sex", "default_next_month", "age_group", "limit_tier"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].copy()
    y = df["default_next_month"].astype(int).copy()

    # Reproduce exact held-out test split from run_week3_ml.py
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, df.index, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Unwrap the inner Pipeline if the saved model is wrapped in CalibratedClassifierCV
    inner_pipe = (
        model.calibrated_classifiers_[0].estimator
        if hasattr(model, "calibrated_classifiers_")
        else model
    )
    pre = inner_pipe.named_steps["pre"]
    clf = inner_pipe.named_steps["clf"]
    feature_names = pre.get_feature_names_out()
    X_te_trans = pre.transform(X_te)

    # 2. Compute SHAP values on test sample
    explainer = shap.TreeExplainer(clf)
    rng = np.random.RandomState(RANDOM_STATE)
    sample_pos = rng.choice(len(X_te_trans), size=min(1000, len(X_te_trans)), replace=False)
    shap_values_sample = explainer.shap_values(X_te_trans[sample_pos])
    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = float(base_val[0])

    # Identify 1 flagged (high-risk) and 1 non-flagged (low-risk) customer in test set
    test_meta = df.loc[idx_te, ["customer_id", "sex", "age_group", "default_next_month"]].copy()
    test_meta = test_meta.merge(scores_df[["customer_id", "pd_score", "flagged", "risk_band"]], on="customer_id", how="left")
    test_meta["pos"] = np.arange(len(test_meta))

    flagged_cust = test_meta[test_meta["flagged"] == 1].sort_values("pd_score", ascending=False).iloc[0]
    safe_cust = test_meta[test_meta["flagged"] == 0].sort_values("pd_score", ascending=True).iloc[0]

    local_shap_flagged = explainer.shap_values(X_te_trans[int(flagged_cust["pos"]):int(flagged_cust["pos"]) + 1])[0]
    local_shap_safe = explainer.shap_values(X_te_trans[int(safe_cust["pos"]):int(safe_cust["pos"]) + 1])[0]

    # 3. Generate combined w3_shap.png (Global Summary + 2 Local Explanations)
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.38, wspace=0.35)

    # Top panel: Global SHAP Summary (mean |SHAP| bar plot for crisp multi-panel rendering)
    ax_global = fig.add_subplot(gs[0, :])
    mean_abs_shap = np.abs(shap_values_sample).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[-15:]
    clean_names = [feature_names[i].replace("num__", "").replace("cat__", "") for i in top_idx]
    ax_global.barh(range(len(top_idx)), mean_abs_shap[top_idx], color="#1f4e78")
    ax_global.set_yticks(range(len(top_idx)))
    ax_global.set_yticklabels(clean_names, fontsize=9)
    ax_global.set_title("Global SHAP Feature Importance (Top 15 Risk Drivers — Held-Out Test Sample)", fontsize=12, fontweight="bold")
    ax_global.set_xlabel("Mean |SHAP Value| (Average Impact on Default Log-Odds)", fontsize=9.5)

    # Bottom-left: Local explanation for Flagged (High-Risk) customer
    ax_flag = fig.add_subplot(gs[1, 0])
    plot_local_waterfall(
        ax_flag,
        local_shap_flagged,
        X_te_trans[int(flagged_cust["pos"])],
        feature_names,
        base_val,
        f"Local SHAP: FLAGGED Customer #{int(flagged_cust['customer_id'])} (PD={flagged_cust['pd_score']:.1%}, Actual={int(flagged_cust['default_next_month'])})"
    )

    # Bottom-right: Local explanation for Non-Flagged (Low-Risk) customer
    ax_safe = fig.add_subplot(gs[1, 1])
    plot_local_waterfall(
        ax_safe,
        local_shap_safe,
        X_te_trans[int(safe_cust["pos"])],
        feature_names,
        base_val,
        f"Local SHAP: NON-FLAGGED Customer #{int(safe_cust['customer_id'])} (PD={safe_cust['pd_score']:.1%}, Actual={int(safe_cust['default_next_month'])})"
    )

    fig.suptitle("Week 3 Evidence: Model Explainability — Global & 2 Local SHAP Explanations", fontsize=14, fontweight="bold", y=0.98)
    plt.savefig(EVIDENCE_DIR / "w3_shap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. Fairness Audit by SEX (excluded from training) & age_group
    test_meta["sex_label"] = test_meta["sex"].map({1: "Male (1)", 2: "Female (2)"})
    fair_rows = []
    for col, label in [("sex_label", "SEX"), ("age_group", "AGE_GROUP")]:
        for grp_val, sub in test_meta.groupby(col):
            tn, fp, fn, tp = confusion_matrix(sub["default_next_month"], sub["flagged"], labels=[0, 1]).ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            fair_rows.append({
                "Attribute": label,
                "Group": str(grp_val),
                "Customers": len(sub),
                "Actual_Default_%": f"{sub['default_next_month'].mean() * 100:.1f}%",
                "Flag_Rate_%": f"{sub['flagged'].mean() * 100:.1f}%",
                "Recall_%": f"{recall_score(sub['default_next_month'], sub['flagged'], zero_division=0) * 100:.1f}%",
                "Precision_%": f"{precision_score(sub['default_next_month'], sub['flagged'], zero_division=0) * 100:.1f}%",
                "FPR_%": f"{fpr * 100:.1f}%",
            })

    fair_df = pd.DataFrame(fair_rows)
    fair_df.to_csv(EXPORT_DIR / "fairness_audit.csv", index=False)
    render_fairness_png(
        fair_df,
        "Week 3 Evidence: Fairness Audit by SEX (Excluded from Features) & Age Group (Test Set)",
        EVIDENCE_DIR / "w3_fairness.png",
    )

    # Compute Equal Opportunity gap (max Recall difference)
    sex_recalls = fair_df[fair_df["Attribute"] == "SEX"]["Recall_%"].str.rstrip("%").astype(float)
    age_recalls = fair_df[fair_df["Attribute"] == "AGE_GROUP"]["Recall_%"].str.rstrip("%").astype(float)
    sex_gap = sex_recalls.max() - sex_recalls.min()
    age_gap = age_recalls.max() - age_recalls.min()

    # 5. Write summary markdown for Model Card
    top5_global = [feature_names[i].replace("num__", "").replace("cat__", "") for i in top_idx[::-1][:5]]
    summary_md = f"""# Explainability & Responsible AI Summary

## Top 5 Global SHAP Risk Drivers
1. `{top5_global[0]}`
2. `{top5_global[1]}`
3. `{top5_global[2]}`
4. `{top5_global[3]}`
5. `{top5_global[4]}`

## Individual Customer SHAP Explanations (`docs/evidence/w3_shap.png`)
- **Flagged High-Risk Customer:** `customer_id = {int(flagged_cust['customer_id'])}` | Predicted PD = `{flagged_cust['pd_score']:.1%}` | Risk Band = `{flagged_cust['risk_band']}` | Actual Outcome = `{int(flagged_cust['default_next_month'])}`
- **Non-Flagged Low-Risk Customer:** `customer_id = {int(safe_cust['customer_id'])}` | Predicted PD = `{safe_cust['pd_score']:.1%}` | Risk Band = `{safe_cust['risk_band']}` | Actual Outcome = `{int(safe_cust['default_next_month'])}`

## Fairness Audit (`SEX` Excluded from Training Features)
{fair_df.to_markdown(index=False)}

- **SEX Recall Gap (Equal Opportunity):** `{sex_gap:.1f} percentage points`
- **Age Group Recall Gap (Equal Opportunity):** `{age_gap:.1f} percentage points`
- **Note:** `sex` was strictly excluded from the training feature matrix (`drop_cols`). Any remaining gap reflects indirect correlation with payment/limit features and should be monitored before real-world deployment.
"""
    (DOCS_DIR / "explainability_fairness_summary.md").write_text(summary_md, encoding="utf-8")

    print("\nDONE! Generated:")
    print(" - docs/evidence/w3_shap.png (Global + 2 Local SHAP explanations)")
    print(" - docs/evidence/w3_fairness.png (Fairness audit table)")
    print(" - data/exports/fairness_audit.csv")
    print(" - docs/explainability_fairness_summary.md")

if __name__ == "__main__":
    main()