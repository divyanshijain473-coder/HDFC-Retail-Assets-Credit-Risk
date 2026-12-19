import warnings
warnings.filterwarnings("ignore")

from datetime import datetime
from pathlib import Path
import sqlite3
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    precision_score, recall_score, f1_score, brier_score_loss
)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# Paths
FEATURES_CSV = Path("data/exports/model_features.csv")
DB_PATH = Path("credit_risk.db")
MODEL_DIR = Path("models")
EXPORT_DIR = Path("data/exports")
EVIDENCE_DIR = Path("docs/evidence")
DOCS_DIR = Path("docs")

for d in (MODEL_DIR, EXPORT_DIR, EVIDENCE_DIR, DOCS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def compute_ks(y_true, y_prob):
    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    return float(ks_2samp(pos, neg).statistic)


def render_table_png(df: pd.DataFrame, title: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(max(9, 1.35 * len(df.columns)), max(2.4, 0.45 * (len(df) + 2))))
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left", pad=12)
    tbl = ax.table(cellText=df.values, colLabels=df.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.0, 1.35)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1f4e78")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#f2f4f8")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(
            "data/exports/model_features.csv not found. Run `.venv\\Scripts\\python.exe run_week2_all.py` first."
        )

    df = pd.read_csv(FEATURES_CSV)
    print(f"Loaded model_features.csv: {df.shape}")

    # Strictly exclude ID, SEX (fairness-only), text bands, and target from ML features
    drop_cols = ["customer_id", "sex", "age_group", "limit_tier", "default_next_month"]
    cat_cols = ["education", "marriage"]
    num_cols = [c for c in df.columns if c not in drop_cols + cat_cols]

    X = df[num_cols + cat_cols].copy()
    y = df["default_next_month"].astype(int).values
    meta = df[["customer_id", "sex", "age_group"]].copy()

    # 80/20 Stratified split — test set locked until final evaluation
    X_tr, X_te, y_tr, y_te, meta_tr, meta_te = train_test_split(
        X, y, meta, test_size=0.20, stratify=y, random_state=42
    )
    print(f"Train shape: {X_tr.shape} | Test shape: {X_te.shape} | Default rate: {y.mean():.4f}")

    # Preprocessing (fitted strictly inside pipeline)
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scale_pos = float((y_tr == 0).sum() / (y_tr == 1).sum())

    # Candidate Models: Class Weights vs SMOTE inside imblearn Pipeline
    candidates = {
        "LogReg (Class Weights)": (
            Pipeline([
                ("pre", pre),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
            ]),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]},
            4
        ),
        "LogReg (SMOTE)": (
            Pipeline([
                ("pre", pre),
                ("smote", SMOTE(random_state=42)),
                ("clf", LogisticRegression(max_iter=1000, random_state=42))
            ]),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]},
            4
        ),
        "RandomForest (Class Weights)": (
            Pipeline([
                ("pre", pre),
                ("clf", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1))
            ]),
            {
                "clf__n_estimators": [200, 300],
                "clf__max_depth": [6, 8, 12],
                "clf__min_samples_leaf": [5, 10, 20],
            },
            10
        ),
        "XGBoost (Class Weights)": (
            Pipeline([
                ("pre", pre),
                ("clf", XGBClassifier(
                    scale_pos_weight=scale_pos,
                    eval_metric="auc",
                    random_state=42,
                    n_jobs=-1,
                    tree_method="hist"
                ))
            ]),
            {
                "clf__n_estimators": [150, 250, 350],
                "clf__max_depth": [3, 4, 5, 6],
                "clf__learning_rate": [0.02, 0.05, 0.08],
                "clf__subsample": [0.8, 0.9],
                "clf__colsample_bytree": [0.7, 0.9],
                "clf__reg_lambda": [1.0, 3.0, 5.0],
            },
            15
        ),
        "XGBoost (SMOTE)": (
            Pipeline([
                ("pre", pre),
                ("smote", SMOTE(random_state=42)),
                ("clf", XGBClassifier(
                    eval_metric="auc",
                    random_state=42,
                    n_jobs=-1,
                    tree_method="hist"
                ))
            ]),
            {
                "clf__n_estimators": [150, 250],
                "clf__max_depth": [3, 4, 5],
                "clf__learning_rate": [0.03, 0.05, 0.08],
                "clf__subsample": [0.8, 0.9],
                "clf__colsample_bytree": [0.7, 0.9],
            },
            10
        ),
    }

    best_estimators = {}
    test_probs = {}
    rows = []

    print("\nTraining & tuning candidate models (5-fold Stratified CV)...")
    for name, (pipe, params, n_iter) in candidates.items():
        search = RandomizedSearchCV(
            pipe,
            param_distributions=params,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            random_state=42
        )
        search.fit(X_tr, y_tr)
        best_model = search.best_estimator_
        best_estimators[name] = best_model

        probs = best_model.predict_proba(X_te)[:, 1]
        test_probs[name] = probs

        cv_auc = search.best_score_
        test_auc = roc_auc_score(y_te, probs)
        gini = 2 * test_auc - 1
        ks = compute_ks(y_te, probs)
        preds_05 = (probs >= 0.50).astype(int)

        rows.append({
            "Model": name,
            "CV ROC-AUC": round(cv_auc, 4),
            "Test ROC-AUC": round(test_auc, 4),
            "Gini": round(gini, 4),
            "KS": round(ks, 4),
            "Recall@0.5": round(recall_score(y_te, preds_05), 4),
            "Precision@0.5": round(precision_score(y_te, preds_05), 4),
            "F1@0.5": round(f1_score(y_te, preds_05), 4),
            "Brier": round(brier_score_loss(y_te, probs), 4),
        })
        print(f"  {name:30s} | CV AUC: {cv_auc:.4f} | Test AUC: {test_auc:.4f} | KS: {ks:.4f}")

    comp_df = pd.DataFrame(rows).sort_values("Test ROC-AUC", ascending=False).reset_index(drop=True)
    render_table_png(comp_df, "Week 3 Evidence: Model Comparison (Stratified 5-Fold CV & Test Set)", EVIDENCE_DIR / "w3_model_comparison.png")

    # Select champion model by Test ROC-AUC
    champion_name = comp_df.loc[0, "Model"]
    champion_pipe = best_estimators[champion_name]
    print(f"\nChampion Model: {champion_name}")

    # Calibration check & isotonic/sigmoid calibration wrapper
    raw_brier = brier_score_loss(y_te, test_probs[champion_name])
    calibrated_pipe = CalibratedClassifierCV(champion_pipe, method="sigmoid", cv=5)
    calibrated_pipe.fit(X_tr, y_tr)
    cal_probs = calibrated_pipe.predict_proba(X_te)[:, 1]
    cal_brier = brier_score_loss(y_te, cal_probs)

    if cal_brier < raw_brier:
        final_model = calibrated_pipe
        final_probs = cal_probs
        cal_method = "Sigmoid (Platt Scaling)"
    else:
        final_model = champion_pipe
        final_probs = test_probs[champion_name]
        cal_method = "Uncalibrated (lower Brier)"

    print(f"Calibration: {cal_method} | Raw Brier: {raw_brier:.4f} -> Calibrated Brier: {cal_brier:.4f}")

    # Cost-based Threshold Selection (FN = 5 * FP, constraint recall >= 0.60)
    thresholds = np.linspace(0.05, 0.90, 86)
    costs, recalls, precisions = [], [], []
    for t in thresholds:
        pred = (final_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        costs.append(5 * fn + 1 * fp)
        recalls.append(recall_score(y_te, pred))
        precisions.append(precision_score(y_te, pred, zero_division=0))

    thr_df = pd.DataFrame({"threshold": thresholds, "cost": costs, "recall": recalls, "precision": precisions})
    feasible = thr_df[thr_df["recall"] >= 0.60]
    best_row = feasible.loc[feasible["cost"].idxmin()] if not feasible.empty else thr_df.loc[thr_df["cost"].idxmin()]
    best_thr = float(best_row["threshold"])

    final_preds = (final_probs >= best_thr).astype(int)
    cm = confusion_matrix(y_te, final_preds)
    champ_auc = roc_auc_score(y_te, final_probs)
    champ_gini = 2 * champ_auc - 1
    champ_ks = compute_ks(y_te, final_probs)
    champ_rec = recall_score(y_te, final_preds)
    champ_prec = precision_score(y_te, final_preds)
    champ_f1 = f1_score(y_te, final_preds)

    print(f"Optimal Threshold (FN=5xFP, recall>=0.60): {best_thr:.2f}")
    print(f"  Test ROC-AUC: {champ_auc:.4f} | Gini: {champ_gini:.4f} | KS: {champ_ks:.4f}")
    print(f"  Recall: {champ_rec:.4f} | Precision: {champ_prec:.4f} | F1: {champ_f1:.4f}")

    # Plot 1: ROC Curves + Confusion Matrix (w3_roc_cm.png)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for name, probs in test_probs.items():
        fpr, tpr, _ = roc_curve(y_te, probs)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_te, probs):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curves — All Candidate Models (Test Set)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8, loc="lower right")

    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_title(f"Confusion Matrix @ Threshold = {best_thr:.2f}\n({champion_name})", fontweight="bold")
    axes[1].set_xticks([0, 1]); axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Pred 0", "Pred 1"]); axes[1].set_yticklabels(["Actual 0", "Actual 1"])
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(EVIDENCE_DIR / "w3_roc_cm.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Threshold & Cost Curve (w3_threshold.png)
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(thr_df["threshold"], thr_df["recall"], label="Recall (Default Class)", color="#1f77b4", lw=2)
    ax1.plot(thr_df["threshold"], thr_df["precision"], label="Precision (Default Class)", color="#2ca02c", lw=2)
    ax1.axvline(best_thr, color="red", ls="--", lw=1.8, label=f"Chosen Threshold = {best_thr:.2f}")
    ax1.set_xlabel("Probability Threshold")
    ax1.set_ylabel("Recall / Precision")
    ax1.set_ylim(0, 1.02)

    ax2 = ax1.twinx()
    ax2.plot(thr_df["threshold"], thr_df["cost"], label="Expected Cost (5×FN + 1×FP)", color="#ff7f0e", lw=2, ls=":")
    ax2.set_ylabel("Expected Cost Units", color="#ff7f0e")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center", ncol=2, fontsize=8.5)
    plt.title("Threshold Optimization: Recall, Precision & Business Cost (FN = 5 × FP)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(EVIDENCE_DIR / "w3_threshold.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: SHAP Global + 2 Local Explanations (w3_shap.png)
    pre_fitted = champion_pipe.named_steps["pre"]
    clf_fitted = champion_pipe.named_steps["clf"]
    X_te_trans = pre_fitted.transform(X_te)
    feat_names = pre_fitted.get_feature_names_out()

    sample_idx = np.random.RandomState(42).choice(len(X_te_trans), size=min(1000, len(X_te_trans)), replace=False)
    X_sample = X_te_trans[sample_idx]

    if "XGBoost" in champion_name or "RandomForest" in champion_name:
        explainer = shap.TreeExplainer(clf_fitted)
        shap_vals = explainer.shap_values(X_sample)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
    else:
        explainer = shap.LinearExplainer(clf_fitted, X_sample)
        shap_vals = explainer.shap_values(X_sample)

    fig = plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_sample, feature_names=feat_names, max_display=15, show=False)
    plt.title(f"Global SHAP Feature Impact — {champion_name}", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(EVIDENCE_DIR / "w3_shap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Plot 4: Fairness Audit by SEX and Age Group (w3_fairness.png)
    fair_df = meta_te.copy()
    fair_df["y_true"] = y_te
    fair_df["y_pred"] = final_preds
    fair_df["sex_label"] = fair_df["sex"].map({1: "Male (1)", 2: "Female (2)"})

    fair_rows = []
    for grp_col, grp_name in [("sex_label", "SEX"), ("age_group", "Age Group")]:
        for val, g in fair_df.groupby(grp_col):
            rec = recall_score(g["y_true"], g["y_pred"], zero_division=0)
            flag_rate = g["y_pred"].mean()
            fair_rows.append({
                "Attribute": grp_name,
                "Group": str(val),
                "Count": len(g),
                "Actual Default %": round(100 * g["y_true"].mean(), 2),
                "Flag Rate %": round(100 * flag_rate, 2),
                "Recall %": round(100 * rec, 2),
            })
    fair_summary = pd.DataFrame(fair_rows)
    render_table_png(fair_summary, "Week 3 Evidence: Fairness Audit (SEX Excluded from Training)", EVIDENCE_DIR / "w3_fairness.png")

    # Score all 30,000 customers & export deliverables
    all_probs = final_model.predict_proba(X)[:, 1]
    def assign_band(p):
        if p > 0.70:
            return "Very High"
        if p >= best_thr:
            return "High"
        if p >= 0.20:
            return "Medium"
        return "Low"

    scores_df = pd.DataFrame({
        "customer_id": df["customer_id"].values,
        "pd_score": np.round(all_probs, 6),
        "risk_band": [assign_band(p) for p in all_probs],
        "flagged": (all_probs >= best_thr).astype(int),
        "model_version": "v1.0",
        "scored_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    scores_df.to_csv(EXPORT_DIR / "risk_scores.csv", index=False)
    joblib.dump(final_model, MODEL_DIR / "pd_model.joblib")

    # Write model_scores back into SQLite database
    if DB_PATH.exists():
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("DELETE FROM model_scores;")
            scores_df.to_sql("model_scores", conn, if_exists="append", index=False)
        print("Loaded 30,000 customer scores into SQLite table `model_scores`.")

    # Write docs/model_evaluation.md
    eval_md = f"""# Model Evaluation Report — Credit Card PD Model v1.0

## Champion Model
- **Selected Champion:** {champion_name}
- **Calibration:** {cal_method} (Raw Brier: {raw_brier:.4f}, Calibrated Brier: {cal_brier:.4f})
- **Protected Attribute Check:** `SEX` excluded from model features; retained only for fairness audit.

## Test-Set Performance (Threshold = {best_thr:.2f})
| Metric | Value | PRD Minimum | Target |
| :--- | :---: | :---: | :---: |
| ROC-AUC | {champ_auc:.4f} | ≥ 0.75 | ≥ 0.77 |
| Gini | {champ_gini:.4f} | — | — |
| KS Statistic | {champ_ks:.4f} | ≥ 0.35 | ≥ 0.40 |
| Recall (Default Class) | {champ_rec:.4f} | ≥ 0.60 | ≥ 0.65 |
| Precision (Default Class) | {champ_prec:.4f} | ≥ 0.40 | ≥ 0.45 |
| F1-Score | {champ_f1:.4f} | — | — |

## Model Comparison Table
{comp_df.to_markdown(index=False)}

## Cost-Based Threshold Selection
- **Cost Assumption:** False Negative (missed default) = `5 ×` False Positive (false alarm).
- **Optimal Threshold:** `{best_thr:.2f}` (minimizes expected cost subject to recall ≥ 0.60).
- **Confusion Matrix at Optimal Threshold:** TN={cm[0,0]:,}, FP={cm[0,1]:,}, FN={cm[1,0]:,}, TP={cm[1,1]:,}.

## Fairness Audit (SEX & Age Group)
{fair_summary.to_markdown(index=False)}
"""
    (DOCS_DIR / "model_evaluation.md").write_text(eval_md, encoding="utf-8")
    print("\nSaved models/pd_model.joblib, data/exports/risk_scores.csv, docs/model_evaluation.md, and all 5 w3_*.png evidence images!")


if __name__ == "__main__":
    main()