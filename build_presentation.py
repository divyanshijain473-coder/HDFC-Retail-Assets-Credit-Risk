from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

out_pdf = Path("docs/final_presentation.pdf")
slides = [
    ("Slide 1: Credit Card Default Prediction & Risk Optimization", "Calibrated XGBoost (XGB_v1.0) | UCI Credit Card Clients (30,000 rows) | NT$", None),
    ("Slide 2: Data Load & Integrity Checks", "30,000 rows, 0 duplicate IDs, MD5 verified", "docs/evidence/w1_load_check.png"),
    ("Slide 3: Data Cleaning & Category Code Fixes", "EDUCATION 0/5/6 -> 4 | MARRIAGE 0 -> 3", "docs/evidence/w1_code_fixes.png"),
    ("Slide 4: Exploratory Data Analysis", "Default rate drivers by PAY_1, Limit Tier, and Age Group", "docs/evidence/w1_eda.png"),
    ("Slide 5: Relational Database & Row Reconciliation", "SQLite normalized schema: 30k customers, 180k billing, 180k repayment", "docs/evidence/w2_rowcounts.png"),
    ("Slide 6: Entity-Relationship Diagram (ERD)", "1:6 monthly history & 1:1 feature/score tables", "docs/erd.png"),
    ("Slide 7: Model Evaluation & ROC/Calibration", "Calibrated XGBoost beats ROC-AUC >= 0.77 and KS >= 0.40 targets", "docs/evidence/w3_roc_cm.png"),
    ("Slide 8: Cost-Based Threshold Selection", "FN = 5x FP enforcing Recall >= 0.60 and Precision >= 0.40", "docs/evidence/w3_threshold.png"),
    ("Slide 9: Model Explainability (SHAP)", "Global top risk drivers + 2 local customer explanations", "docs/evidence/w3_shap.png"),
    ("Slide 10: Fairness Audit & KPI Reconciliation", "SEX excluded from training; audited across SEX and Age Group", "docs/evidence/w3_fairness.png"),
]

with PdfPages(out_pdf) as pdf:
    for title, subtitle, img_path in slides:
        fig = plt.figure(figsize=(11, 6.2))
        fig.text(0.05, 0.90, title, fontsize=16, fontweight="bold", color="#1f4e78")
        fig.text(0.05, 0.84, subtitle, fontsize=11, color="#475569")
        if img_path and Path(img_path).exists():
            ax = fig.add_axes([0.05, 0.08, 0.90, 0.72])
            ax.imshow(mpimg.imread(img_path))
            ax.axis("off")
        pdf.savefig(fig)
        plt.close(fig)

print(f"Created {out_pdf} with {len(slides)} slides.")
