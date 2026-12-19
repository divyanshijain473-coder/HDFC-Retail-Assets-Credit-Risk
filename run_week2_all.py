import sqlite3
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
from sqlalchemy import create_engine, text
from src.features import load_and_clean_data

DB_PATH = "credit_risk.db"
SQL_DIR = Path("sql")
EXPORT_DIR = Path("data/exports")
EVIDENCE_DIR = Path("docs/evidence")
DOCS_DIR = Path("docs")

SCHEMA_SQL = """-- sql/schema.sql
-- Normalized Relational Schema for Retail Credit Card Default Risk (SQLite 3.25+)

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS model_scores;
DROP TABLE IF EXISTS customer_features;
DROP TABLE IF EXISTS repayment_status;
DROP TABLE IF EXISTS billing_history;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id         INTEGER PRIMARY KEY,
    limit_bal           REAL    NOT NULL CHECK (limit_bal > 0),
    sex                 INTEGER NOT NULL CHECK (sex IN (1, 2)),
    education           INTEGER NOT NULL CHECK (education IN (1, 2, 3, 4)),
    marriage            INTEGER NOT NULL CHECK (marriage IN (1, 2, 3)),
    age                 INTEGER NOT NULL CHECK (age >= 18),
    age_group           TEXT    NOT NULL,
    limit_tier          TEXT    NOT NULL,
    default_next_month  INTEGER NOT NULL CHECK (default_next_month IN (0, 1))
);

CREATE TABLE billing_history (
    customer_id     INTEGER NOT NULL,
    month_index     INTEGER NOT NULL CHECK (month_index BETWEEN 1 AND 6),
    statement_month TEXT    NOT NULL,
    bill_amt        REAL    NOT NULL,
    pay_amt         REAL    NOT NULL CHECK (pay_amt >= 0),
    PRIMARY KEY (customer_id, month_index),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);

CREATE TABLE repayment_status (
    customer_id     INTEGER NOT NULL,
    month_index     INTEGER NOT NULL CHECK (month_index BETWEEN 1 AND 6),
    pay_status      INTEGER NOT NULL CHECK (pay_status BETWEEN -2 AND 9),
    delay_months    INTEGER NOT NULL CHECK (delay_months >= 0),
    PRIMARY KEY (customer_id, month_index),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);

CREATE TABLE customer_features (
    customer_id         INTEGER PRIMARY KEY,
    util_1              REAL    NOT NULL,
    util_2              REAL    NOT NULL,
    util_3              REAL    NOT NULL,
    util_4              REAL    NOT NULL,
    util_5              REAL    NOT NULL,
    util_6              REAL    NOT NULL,
    util_avg_6m         REAL    NOT NULL,
    util_max_6m         REAL    NOT NULL,
    util_trend          REAL    NOT NULL,
    pay_ratio_1         REAL    NOT NULL,
    pay_ratio_2         REAL    NOT NULL,
    pay_ratio_3         REAL    NOT NULL,
    pay_ratio_4         REAL    NOT NULL,
    pay_ratio_5         REAL    NOT NULL,
    pay_ratio_avg_5m    REAL    NOT NULL,
    months_delayed_6m   INTEGER NOT NULL,
    max_delay_6m        INTEGER NOT NULL,
    recent_delay        INTEGER NOT NULL,
    delay_streak        INTEGER NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);

CREATE TABLE model_scores (
    customer_id     INTEGER PRIMARY KEY,
    pd_score        REAL    NOT NULL CHECK (pd_score BETWEEN 0.0 AND 1.0),
    risk_band       TEXT    NOT NULL,
    flagged         INTEGER NOT NULL CHECK (flagged IN (0, 1)),
    model_version   TEXT    NOT NULL,
    scored_at       TEXT    NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);

CREATE INDEX idx_billing_cust_month   ON billing_history(customer_id, month_index);
CREATE INDEX idx_repayment_cust_month ON repayment_status(customer_id, month_index);
CREATE INDEX idx_customers_tier       ON customers(limit_tier);
"""

QUERIES = {
    "q01_portfolio_summary.sql": """-- Business Question: What is the overall portfolio size, total credit exposure (NT$), and historical default rate?
SELECT
    COUNT(c.customer_id)                                     AS total_customers,
    SUM(c.default_next_month)                                AS total_defaults,
    ROUND(100.0 * AVG(c.default_next_month), 2)              AS default_rate_pct,
    ROUND(SUM(c.limit_bal), 2)                               AS total_credit_limit_ntd,
    ROUND(SUM(CASE WHEN b.bill_amt > 0 THEN b.bill_amt ELSE 0 END), 2) AS total_latest_exposure_ntd
FROM customers c
JOIN billing_history b
    ON c.customer_id = b.customer_id
   AND b.month_index = 1;
""",
    "q02_demographic_default_rates.sql": """-- Business Question: How does default risk vary across education levels, marital status, and age groups?
WITH demographic_agg AS (
    SELECT
        age_group,
        CASE education
            WHEN 1 THEN '1-Graduate School'
            WHEN 2 THEN '2-University'
            WHEN 3 THEN '3-High School'
            ELSE '4-Others'
        END AS education_label,
        CASE marriage
            WHEN 1 THEN '1-Married'
            WHEN 2 THEN '2-Single'
            ELSE '3-Others'
        END AS marriage_label,
        COUNT(*)                                    AS customers,
        SUM(default_next_month)                     AS defaults,
        ROUND(100.0 * AVG(default_next_month), 2)   AS default_rate_pct
    FROM customers
    GROUP BY age_group, education, marriage
)
SELECT *
FROM demographic_agg
WHERE customers >= 50
ORDER BY default_rate_pct DESC, customers DESC;
""",
    "q03_limit_tier_default_rate.sql": """-- Business Question: What is the customer count, default rate, and total credit limit across credit limit tiers?
WITH tiered AS (
    SELECT
        customer_id,
        limit_bal,
        default_next_month,
        CASE
            WHEN limit_bal <= 50000  THEN '1-Low'
            WHEN limit_bal <= 140000 THEN '2-Medium'
            WHEN limit_bal <= 240000 THEN '3-High'
            ELSE '4-Premium'
        END AS limit_tier
    FROM customers
)
SELECT
    limit_tier,
    COUNT(*)                                    AS customers,
    SUM(default_next_month)                     AS defaults,
    ROUND(100.0 * AVG(default_next_month), 2)   AS default_rate_pct,
    ROUND(SUM(limit_bal), 2)                    AS total_limit_ntd
FROM tiered
GROUP BY limit_tier
ORDER BY limit_tier;
""",
    "q04_rolling_delinquency_severity.sql": """-- Business Question: What is each account's rolling 3-month and 6-month cumulative delinquency severity?
SELECT
    r.customer_id,
    r.month_index,
    b.statement_month,
    r.pay_status,
    r.delay_months,
    SUM(r.delay_months) OVER (
        PARTITION BY r.customer_id
        ORDER BY r.month_index DESC
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS rolling_3m_delay_months,
    SUM(r.delay_months) OVER (
        PARTITION BY r.customer_id
        ORDER BY r.month_index DESC
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS rolling_6m_delay_months
FROM repayment_status r
JOIN billing_history b
    ON r.customer_id = b.customer_id
   AND r.month_index = b.month_index
WHERE r.customer_id <= 10
ORDER BY r.customer_id, r.month_index ASC;
""",
    "q05_consecutive_delay_streaks.sql": """-- Business Question: Which accounts exhibit persistent consecutive payment delays ending in the most recent month (September)?
WITH ordered_status AS (
    SELECT
        customer_id,
        month_index,
        delay_months,
        CASE WHEN delay_months > 0 THEN 1 ELSE 0 END AS is_delayed,
        SUM(CASE WHEN delay_months = 0 THEN 1 ELSE 0 END) OVER (
            PARTITION BY customer_id
            ORDER BY month_index ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS clean_months_so_far
    FROM repayment_status
)
SELECT
    c.customer_id,
    c.limit_tier,
    c.default_next_month,
    COUNT(*) AS consecutive_recent_delay_months,
    MAX(o.delay_months) AS peak_delay_in_streak
FROM ordered_status o
JOIN customers c ON c.customer_id = o.customer_id
WHERE o.clean_months_so_far = 0
  AND o.is_delayed = 1
GROUP BY c.customer_id, c.limit_tier, c.default_next_month
ORDER BY consecutive_recent_delay_months DESC, peak_delay_in_streak DESC
LIMIT 100;
""",
    "q06_rank_delinquency_severity.sql": """-- Business Question: Who are the top 100 high-exposure accounts (top 20% exposure deciles) ranked by 6-month delinquency severity?
WITH rolling AS (
    SELECT
        r.customer_id,
        r.month_index,
        b.bill_amt,
        SUM(r.delay_months) OVER (
            PARTITION BY r.customer_id
            ORDER BY r.month_index DESC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS cum_delay
    FROM repayment_status r
    JOIN billing_history b
        ON b.customer_id = r.customer_id
       AND b.month_index = r.month_index
),
latest AS (
    SELECT
        customer_id,
        cum_delay AS severity_6m,
        CASE WHEN bill_amt > 0 THEN bill_amt ELSE 0 END AS exposure_ntd
    FROM rolling
    WHERE month_index = 1
),
scored AS (
    SELECT
        *,
        NTILE(10) OVER (ORDER BY exposure_ntd DESC) AS exposure_decile
    FROM latest
)
SELECT
    customer_id,
    ROUND(exposure_ntd, 2) AS exposure_ntd,
    severity_6m,
    exposure_decile,
    RANK() OVER (ORDER BY severity_6m DESC, exposure_ntd DESC) AS risk_rank
FROM scored
WHERE exposure_decile <= 2
ORDER BY risk_rank
LIMIT 100;
""",
    "q07_utilization_momentum.sql": """-- Business Question: How does month-over-month credit utilization change (LAG) before default?
WITH monthly_util AS (
    SELECT
        b.customer_id,
        b.month_index,
        ROUND(b.bill_amt / c.limit_bal, 4) AS utilization,
        LAG(ROUND(b.bill_amt / c.limit_bal, 4)) OVER (
            PARTITION BY b.customer_id
            ORDER BY b.month_index DESC
        ) AS prev_month_utilization,
        c.default_next_month
    FROM billing_history b
    JOIN customers c ON c.customer_id = b.customer_id
)
SELECT
    default_next_month,
    ROUND(AVG(utilization), 4) AS avg_sep_utilization,
    ROUND(AVG(utilization - prev_month_utilization), 4) AS avg_mom_util_jump
FROM monthly_util
WHERE month_index = 1
  AND prev_month_utilization IS NOT NULL
GROUP BY default_next_month;
""",
    "q08_assemble_model_features.sql": """-- Business Question: Assemble the unified, leak-free customer-level modeling dataset combining demographics, raw 6-month history, and engineered features.
WITH latest_snapshot AS (
    SELECT
        b.customer_id,
        MAX(CASE WHEN b.month_index = 1 THEN b.bill_amt END) AS bill_amt1,
        MAX(CASE WHEN b.month_index = 2 THEN b.bill_amt END) AS bill_amt2,
        MAX(CASE WHEN b.month_index = 3 THEN b.bill_amt END) AS bill_amt3,
        MAX(CASE WHEN b.month_index = 4 THEN b.bill_amt END) AS bill_amt4,
        MAX(CASE WHEN b.month_index = 5 THEN b.bill_amt END) AS bill_amt5,
        MAX(CASE WHEN b.month_index = 6 THEN b.bill_amt END) AS bill_amt6,
        MAX(CASE WHEN b.month_index = 1 THEN b.pay_amt END)  AS pay_amt1,
        MAX(CASE WHEN b.month_index = 2 THEN b.pay_amt END)  AS pay_amt2,
        MAX(CASE WHEN b.month_index = 3 THEN b.pay_amt END)  AS pay_amt3,
        MAX(CASE WHEN b.month_index = 4 THEN b.pay_amt END)  AS pay_amt4,
        MAX(CASE WHEN b.month_index = 5 THEN b.pay_amt END)  AS pay_amt5,
        MAX(CASE WHEN b.month_index = 6 THEN b.pay_amt END)  AS pay_amt6,
        MAX(CASE WHEN r.month_index = 1 THEN r.pay_status END) AS pay_1,
        MAX(CASE WHEN r.month_index = 2 THEN r.pay_status END) AS pay_2,
        MAX(CASE WHEN r.month_index = 3 THEN r.pay_status END) AS pay_3,
        MAX(CASE WHEN r.month_index = 4 THEN r.pay_status END) AS pay_4,
        MAX(CASE WHEN r.month_index = 5 THEN r.pay_status END) AS pay_5,
        MAX(CASE WHEN r.month_index = 6 THEN r.pay_status END) AS pay_6
    FROM billing_history b
    JOIN repayment_status r
        ON b.customer_id = r.customer_id
       AND b.month_index = r.month_index
    GROUP BY b.customer_id
)
SELECT
    c.customer_id,
    c.limit_bal,
    c.sex,
    c.education,
    c.marriage,
    c.age,
    c.age_group,
    c.limit_tier,
    l.pay_1, l.pay_2, l.pay_3, l.pay_4, l.pay_5, l.pay_6,
    l.bill_amt1, l.bill_amt2, l.bill_amt3, l.bill_amt4, l.bill_amt5, l.bill_amt6,
    l.pay_amt1, l.pay_amt2, l.pay_amt3, l.pay_amt4, l.pay_amt5, l.pay_amt6,
    f.util_1, f.util_2, f.util_3, f.util_4, f.util_5, f.util_6,
    f.util_avg_6m, f.util_max_6m, f.util_trend,
    f.pay_ratio_1, f.pay_ratio_2, f.pay_ratio_3, f.pay_ratio_4, f.pay_ratio_5,
    f.pay_ratio_avg_5m,
    f.months_delayed_6m, f.max_delay_6m, f.recent_delay, f.delay_streak,
    c.default_next_month
FROM customers c
JOIN latest_snapshot l ON c.customer_id = l.customer_id
JOIN customer_features f ON c.customer_id = f.customer_id
ORDER BY c.customer_id;
"""
}

MONTH_MAP = {1: "2005-09", 2: "2005-08", 3: "2005-07", 4: "2005-06", 5: "2005-05", 6: "2005-04"}

def render_table_image(df: pd.DataFrame, title: str, out_path: Path, max_rows: int = 20):
    display_df = df.head(max_rows).copy()
    fig_height = max(2.5, 0.38 * (len(display_df) + 2))
    fig_width = max(8.0, 1.45 * len(display_df.columns))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left", pad=12)
    table = ax.table(cellText=display_df.values, colLabels=display_df.columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.35)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1f4e78")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 1:
            cell.set_facecolor("#f2f4f8")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

def generate_erd_diagram(out_path: Path):
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    ax.set_title("Entity-Relationship Diagram (ERD) — Retail Credit Risk Database", fontsize=14, fontweight="bold", pad=10)
    tables = {
        "customers (30,000)": (0.4, 4.2, 3.4, 2.8, [
            "PK customer_id (INT)", "   limit_bal (REAL)", "   sex, education, marriage",
            "   age, age_group, limit_tier", "   default_next_month (INT)"
        ]),
        "billing_history (180,000)": (5.0, 4.8, 3.6, 2.2, [
            "PK,FK customer_id (INT)", "PK    month_index (1..6)",
            "      statement_month (TEXT)", "      bill_amt, pay_amt (REAL)"
        ]),
        "repayment_status (180,000)": (5.0, 1.8, 3.6, 2.2, [
            "PK,FK customer_id (INT)", "PK    month_index (1..6)",
            "      pay_status (-2..9)", "      delay_months (INT)"
        ]),
        "customer_features (30,000)": (0.4, 0.7, 3.4, 2.6, [
            "PK,FK customer_id (INT)", "      util_1..6, util_avg_6m",
            "      util_max_6m, util_trend", "      pay_ratio_1..5, avg_5m", "      months_delayed, streak"
        ]),
        "model_scores (Week 3)": (9.4, 3.2, 3.2, 2.3, [
            "PK,FK customer_id (INT)", "      pd_score (REAL)", "      risk_band (TEXT)",
            "      flagged (INT)", "      model_version, scored_at"
        ]),
    }
    for name, (x, y, w, h, fields) in tables.items():
        ax.add_patch(patches.FancyBboxPatch((x, y + h - 0.5), w, 0.5, boxstyle="round,pad=0.02", facecolor="#1f4e78", edgecolor="black"))
        ax.text(x + 0.12, y + h - 0.32, name, color="white", fontweight="bold", fontsize=9.5)
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h - 0.5, boxstyle="round,pad=0.02", facecolor="#f8fafc", edgecolor="black"))
        for idx, line in enumerate(fields):
            ax.text(x + 0.12, y + h - 0.85 - idx * 0.38, line, fontsize=8.3, family="monospace")
    arrow_kw = dict(arrowstyle="-|>", lw=1.6, color="#334155")
    ax.annotate("", xy=(5.0, 5.8), xytext=(3.8, 5.8), arrowprops=arrow_kw)
    ax.text(4.0, 5.95, "1 : 6", fontsize=8.5, fontweight="bold")
    ax.annotate("", xy=(5.0, 3.0), xytext=(3.8, 4.8), arrowprops=arrow_kw)
    ax.text(4.0, 4.1, "1 : 6", fontsize=8.5, fontweight="bold")
    ax.annotate("", xy=(2.1, 3.3), xytext=(2.1, 4.2), arrowprops=arrow_kw)
    ax.text(2.2, 3.7, "1 : 1", fontsize=8.5, fontweight="bold")
    ax.annotate("", xy=(9.4, 4.5), xytext=(3.8, 5.2), arrowprops=dict(arrowstyle="-|>", lw=1.4, ls="--", color="#64748b"))
    ax.text(6.4, 4.5, "1 : 1 (Week 3)", fontsize=8.5, color="#475569")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

def main():
    SQL_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Write schema.sql and all 8 query files automatically
    (SQL_DIR / "schema.sql").write_text(SCHEMA_SQL.strip() + "\n", encoding="utf-8")
    for fname, qtext in QUERIES.items():
        (SQL_DIR / fname).write_text(qtext.strip() + "\n", encoding="utf-8")
    print("Wrote sql/schema.sql and 8 analytical SQL files.")

    # 2. Load cleaned dataset
    clean_csv = Path("data/processed/credit_clean.csv")
    df = pd.read_csv(clean_csv) if clean_csv.exists() else load_and_clean_data()

    # 3. Build SQLite database
    if Path(DB_PATH).exists():
        Path(DB_PATH).unlink()
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(SCHEMA_SQL)
    engine = create_engine(f"sqlite:///{DB_PATH}")

    # 4. Reshape wide -> long and populate tables
    customers_df = df[["customer_id", "limit_bal", "sex", "education", "marriage", "age", "age_group", "limit_tier", "default_next_month"]]

    bill_long = df.melt(id_vars=["customer_id"], value_vars=[f"bill_amt{m}" for m in range(1, 7)], var_name="m", value_name="bill_amt")
    bill_long["month_index"] = bill_long["m"].str.extract(r"(\d+)").astype(int)
    pay_long = df.melt(id_vars=["customer_id"], value_vars=[f"pay_amt{m}" for m in range(1, 7)], var_name="m", value_name="pay_amt")
    pay_long["month_index"] = pay_long["m"].str.extract(r"(\d+)").astype(int)
    billing_history_df = bill_long[["customer_id", "month_index", "bill_amt"]].merge(pay_long[["customer_id", "month_index", "pay_amt"]], on=["customer_id", "month_index"])
    billing_history_df["statement_month"] = billing_history_df["month_index"].map(MONTH_MAP)

    status_long = df.melt(id_vars=["customer_id"], value_vars=[f"pay_{m}" for m in range(1, 7)], var_name="m", value_name="pay_status")
    status_long["month_index"] = status_long["m"].str.extract(r"(\d+)").astype(int)
    status_long["delay_months"] = status_long["pay_status"].clip(lower=0)
    repayment_status_df = status_long[["customer_id", "month_index", "pay_status", "delay_months"]]

    feature_cols = [
        "customer_id", "util_1", "util_2", "util_3", "util_4", "util_5", "util_6",
        "util_avg_6m", "util_max_6m", "util_trend",
        "pay_ratio_1", "pay_ratio_2", "pay_ratio_3", "pay_ratio_4", "pay_ratio_5", "pay_ratio_avg_5m",
        "months_delayed_6m", "max_delay_6m", "recent_delay", "delay_streak"
    ]
    customer_features_df = df[feature_cols]

    customers_df.to_sql("customers", engine, if_exists="append", index=False)
    billing_history_df.to_sql("billing_history", engine, if_exists="append", index=False, chunksize=10000)
    repayment_status_df.to_sql("repayment_status", engine, if_exists="append", index=False, chunksize=10000)
    customer_features_df.to_sql("customer_features", engine, if_exists="append", index=False)

    # 5. Reconcile row counts
    reconcile_sql = """
    SELECT 'customers' AS table_name, COUNT(*) AS actual_rows, 30000 AS expected_rows FROM customers
    UNION ALL SELECT 'billing_history', COUNT(*), 180000 FROM billing_history
    UNION ALL SELECT 'repayment_status', COUNT(*), 180000 FROM repayment_status
    UNION ALL SELECT 'customer_features', COUNT(*), 30000 FROM customer_features;
    """
    rowcounts_df = pd.read_sql(reconcile_sql, engine)
    rowcounts_df["status"] = rowcounts_df.apply(lambda r: "PASS" if r["actual_rows"] == r["expected_rows"] else "FAIL", axis=1)
    print("\n--- Row Count Reconciliation ---")
    print(rowcounts_df.to_string(index=False))
    render_table_image(rowcounts_df, "Week 2 Evidence: Database Row-Count Reconciliation", EVIDENCE_DIR / "w2_rowcounts.png")

    # 6. Execute all 8 queries & export CSVs
    results = {}
    for q_file in sorted(SQL_DIR.glob("q0*.sql")):
        res_df = pd.read_sql(text(q_file.read_text(encoding="utf-8")), engine)
        results[q_file.stem] = res_df
        if q_file.stem == "q08_assemble_model_features":
            res_df.to_csv(EXPORT_DIR / "model_features.csv", index=False)
            print(f"\nExported data/exports/model_features.csv -> {res_df.shape}")
        else:
            res_df.to_csv(EXPORT_DIR / f"{q_file.stem}.csv", index=False)

    # 7. Cross-check SQL vs Pandas & generate remaining evidence images
    q03_df = results["q03_limit_tier_default_rate"]
    pd_check = df.groupby("limit_tier", as_index=False)["default_next_month"].mean()
    pd_check["pd_pct"] = (pd_check["default_next_month"] * 100).round(2)
    merged = q03_df.merge(pd_check, on="limit_tier")
    assert (merged["default_rate_pct"] == merged["pd_pct"]).all(), "SQL vs Pandas mismatch!"
    print("Cross-check PASSED: SQL tier default rates match Pandas.")

    render_table_image(q03_df, "Week 2 Evidence: Credit Limit Tier Default Rates (CTE Query q03)", EVIDENCE_DIR / "w2_tier_rates.png")
    render_table_image(results["q06_rank_delinquency_severity"], "Week 2 Evidence: Top 20 High-Exposure Delinquent Accounts (NTILE + RANK Query q06)", EVIDENCE_DIR / "w2_delinquency_rank.png", max_rows=20)
    generate_erd_diagram(DOCS_DIR / "erd.png")
    print("Generated docs/erd.png and all 3 Week 2 evidence PNGs in docs/evidence/.")

if __name__ == "__main__":
    main()