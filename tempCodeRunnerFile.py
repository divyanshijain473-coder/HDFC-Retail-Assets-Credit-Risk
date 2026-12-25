import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from src.features import load_and_clean_data

st.set_page_config(page_title="Credit Card Risk Command", layout="wide")

DB_PATH = Path("credit_risk.db")
SQL_DIR = Path("sql")
ERD_PATH = Path("docs/erd.png")

@st.cache_data
def get_portfolio_data():
    clean_path = Path("data/processed/credit_clean.csv")
    if clean_path.exists():
        df = pd.read_csv(clean_path)
    else:
        df = load_and_clean_data()
        clean_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(clean_path, index=False)

    scores_path = Path("data/exports/risk_scores.csv")
    if scores_path.exists():
        scores = pd.read_csv(scores_path)[["customer_id", "pd_score", "risk_band"]]
        df = df.merge(scores, on="customer_id", how="left")
        is_ml_ready = True
    else:
        raw_logit = -2.2 + 0.85 * df["pay_1_delay"] + 0.6 * df["util_avg_6m"] - 0.3 * df["pay_ratio_avg_5m"]
        df["pd_score"] = 1 / (1 + np.exp(-raw_logit))
        is_ml_ready = False

    df["ead_ntd"] = np.maximum(df["bill_amt1"], 0)
    return df, is_ml_ready

@st.cache_data
def run_sql_query(query_text: str) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query_text, conn)

df, is_ml_ready = get_portfolio_data()

# Sidebar Controls
st.sidebar.header("Risk Decision Parameters")
pd_threshold = st.sidebar.slider("PD Alert Threshold (%)", min_value=10, max_value=95, value=70, step=5) / 100.0
lgd = st.sidebar.slider("Loss Given Default (LGD %)", min_value=45, max_value=100, value=75, step=5) / 100.0

selected_tiers = st.sidebar.multiselect(
    "Credit Limit Tier",
    options=sorted(df["limit_tier"].unique()),
    default=sorted(df["limit_tier"].unique())
)
selected_ages = st.sidebar.multiselect(
    "Age Group",
    options=sorted(df["age_group"].unique()),
    default=sorted(df["age_group"].unique())
)

filtered_df = df[df["limit_tier"].isin(selected_tiers) & df["age_group"].isin(selected_ages)].copy()
flagged_df = filtered_df[filtered_df["pd_score"] >= pd_threshold]

# Header
st.title("Retail Credit Risk & Probability-of-Default (PD) Monitor")
if not is_ml_ready:
    st.warning("Displaying proxy risk scores. Complete Week 3 modeling to generate `data/exports/risk_scores.csv` for calibrated ML predictions.")

# Top KPI Cards
total_exposure = filtered_df["ead_ntd"].sum()
overall_default_rate = filtered_df["default_next_month"].mean() * 100
flagged_count = len(flagged_df)
capital_at_risk = (flagged_df["pd_score"] * flagged_df["ead_ntd"] * lgd).sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Credit Exposure", f"NT$ {total_exposure:,.0f}")
c2.metric("Historical Default Rate", f"{overall_default_rate:.2f}%")
c3.metric(f"Flagged Accounts (PD ≥ {pd_threshold:.0%})", f"{flagged_count:,}")
c4.metric("Potential Capital at Risk", f"NT$ {capital_at_risk:,.0f}")

st.divider()

# Tabs (Includes Week 2 SQL & Data Modeling Explorer)
tab1, tab2, tab3, tab4 = st.tabs([
    "Portfolio Overview",
    "Risk Drivers",
    "High-Risk Watchlist",
    "SQL & Data Modeling"
])

with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        tier_summary = (
            filtered_df.groupby("limit_tier", as_index=False)
            .agg(customers=("customer_id", "count"), default_rate=("default_next_month", "mean"))
        )
        tier_summary["default_rate_pct"] = tier_summary["default_rate"] * 100
        fig_tier = px.bar(
            tier_summary, x="limit_tier", y="default_rate_pct",
            title="Default Rate (%) by Credit Limit Tier",
            labels={"limit_tier": "Credit Limit Tier", "default_rate_pct": "Default Rate (%)"},
            text_auto=".1f"
        )
        st.plotly_chart(fig_tier, use_container_width=True)

    with col_b:
        age_summary = (
            filtered_df.groupby("age_group", as_index=False)
            .agg(default_rate=("default_next_month", "mean"))
        )
        age_summary["default_rate_pct"] = age_summary["default_rate"] * 100
        fig_age = px.bar(
            age_summary, x="age_group", y="default_rate_pct",
            title="Default Rate (%) by Age Group",
            labels={"age_group": "Age Group", "default_rate_pct": "Default Rate (%)"},
            text_auto=".1f"
        )
        st.plotly_chart(fig_age, use_container_width=True)

with tab2:
    col_c, col_d = st.columns(2)
    with col_c:
        delay_summary = (
            filtered_df.groupby("pay_1", as_index=False)
            .agg(default_rate=("default_next_month", "mean"))
        )
        delay_summary["default_rate_pct"] = delay_summary["default_rate"] * 100
        fig_delay = px.line(
            delay_summary, x="pay_1", y="default_rate_pct", markers=True,
            title="Default Rate (%) by Latest Repayment Status (PAY_1)",
            labels={"pay_1": "PAY_1 Status (-2 to 8)", "default_rate_pct": "Default Rate (%)"}
        )
        st.plotly_chart(fig_delay, use_container_width=True)

    with col_d:
        fig_dist = px.histogram(
            filtered_df, x="pd_score", color="default_next_month",
            nbins=40, barmode="overlay", opacity=0.65,
            title="Predicted PD Score Distribution by Actual Default Outcome",
            labels={"pd_score": "Predicted PD Score", "default_next_month": "Actual Default (1=Yes)"}
        )
        fig_dist.add_vline(x=pd_threshold, line_dash="dash", line_color="red", annotation_text="Alert Threshold")
        st.plotly_chart(fig_dist, use_container_width=True)

with tab3:
    st.subheader(f"High-Risk Accounts Watchlist (PD ≥ {pd_threshold:.0%})")
    watchlist = flagged_df[[
        "customer_id", "pd_score", "limit_tier", "age_group",
        "limit_bal", "ead_ntd", "max_delay_6m", "delay_streak", "util_avg_6m"
    ]].sort_values(by=["pd_score", "ead_ntd"], ascending=[False, False])

    watchlist["expected_loss_ntd"] = watchlist["pd_score"] * watchlist["ead_ntd"] * lgd
    st.dataframe(
        watchlist.style.format({
            "pd_score": "{:.1%}",
            "limit_bal": "NT$ {:,.0f}",
            "ead_ntd": "NT$ {:,.0f}",
            "expected_loss_ntd": "NT$ {:,.0f}",
            "util_avg_6m": "{:.2f}"
        }),
        use_container_width=True,
        height=450
    )

with tab4:
    st.subheader("Normalized SQLite Database & Analytical Queries")

    if not DB_PATH.exists():
        st.error("Database `credit_risk.db` not found. Run `.venv\\Scripts\\python.exe run_week2_all.py` first.")
    else:
        col_erd, col_counts = st.columns([1.4, 1])

        with col_erd:
            st.markdown("**Entity-Relationship Diagram (ERD)**")
            if ERD_PATH.exists():
                st.image(str(ERD_PATH), use_container_width=True)
            else:
                st.info("`docs/erd.png` not found.")

        with col_counts:
            st.markdown("**Table Row-Count Reconciliation**")
            reconcile_sql = """
            SELECT 'customers' AS table_name, COUNT(*) AS actual_rows, 30000 AS expected_rows FROM customers
            UNION ALL SELECT 'billing_history', COUNT(*), 180000 FROM billing_history
            UNION ALL SELECT 'repayment_status', COUNT(*), 180000 FROM repayment_status
            UNION ALL SELECT 'customer_features', COUNT(*), 30000 FROM customer_features
            UNION ALL SELECT 'model_scores', COUNT(*), 0 FROM model_scores;
            """
            counts_df = run_sql_query(reconcile_sql)
            st.dataframe(counts_df, use_container_width=True, hide_index=True)

            with st.expander("View DDL Schema (`sql/schema.sql`)"):
                schema_file = SQL_DIR / "schema.sql"
                if schema_file.exists():
                    st.code(schema_file.read_text(encoding="utf-8"), language="sql")

        st.divider()
        st.markdown("**Interactive Analytical SQL Runner (`q01` – `q08`)**")

        sql_files = sorted(SQL_DIR.glob("q0*.sql"))
        if sql_files:
            selected_file = st.selectbox(
                "Select Analytical Query:",
                options=sql_files,
                format_func=lambda p: p.name
            )
            query_text = selected_file.read_text(encoding="utf-8")

            with st.expander("View SQL Query Source", expanded=True):
                st.code(query_text, language="sql")

            query_result = run_sql_query(query_text)
            st.markdown(f"**Query Output** (`{len(query_result):,}` rows × `{len(query_result.columns)}` columns)")
            st.dataframe(query_result, use_container_width=True, height=350)