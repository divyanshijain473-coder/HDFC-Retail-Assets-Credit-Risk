import numpy as np
import pandas as pd

def load_and_clean_data(raw_path: str = "data/raw/default of credit card clients.xls") -> pd.DataFrame:
    # Load skipping group header row
    df = pd.read_excel(raw_path, header=1)

    # C-01: Standardize columns
    df = df.rename(columns={
        "ID": "customer_id",
        "PAY_0": "PAY_1",
        "default payment next month": "default_next_month"
    })
    df.columns = df.columns.str.lower()

    # C-02 & C-03: Regroup undocumented category codes
    df["education"] = df["education"].replace({0: 4, 5: 4, 6: 4})
    df["marriage"] = df["marriage"].replace({0: 3})

    # C-04: Repayment status flags & non-negative delay months
    for m in range(1, 7):
        df[f"pay_{m}_delay"] = np.maximum(df[f"pay_{m}"], 0)
        df[f"pay_{m}_no_consump"] = (df[f"pay_{m}"] == -2).astype(int)
        df[f"pay_{m}_paid_full"] = (df[f"pay_{m}"] == -1).astype(int)

    # C-07: Utilization ratios (safe division, clipped at 3.0)
    util_cols = []
    for m in range(1, 7):
        col = f"util_{m}"
        df[col] = np.where(df["limit_bal"] > 0, df[f"bill_amt{m}"] / df["limit_bal"], 0.0)
        df[col] = df[col].clip(lower=-1.0, upper=3.0)
        util_cols.append(col)

    df["util_avg_6m"] = df[util_cols].mean(axis=1)
    df["util_max_6m"] = df[util_cols].max(axis=1)
    df["util_trend"] = df["util_1"] - df["util_6"]

    # C-08: Shifted Payment-to-Bill Ratio (pay_amt_m settles bill_amt_{m+1})
    pay_ratio_cols = []
    for m in range(1, 6):
        prev_bill = df[f"bill_amt{m+1}"]
        df[f"no_bill_{m}"] = (prev_bill <= 0).astype(int)
        ratio = np.where(prev_bill > 0, df[f"pay_amt{m}"] / prev_bill, 1.0)
        df[f"pay_ratio_{m}"] = np.clip(ratio, 0.0, 5.0)
        pay_ratio_cols.append(f"pay_ratio_{m}")

    df["pay_ratio_avg_5m"] = df[pay_ratio_cols].mean(axis=1)

    # C-09: Delinquency features
    delay_cols = [f"pay_{m}_delay" for m in range(1, 7)]
    df["months_delayed_6m"] = (df[delay_cols] > 0).sum(axis=1)
    df["max_delay_6m"] = df[delay_cols].max(axis=1)
    df["recent_delay"] = (df["pay_1"] > 0).astype(int)

    # Consecutive delay streak ending at month 1
    streaks = np.zeros(len(df), dtype=int)
    active = np.ones(len(df), dtype=bool)
    for m in range(1, 7):
        is_delayed = (df[f"pay_{m}"] > 0).to_numpy()
        active = active & is_delayed
        streaks += active.astype(int)
    df["delay_streak"] = streaks

    # C-10: Demographic & Limit tiers
    df["age_group"] = pd.cut(
        df["age"],
        bins=[20, 25, 35, 45, 55, 120],
        labels=["21-25", "26-35", "36-45", "46-55", "56+"]
    ).astype(str)

    df["limit_tier"] = pd.cut(
        df["limit_bal"],
        bins=[0, 50000, 140000, 240000, float("inf")],
        labels=["1-Low", "2-Medium", "3-High", "4-Premium"]
    ).astype(str)

    return df