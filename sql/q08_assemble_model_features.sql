-- Business Question: Assemble the unified, leak-free customer-level modeling dataset combining demographics, raw 6-month history, and engineered features.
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
