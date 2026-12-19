-- Business Question: How does month-over-month credit utilization change (LAG) before default?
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
