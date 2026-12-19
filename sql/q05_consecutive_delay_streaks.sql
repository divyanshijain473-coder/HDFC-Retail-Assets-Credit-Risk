-- Business Question: Which accounts exhibit persistent consecutive payment delays ending in the most recent month (September)?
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
