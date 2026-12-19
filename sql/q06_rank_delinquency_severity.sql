-- Business Question: Who are the top 100 high-exposure accounts (top 20% exposure deciles) ranked by 6-month delinquency severity?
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
