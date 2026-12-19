-- Business Question: What is the overall portfolio size, total credit exposure (NT$), and historical default rate?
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
