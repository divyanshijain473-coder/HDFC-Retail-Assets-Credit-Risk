-- Business Question: What is each account's rolling 3-month and 6-month cumulative delinquency severity?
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
