-- Business Question: What is the customer count, default rate, and total credit limit across credit limit tiers?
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
