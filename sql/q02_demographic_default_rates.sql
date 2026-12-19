-- Business Question: How does default risk vary across education levels, marital status, and age groups?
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
