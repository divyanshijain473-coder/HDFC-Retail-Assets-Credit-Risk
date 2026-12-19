-- sql/schema.sql
-- Normalized Relational Schema for Retail Credit Card Default Risk (SQLite 3.25+)

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS model_scores;
DROP TABLE IF EXISTS customer_features;
DROP TABLE IF EXISTS repayment_status;
DROP TABLE IF EXISTS billing_history;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id         INTEGER PRIMARY KEY,
    limit_bal           REAL    NOT NULL CHECK (limit_bal > 0),
    sex                 INTEGER NOT NULL CHECK (sex IN (1, 2)),
    education           INTEGER NOT NULL CHECK (education IN (1, 2, 3, 4)),
    marriage            INTEGER NOT NULL CHECK (marriage IN (1, 2, 3)),
    age                 INTEGER NOT NULL CHECK (age >= 18),
    age_group           TEXT    NOT NULL,
    limit_tier          TEXT    NOT NULL,
    default_next_month  INTEGER NOT NULL CHECK (default_next_month IN (0, 1))
);

CREATE TABLE billing_history (
    customer_id     INTEGER NOT NULL,
    month_index     INTEGER NOT NULL CHECK (month_index BETWEEN 1 AND 6),
    statement_month TEXT    NOT NULL,
    bill_amt        REAL    NOT NULL,
    pay_amt         REAL    NOT NULL CHECK (pay_amt >= 0),
    PRIMARY KEY (customer_id, month_index),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);

CREATE TABLE repayment_status (
    customer_id     INTEGER NOT NULL,
    month_index     INTEGER NOT NULL CHECK (month_index BETWEEN 1 AND 6),
    pay_status      INTEGER NOT NULL CHECK (pay_status BETWEEN -2 AND 9),
    delay_months    INTEGER NOT NULL CHECK (delay_months >= 0),
    PRIMARY KEY (customer_id, month_index),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);

CREATE TABLE customer_features (
    customer_id         INTEGER PRIMARY KEY,
    util_1              REAL    NOT NULL,
    util_2              REAL    NOT NULL,
    util_3              REAL    NOT NULL,
    util_4              REAL    NOT NULL,
    util_5              REAL    NOT NULL,
    util_6              REAL    NOT NULL,
    util_avg_6m         REAL    NOT NULL,
    util_max_6m         REAL    NOT NULL,
    util_trend          REAL    NOT NULL,
    pay_ratio_1         REAL    NOT NULL,
    pay_ratio_2         REAL    NOT NULL,
    pay_ratio_3         REAL    NOT NULL,
    pay_ratio_4         REAL    NOT NULL,
    pay_ratio_5         REAL    NOT NULL,
    pay_ratio_avg_5m    REAL    NOT NULL,
    months_delayed_6m   INTEGER NOT NULL,
    max_delay_6m        INTEGER NOT NULL,
    recent_delay        INTEGER NOT NULL,
    delay_streak        INTEGER NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);

CREATE TABLE model_scores (
    customer_id     INTEGER PRIMARY KEY,
    pd_score        REAL    NOT NULL CHECK (pd_score BETWEEN 0.0 AND 1.0),
    risk_band       TEXT    NOT NULL,
    flagged         INTEGER NOT NULL CHECK (flagged IN (0, 1)),
    model_version   TEXT    NOT NULL,
    scored_at       TEXT    NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);

CREATE INDEX idx_billing_cust_month   ON billing_history(customer_id, month_index);
CREATE INDEX idx_repayment_cust_month ON repayment_status(customer_id, month_index);
CREATE INDEX idx_customers_tier       ON customers(limit_tier);
