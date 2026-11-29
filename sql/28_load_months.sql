-- sql/28_load_months.sql : charge lakehouse.gold.product_month_metrics (apres PRECHECK_MONTHS_OK uniquement).
CREATE OR REPLACE TEMPORARY VIEW f_mr3 USING text OPTIONS (path 'hdfs://namenode:8020/p05/gold/mr3_product_month/run_mid_001/part-r-00000');

CREATE OR REPLACE TEMPORARY VIEW v_mr3 AS
SELECT split(value, '\t')[0] AS product_id, split(value, '\t')[1] AS month,
       CAST(split(value, '\t')[2] AS BIGINT) AS n_reviews, CAST(split(value, '\t')[3] AS DECIMAL(12,1)) AS rating_sum,
       CAST(split(value, '\t')[4] AS DOUBLE) AS rating_mean, CAST(split(value, '\t')[5] AS BIGINT) AS low,
       CAST(split(value, '\t')[6] AS BIGINT) AS neutral, CAST(split(value, '\t')[7] AS BIGINT) AS high
FROM f_mr3;

INSERT INTO lakehouse.gold.product_month_metrics
SELECT product_id, month, n_reviews, rating_sum, rating_mean, low, neutral, high, 'run_mid_001', 'mid_r01000' FROM v_mr3;

SELECT 'LOAD_MONTHS_OK' AS marqueur,
       coalesce(assert_true(count(*) = 72950, 'product_month_metrics : 72950 lignes attendues apres chargement'), true) AS ok_lignes,
       coalesce(assert_true(sum(n_reviews) = 215877, 'somme des n_reviews attendue : 215877'), true) AS ok_avis
FROM lakehouse.gold.product_month_metrics;
