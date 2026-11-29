-- sql/29_load_runs.sql : trace des executions chargees (lineage). Statuts copies des manifestes des jobs.
INSERT INTO lakehouse.meta.runs
SELECT 'mid_r01000', 'silver', 'hdfs://namenode:8020/p05/silver/mid_r01000', 'VALID', 215877, 215877,
       'lakehouse.silver.reviews', 'mid_r01000', current_timestamp(), 'ratings + tokens + decoupage exporte localement'
UNION ALL
SELECT 'run_mid_001', 'MR1', 'hdfs://namenode:8020/p05/gold/mr1_product_tf/run_mid_001', 'VALID', 1258958, 0,
       'aucune', 'mid_r01000', current_timestamp(), 'recoupement seulement : tf deja present dans MR2'
UNION ALL
SELECT 'run_mid_001', 'MR2', 'hdfs://namenode:8020/p05/gold/mr2_product_tfidf/run_mid_001', 'VALID', 1258958, 1258958,
       'lakehouse.gold.product_terms', 'mid_r01000', current_timestamp(), 'N = 9538 produits'
UNION ALL
SELECT 'run_mid_001', 'MR3', 'hdfs://namenode:8020/p05/gold/mr3_product_month/run_mid_001', 'VALID', 72950, 72950,
       'lakehouse.gold.product_month_metrics', 'mid_r01000', current_timestamp(), '215877 avis, 0 ligne rejetee';

SELECT 'LOAD_RUNS_OK' AS marqueur,
       coalesce(assert_true(count(*) = 4, 'meta.runs : 4 lignes attendues'), true) AS ok_lignes
FROM lakehouse.meta.runs;
