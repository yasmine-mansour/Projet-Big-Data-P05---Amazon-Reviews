-- sql/50_evidence_7a.sql : preuves de 7A. LECTURE SEULE (aucun INSERT, CREATE, DROP ou CALL).

-- 1. Effectifs de chaque table
SELECT 'silver.reviews' AS table_name, CAST(count(*) AS STRING) AS n_rows FROM lakehouse.silver.reviews
UNION ALL SELECT 'gold.product_terms', CAST(count(*) AS STRING) FROM lakehouse.gold.product_terms
UNION ALL SELECT 'gold.product_month_metrics', CAST(count(*) AS STRING) FROM lakehouse.gold.product_month_metrics
UNION ALL SELECT 'meta.runs', CAST(count(*) AS STRING) FROM lakehouse.meta.runs
UNION ALL SELECT 'smoke.demo', CAST(count(*) AS STRING) FROM lakehouse.smoke.demo;

-- 2. Schemas
DESCRIBE TABLE lakehouse.silver.reviews;
DESCRIBE TABLE lakehouse.gold.product_terms;
DESCRIBE TABLE lakehouse.gold.product_month_metrics;
DESCRIBE TABLE lakehouse.meta.runs;

-- 3. Instantanes de TOUTES les tables (preuve de versionnement)
SELECT 'silver.reviews' AS table_name, snapshot_id, committed_at, operation, summary['added-records'] AS added_records, summary['total-records'] AS total_records FROM lakehouse.silver.reviews.snapshots
UNION ALL SELECT 'gold.product_terms', snapshot_id, committed_at, operation, summary['added-records'], summary['total-records'] FROM lakehouse.gold.product_terms.snapshots
UNION ALL SELECT 'gold.product_month_metrics', snapshot_id, committed_at, operation, summary['added-records'], summary['total-records'] FROM lakehouse.gold.product_month_metrics.snapshots
UNION ALL SELECT 'meta.runs', snapshot_id, committed_at, operation, summary['added-records'], summary['total-records'] FROM lakehouse.meta.runs.snapshots
UNION ALL SELECT 'smoke.demo', snapshot_id, committed_at, operation, summary['added-records'], summary['total-records'] FROM lakehouse.smoke.demo.snapshots
ORDER BY 1, 3;

-- 4. Table de tracabilite
SELECT run_id, job, status_in_source, rows_source, rows_loaded, target_table, silver_run, loaded_at FROM lakehouse.meta.runs ORDER BY job;

-- 5. Recoupements chiffres
SELECT 'produits (silver)' AS metric, CAST(count(DISTINCT product_id) AS STRING) AS value FROM lakehouse.silver.reviews
UNION ALL SELECT 'somme des notes (silver)', CAST(sum(rating) AS STRING) FROM lakehouse.silver.reviews
UNION ALL SELECT 'somme des notes (profils mensuels)', CAST(sum(rating_sum) AS STRING) FROM lakehouse.gold.product_month_metrics
UNION ALL SELECT 'somme des tf (termes)', CAST(sum(tf) AS STRING) FROM lakehouse.gold.product_terms
UNION ALL SELECT 'termes distincts', CAST(count(DISTINCT term) AS STRING) FROM lakehouse.gold.product_terms;

-- 6. Recalcul du TF-IDF de deux termes du produit de reference B07WTXWC32
SELECT term, tf, df, n_products, tfidf, (1 + ln(tf)) * ln((n_products + 1) / (df + 1)) AS recalcul
FROM lakehouse.gold.product_terms WHERE product_id = 'B07WTXWC32' AND term IN ('crumbs', 'gap') ORDER BY term;
