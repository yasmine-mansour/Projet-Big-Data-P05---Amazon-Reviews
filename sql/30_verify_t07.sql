-- sql/30_verify_t07.sql : recoupements entre les tables Iceberg et les effectifs independants obtenus avec wc -l.
-- T07 est ICI une proposition : a aligner sur le texte exact du cahier des charges.
SELECT 'T07_OK' AS marqueur,
       coalesce(assert_true((SELECT count(*) FROM lakehouse.silver.reviews) = 215877, 'silver.reviews : 215877'), true) AS ok_silver,
       coalesce(assert_true((SELECT count(*) FROM lakehouse.gold.product_terms) = 1258958, 'product_terms : 1258958'), true) AS ok_terms,
       coalesce(assert_true((SELECT count(*) FROM lakehouse.gold.product_month_metrics) = 72950, 'product_month_metrics : 72950'), true) AS ok_months,
       coalesce(assert_true((SELECT sum(n_reviews) FROM lakehouse.gold.product_month_metrics) = (SELECT count(*) FROM lakehouse.silver.reviews),
                            'somme des avis par mois differente du nombre d avis du silver'), true) AS ok_avis,
       coalesce(assert_true((SELECT count(DISTINCT product_id) FROM lakehouse.gold.product_terms) = (SELECT count(DISTINCT product_id) FROM lakehouse.silver.reviews),
                            'produits des termes differents de ceux du silver'), true) AS ok_produits_termes,
       coalesce(assert_true((SELECT count(DISTINCT product_id) FROM lakehouse.gold.product_month_metrics) = (SELECT count(DISTINCT product_id) FROM lakehouse.silver.reviews),
                            'produits des profils mensuels differents de ceux du silver'), true) AS ok_produits_mois,
       coalesce(assert_true((SELECT sum(tf) FROM lakehouse.gold.product_terms) =
                            (SELECT sum(CASE WHEN tokens = '' THEN 0 ELSE size(split(tokens, ' ')) END) FROM lakehouse.silver.reviews),
                            'somme des tf (MR2) differente du nombre de jetons du silver'), true) AS ok_jetons,
       coalesce(assert_true((SELECT count(*) FROM lakehouse.silver.reviews WHERE split = 'val' AND label3 = 'low') = 3989, 'val low : 3989'), true) AS ok_val_low,
       coalesce(assert_true((SELECT count(*) FROM lakehouse.silver.reviews WHERE split = 'val' AND label3 = 'neutral') = 1319, 'val neutral : 1319'), true) AS ok_val_neutral,
       coalesce(assert_true((SELECT count(*) FROM lakehouse.silver.reviews WHERE split = 'val' AND label3 = 'high') = 19610, 'val high : 19610'), true) AS ok_val_high,
       coalesce(assert_true((SELECT count(*) FROM lakehouse.smoke.demo) = 2, 'smoke.demo doit etre inchangee (2 lignes)'), true) AS ok_smoke_inchange;

-- Instantanes (preuve de versionnement) : une ligne par table chargee.
SELECT 'silver.reviews' AS table_name, snapshot_id, operation FROM lakehouse.silver.reviews.snapshots
UNION ALL SELECT 'gold.product_terms', snapshot_id, operation FROM lakehouse.gold.product_terms.snapshots
UNION ALL SELECT 'gold.product_month_metrics', snapshot_id, operation FROM lakehouse.gold.product_month_metrics.snapshots
UNION ALL SELECT 'meta.runs', snapshot_id, operation FROM lakehouse.meta.runs.snapshots;
