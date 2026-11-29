-- sql/27_prechecks_months.sql : controles BLOQUANTS avant gold.product_month_metrics (aucune ecriture).
-- Recalcule MR3 depuis silver.reviews et compare, ce qui prouve aussi l'unite de rating_sum.
CREATE OR REPLACE TEMPORARY VIEW f_mr3 USING text OPTIONS (path 'hdfs://namenode:8020/p05/gold/mr3_product_month/run_mid_001/part-r-00000');

CREATE OR REPLACE TEMPORARY VIEW v_mr3 AS
SELECT split(value, '\t')[0] AS product_id, split(value, '\t')[1] AS month,
       CAST(split(value, '\t')[2] AS BIGINT) AS n_reviews, CAST(split(value, '\t')[3] AS DECIMAL(12,1)) AS rating_sum,
       CAST(split(value, '\t')[4] AS DOUBLE) AS rating_mean, CAST(split(value, '\t')[5] AS BIGINT) AS low,
       CAST(split(value, '\t')[6] AS BIGINT) AS neutral, CAST(split(value, '\t')[7] AS BIGINT) AS high
FROM f_mr3;

SELECT 'PRECHECK_MONTHS_OK' AS marqueur,
       coalesce(assert_true(c.n_mr3 = 72950, 'MR3 : 72950 lignes attendues'), true) AS ok_lignes,
       coalesce(assert_true(c.n_distinct = 72950, 'couples (produit, mois) en double'), true) AS ok_unique,
       coalesce(assert_true(c.n_null_keys = 0, 'product_id ou month NULL'), true) AS ok_keys,
       coalesce(assert_true(c.sum_n = 215877, 'somme des n_reviews attendue : 215877'), true) AS ok_somme_avis,
       coalesce(assert_true(c.n_class_bad = 0, 'low + neutral + high different de n_reviews'), true) AS ok_classes,
       coalesce(assert_true(c.n_mean_bad = 0, 'rating_mean different de rating_sum / n_reviews (tolerance 1e-6)'), true) AS ok_moyenne,
       coalesce(assert_true(c.n_range_bad = 0, 'mois invalide, effectif nul ou moyenne hors 1-5'), true) AS ok_plages,
       coalesce(assert_true(c.sum_ratings_mr3 = c.sum_ratings_silver, 'somme des notes MR3 differente de celle du silver : unite de rating_sum a revoir'), true) AS ok_unite_rating_sum,
       coalesce(assert_true(c.n_diff = 0, 'MR3 different du recalcul SQL depuis silver.reviews'), true) AS ok_recalcul,
       coalesce(assert_true(c.n_target = 0, 'gold.product_month_metrics doit etre vide avant le chargement'), true) AS ok_cible_vide,
       concat_ws(' | ', concat('mr3=', c.n_mr3), concat('somme_avis=', c.sum_n), concat('somme_notes_mr3=', c.sum_ratings_mr3),
                 concat('somme_notes_silver=', c.sum_ratings_silver), concat('ecarts=', c.n_diff)) AS detail
FROM (
    SELECT
    (SELECT count(*) FROM v_mr3) AS n_mr3,
    (SELECT count(*) FROM (SELECT DISTINCT product_id, month FROM v_mr3)) AS n_distinct,
    (SELECT count(*) FROM v_mr3
     WHERE product_id IS NULL OR product_id = '' OR month IS NULL OR month = '') AS n_null_keys,
    (SELECT sum(n_reviews) FROM v_mr3) AS sum_n,
    (SELECT count(*) FROM v_mr3
     WHERE low IS NULL OR neutral IS NULL OR high IS NULL
        OR low + neutral + high <> n_reviews) AS n_class_bad,
        (SELECT count(*) FROM v_mr3
     WHERE n_reviews IS NULL OR n_reviews < 1 OR rating_sum IS NULL
        OR rating_mean IS NULL
        OR abs(rating_mean - CAST(rating_sum AS DOUBLE) /
            CASE WHEN n_reviews > 0 THEN n_reviews ELSE 1 END) > 0.000001) AS n_mean_bad,
    (SELECT count(*) FROM v_mr3
     WHERE product_id IS NULL OR product_id = ''
        OR month IS NULL OR NOT (month RLIKE '^[0-9]{4}-(0[1-9]|1[0-2])$')
        OR n_reviews IS NULL OR n_reviews < 1
        OR rating_sum IS NULL OR rating_sum < n_reviews OR rating_sum > 5 * n_reviews
        OR rating_mean IS NULL OR rating_mean < 1.0 OR rating_mean > 5.0
        OR low IS NULL OR neutral IS NULL OR high IS NULL
        OR low < 0 OR neutral < 0 OR high < 0) AS n_range_bad,
    (SELECT sum(rating_sum) FROM v_mr3) AS sum_ratings_mr3,
    (SELECT sum(rating) FROM lakehouse.silver.reviews) AS sum_ratings_silver,
    (SELECT count(*) FROM (
        SELECT product_id, month, count(*) AS n, sum(rating) AS s,
               sum(CASE WHEN label3 = 'low' THEN 1 ELSE 0 END) AS lo,
               sum(CASE WHEN label3 = 'neutral' THEN 1 ELSE 0 END) AS ne,
               sum(CASE WHEN label3 = 'high' THEN 1 ELSE 0 END) AS hi
        FROM lakehouse.silver.reviews
        GROUP BY product_id, month
    ) a
    FULL OUTER JOIN v_mr3 b
      ON a.product_id = b.product_id AND a.month = b.month
    WHERE a.product_id IS NULL OR b.product_id IS NULL
       OR a.n <> b.n_reviews OR a.s <> b.rating_sum
       OR a.lo <> b.low OR a.ne <> b.neutral OR a.hi <> b.high) AS n_diff,
    (SELECT count(*) FROM lakehouse.gold.product_month_metrics) AS n_target) c;
