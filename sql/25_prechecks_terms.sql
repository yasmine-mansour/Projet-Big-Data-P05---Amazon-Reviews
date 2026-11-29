-- sql/25_prechecks_terms.sql : controles BLOQUANTS avant le chargement de gold.product_terms (aucune ecriture).
-- Necessite silver.reviews deja chargee.
CREATE OR REPLACE TEMPORARY VIEW f_mr1 USING text OPTIONS (path 'hdfs://namenode:8020/p05/gold/mr1_product_tf/run_mid_001/part-r-00000');
CREATE OR REPLACE TEMPORARY VIEW f_mr2 USING text OPTIONS (path 'hdfs://namenode:8020/p05/gold/mr2_product_tfidf/run_mid_001/part-r-00000');

CREATE OR REPLACE TEMPORARY VIEW v_mr1 AS
SELECT split(value, '\t')[0] AS product_id, split(value, '\t')[1] AS term, CAST(split(value, '\t')[2] AS BIGINT) AS tf
FROM f_mr1;

CREATE OR REPLACE TEMPORARY VIEW v_mr2 AS
SELECT split(value, '\t')[0] AS product_id, split(value, '\t')[1] AS term,
       CAST(split(value, '\t')[2] AS BIGINT) AS tf, CAST(split(value, '\t')[3] AS BIGINT) AS df,
       CAST(split(value, '\t')[4] AS BIGINT) AS n_products, CAST(split(value, '\t')[5] AS DOUBLE) AS tfidf
FROM f_mr2;

SELECT 'PRECHECK_TERMS_OK' AS marqueur,
       coalesce(assert_true(c.n_mr1 = 1258958, 'MR1 : 1258958 lignes attendues'), true) AS ok_mr1,
       coalesce(assert_true(c.n_mr2 = 1258958, 'MR2 : 1258958 lignes attendues'), true) AS ok_mr2,
              coalesce(assert_true(c.n_distinct_mr2 = 1258958, 'MR2 : couples (produit, terme) en double'), true) AS ok_unique_mr2,
       coalesce(assert_true(c.n_distinct_mr1 = 1258958, 'MR1 : couples (produit, terme) en double'), true) AS ok_unique_mr1,
       coalesce(assert_true(c.n_tf_equal = 1258958, 'MR1 et MR2 doivent avoir les memes couples avec le meme tf'), true) AS ok_tf,
       coalesce(assert_true(c.sum_tf = 4108015, 'somme des tf attendue : 4108015'), true) AS ok_somme_tf,
       coalesce(assert_true(c.n_products_mr1 = 9538, '9538 produits attendus dans MR1'), true) AS ok_produits,
       coalesce(assert_true(c.n_product_set_diff = 0, 'ensemble de produits different entre silver.reviews et MR1'), true) AS ok_ensemble,
       coalesce(assert_true(c.n_distinct_n = 1 AND c.min_n = 9538, 'N doit valoir 9538 partout'), true) AS ok_N,
       coalesce(assert_true(c.max_tfidf_err < 0.000001, 'tfidf different du recalcul SQL (tolerance 1e-6)'), true) AS ok_tfidf,
       coalesce(assert_true(c.n_df_mismatch = 0, 'df different du nombre de produits recalcule depuis MR1'), true) AS ok_df,
       coalesce(assert_true(c.n_range_bad = 0, 'valeur hors plage (tf, df, tfidf)'), true) AS ok_plages,
       coalesce(assert_true(c.n_target = 0, 'gold.product_terms doit etre vide avant le chargement'), true) AS ok_cible_vide,
       concat_ws(' | ', concat('mr1=', c.n_mr1), concat('mr2=', c.n_mr2), concat('somme_tf_mr1=', c.sum_tf),
                 concat('somme_jetons_silver=', c.sum_tokens_silver), concat('erreur_max_tfidf=', c.max_tfidf_err)) AS detail
FROM (
  SELECT
    (SELECT count(*) FROM v_mr1) AS n_mr1,
    (SELECT count(*) FROM v_mr2) AS n_mr2,
    (SELECT count(*) FROM (SELECT DISTINCT product_id, term FROM v_mr2)) AS n_distinct_mr2,
    (SELECT count(*) FROM (SELECT DISTINCT product_id, term FROM v_mr1)) AS n_distinct_mr1,
    (SELECT count(*) FROM v_mr1 a JOIN v_mr2 b ON a.product_id = b.product_id AND a.term = b.term AND a.tf = b.tf) AS n_tf_equal,
    (SELECT sum(tf) FROM v_mr1) AS sum_tf,
    (SELECT count(DISTINCT product_id) FROM v_mr1) AS n_products_mr1,
    (SELECT count(*) FROM (SELECT DISTINCT product_id FROM lakehouse.silver.reviews) s
       FULL OUTER JOIN (SELECT DISTINCT product_id FROM v_mr1) m ON s.product_id = m.product_id
       WHERE s.product_id IS NULL OR m.product_id IS NULL) AS n_product_set_diff,
    (SELECT count(DISTINCT n_products) FROM v_mr2) AS n_distinct_n,
    (SELECT min(n_products) FROM v_mr2) AS min_n,
    (SELECT max(abs(
    tfidf - (1 + ln(CAST(tf AS DOUBLE))) *
    ln((CAST(n_products AS DOUBLE) + 1.0) /
       (CAST(df AS DOUBLE) + 1.0))
)) FROM v_mr2) AS max_tfidf_err,
    (SELECT count(*) FROM v_mr2 a JOIN (SELECT term, count(*) AS df_calc FROM v_mr1 GROUP BY term) d ON d.term = a.term
       WHERE a.df <> d.df_calc) AS n_df_mismatch,
    (SELECT count(*) FROM v_mr2 WHERE tf IS NULL OR df IS NULL OR tfidf IS NULL OR tf < 1 OR df < 1 OR df > n_products OR tfidf < 0) AS n_range_bad,
    (SELECT sum(CASE WHEN tokens = '' THEN 0 ELSE size(split(tokens, ' ')) END) FROM lakehouse.silver.reviews) AS sum_tokens_silver,
    (SELECT count(*) FROM lakehouse.gold.product_terms) AS n_target
) c;
