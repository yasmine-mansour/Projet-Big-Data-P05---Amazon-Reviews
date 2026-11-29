-- sql/26_load_terms.sql : charge lakehouse.gold.product_terms depuis MR2 (apres PRECHECK_TERMS_OK uniquement).
CREATE OR REPLACE TEMPORARY VIEW f_mr2 USING text OPTIONS (path 'hdfs://namenode:8020/p05/gold/mr2_product_tfidf/run_mid_001/part-r-00000');

CREATE OR REPLACE TEMPORARY VIEW v_mr2 AS
SELECT split(value, '\t')[0] AS product_id, split(value, '\t')[1] AS term,
       CAST(split(value, '\t')[2] AS BIGINT) AS tf, CAST(split(value, '\t')[3] AS BIGINT) AS df,
       CAST(split(value, '\t')[4] AS BIGINT) AS n_products, CAST(split(value, '\t')[5] AS DOUBLE) AS tfidf
FROM f_mr2;

INSERT INTO lakehouse.gold.product_terms
SELECT product_id, term, tf, df, n_products, tfidf, 'run_mid_001', 'mid_r01000' FROM v_mr2;

SELECT 'LOAD_TERMS_OK' AS marqueur,
       coalesce(assert_true(count(*) = 1258958, 'product_terms : 1258958 lignes attendues apres chargement'), true) AS ok_lignes,
       coalesce(assert_true(sum(tf) = 4108015, 'somme des tf attendue : 4108015'), true) AS ok_tf,
       coalesce(assert_true(count(DISTINCT product_id) = 9538, '9538 produits attendus'), true) AS ok_produits
FROM lakehouse.gold.product_terms;
