-- sql/20_load_silver.sql : charge lakehouse.silver.reviews (a lancer UNIQUEMENT apres PRECHECK_SILVER_OK).
CREATE OR REPLACE TEMPORARY VIEW f_ratings USING text OPTIONS (path 'hdfs://namenode:8020/p05/silver/mid_r01000/ratings/ratings.tsv');
CREATE OR REPLACE TEMPORARY VIEW f_tokens  USING text OPTIONS (path 'hdfs://namenode:8020/p05/silver/mid_r01000/tokens/tokens.tsv');
CREATE OR REPLACE TEMPORARY VIEW f_splits  USING text OPTIONS (path 'hdfs://namenode:8020/p05/lakehouse_inputs/mid_r01000/splits.tsv');

CREATE OR REPLACE TEMPORARY VIEW v_ratings AS
SELECT split(value, '\t')[0] AS review_id, split(value, '\t')[1] AS product_id, split(value, '\t')[2] AS month,
       CAST(split(value, '\t')[3] AS DECIMAL(2,1)) AS rating
FROM f_ratings;

CREATE OR REPLACE TEMPORARY VIEW v_tokens AS
SELECT split(value, '\t')[0] AS review_id, split(value, '\t')[1] AS product_id, split(value, '\t')[2] AS tokens
FROM f_tokens;

CREATE OR REPLACE TEMPORARY VIEW v_splits AS
SELECT split(value, '\t')[0] AS review_id, split(value, '\t')[1] AS product_id,
       split(value, '\t')[2] AS split, split(value, '\t')[3] AS label3
FROM f_splits;

INSERT INTO lakehouse.silver.reviews
SELECT r.review_id, r.product_id, s.split, r.month, r.rating,
       CASE WHEN r.rating < 2.5 THEN 'low' WHEN r.rating < 3.5 THEN 'neutral' ELSE 'high' END,
       t.tokens, 'mid_r01000'
FROM v_ratings r
JOIN v_tokens t ON t.review_id = r.review_id
JOIN v_splits s ON s.review_id = r.review_id;

SELECT 'LOAD_SILVER_OK' AS marqueur,
       coalesce(assert_true(count(*) = 215877, 'silver.reviews : 215877 lignes attendues apres chargement'), true) AS ok_lignes,
       coalesce(assert_true(count(DISTINCT review_id) = 215877, 'review_id doit etre unique'), true) AS ok_unique,
       coalesce(assert_true(count(DISTINCT product_id) = 9538, '9538 produits attendus'), true) AS ok_produits
FROM lakehouse.silver.reviews;
