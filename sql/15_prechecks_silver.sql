
-- Controles BLOQUANTS avant le chargement de silver.reviews.
-- Aucune ecriture dans les tables Iceberg.

CREATE OR REPLACE TEMPORARY VIEW f_ratings
USING text OPTIONS (path 'hdfs://namenode:8020/p05/silver/mid_r01000/ratings/ratings.tsv');

CREATE OR REPLACE TEMPORARY VIEW f_tokens
USING text OPTIONS (path 'hdfs://namenode:8020/p05/silver/mid_r01000/tokens/tokens.tsv');

CREATE OR REPLACE TEMPORARY VIEW f_splits
USING text OPTIONS (path 'hdfs://namenode:8020/p05/lakehouse_inputs/mid_r01000/splits.tsv');

CREATE OR REPLACE TEMPORARY VIEW v_ratings AS
SELECT split(value, '\t')[0] AS review_id,
       split(value, '\t')[1] AS product_id,
       split(value, '\t')[2] AS month,
       CAST(split(value, '\t')[3] AS DECIMAL(2,1)) AS rating
FROM f_ratings;

CREATE OR REPLACE TEMPORARY VIEW v_tokens AS
SELECT split(value, '\t')[0] AS review_id,
       split(value, '\t')[1] AS product_id,
       split(value, '\t')[2] AS tokens
FROM f_tokens;

CREATE OR REPLACE TEMPORARY VIEW v_splits AS
SELECT split(value, '\t')[0] AS review_id,
       split(value, '\t')[1] AS product_id,
       split(value, '\t')[2] AS split,
       split(value, '\t')[3] AS label3
FROM f_splits;

SELECT
    'PRECHECK_SILVER_OK' AS marqueur,

    coalesce(assert_true(c.n_ratings = 215877, 'Nombre ratings incorrect'), true) AS ok_ratings,
    coalesce(assert_true(c.n_tokens = 215877, 'Nombre tokens incorrect'), true) AS ok_tokens,
    coalesce(assert_true(c.n_splits = 215877, 'Nombre splits incorrect'), true) AS ok_splits,
    coalesce(assert_true(c.n_joined = 215877, 'Jointure incomplete ou multiple'), true) AS ok_join,

    coalesce(assert_true(c.n_product_diff = 0, 'product_id differents'), true) AS ok_product,

    coalesce(assert_true(c.n_bad_rating = 0, 'Note nulle ou hors limites'), true) AS ok_rating,
    coalesce(assert_true(c.n_bad_month = 0, 'Mois invalide'), true) AS ok_month,
    coalesce(assert_true(c.n_bad_split = 0, 'Split invalide'), true) AS ok_split,
    coalesce(assert_true(c.n_bad_label = 0, 'Label different de celui derive de la note'), true) AS ok_label,

    coalesce(assert_true(c.n_dup_ratings = 0, 'Doublons ratings'), true) AS ok_dup_ratings,
    coalesce(assert_true(c.n_dup_tokens = 0, 'Doublons tokens'), true) AS ok_dup_tokens,
    coalesce(assert_true(c.n_dup_splits = 0, 'Doublons splits'), true) AS ok_dup_splits,

    coalesce(assert_true(c.n_empty_ratings = 0, 'IDs vides ratings'), true) AS ok_empty_ratings,
    coalesce(assert_true(c.n_empty_tokens = 0, 'IDs vides tokens'), true) AS ok_empty_tokens,
    coalesce(assert_true(c.n_empty_splits = 0, 'IDs vides splits'), true) AS ok_empty_splits,

    coalesce(assert_true(c.n_train = 172043, 'Train incorrect'), true) AS ok_train,
    coalesce(assert_true(c.n_val = 24918, 'Validation incorrecte'), true) AS ok_val,
    coalesce(assert_true(c.n_test = 18916, 'Test incorrect'), true) AS ok_test,

    coalesce(assert_true(c.n_target = 0, 'La table silver.reviews n est pas vide'), true) AS ok_cible_vide,

    concat_ws(' | ',
        concat('ratings=', c.n_ratings),
        concat('tokens=', c.n_tokens),
        concat('splits=', c.n_splits),
        concat('joint=', c.n_joined),
        concat('train=', c.n_train),
        concat('val=', c.n_val),
        concat('test=', c.n_test),
        concat('cible=', c.n_target),
        concat('dup=', c.n_dup_ratings, '/', c.n_dup_tokens, '/', c.n_dup_splits),
        concat('IDs_vides=', c.n_empty_ratings, '/', c.n_empty_tokens, '/', c.n_empty_splits)
    ) AS detail

FROM (
    SELECT
        (SELECT count(*) FROM v_ratings) AS n_ratings,
        (SELECT count(*) FROM v_tokens) AS n_tokens,
        (SELECT count(*) FROM v_splits) AS n_splits,

        (SELECT count(*)
         FROM v_ratings r
         JOIN v_tokens t ON t.review_id = r.review_id
         JOIN v_splits s ON s.review_id = r.review_id) AS n_joined,

        (SELECT count(*)
         FROM v_ratings r
         JOIN v_tokens t ON t.review_id = r.review_id
         JOIN v_splits s ON s.review_id = r.review_id
         WHERE NOT (r.product_id <=> t.product_id)
            OR NOT (r.product_id <=> s.product_id)) AS n_product_diff,

        (SELECT count(*) FROM v_ratings
         WHERE rating IS NULL OR rating < 1.0 OR rating > 5.0) AS n_bad_rating,

        (SELECT count(*) FROM v_ratings
         WHERE month IS NULL OR NOT (month RLIKE '^[0-9]{4}-[0-9]{2}$')) AS n_bad_month,

        (SELECT count(*) FROM v_splits
         WHERE split IS NULL OR split NOT IN ('train', 'val', 'test')) AS n_bad_split,

        (SELECT count(*)
         FROM v_ratings r
         JOIN v_splits s ON s.review_id = r.review_id
         WHERE s.label3 IS NULL
            OR s.label3 <> CASE
                WHEN r.rating < 2.5 THEN 'low'
                WHEN r.rating < 3.5 THEN 'neutral'
                ELSE 'high'
            END) AS n_bad_label,

        (SELECT count(*) FROM v_splits WHERE split = 'train') AS n_train,
        (SELECT count(*) FROM v_splits WHERE split = 'val') AS n_val,
        (SELECT count(*) FROM v_splits WHERE split = 'test') AS n_test,

        (SELECT count(*) FROM lakehouse.silver.reviews) AS n_target,

        (SELECT count(*) - count(DISTINCT review_id) FROM v_ratings) AS n_dup_ratings,
        (SELECT count(*) - count(DISTINCT review_id) FROM v_tokens) AS n_dup_tokens,
        (SELECT count(*) - count(DISTINCT review_id) FROM v_splits) AS n_dup_splits,

        (SELECT count(*) FROM v_ratings
         WHERE review_id IS NULL OR trim(review_id) = ''
            OR product_id IS NULL OR trim(product_id) = '') AS n_empty_ratings,

        (SELECT count(*) FROM v_tokens
         WHERE review_id IS NULL OR trim(review_id) = ''
            OR product_id IS NULL OR trim(product_id) = '') AS n_empty_tokens,

        (SELECT count(*) FROM v_splits
         WHERE review_id IS NULL OR trim(review_id) = ''
            OR product_id IS NULL OR trim(product_id) = '') AS n_empty_splits
) c;
