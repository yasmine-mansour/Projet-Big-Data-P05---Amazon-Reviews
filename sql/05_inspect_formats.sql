-- sql/05_inspect_formats.sql : LECTURE SEULE. Aucune table n'est creee, aucune donnee n'est ecrite.
CREATE OR REPLACE TEMPORARY VIEW f_ratings USING text OPTIONS (path 'hdfs://namenode:8020/p05/silver/mid_r01000/ratings/ratings.tsv');
CREATE OR REPLACE TEMPORARY VIEW f_tokens USING text OPTIONS (path 'hdfs://namenode:8020/p05/silver/mid_r01000/tokens/tokens.tsv');
CREATE OR REPLACE TEMPORARY VIEW f_mr1 USING text OPTIONS (path 'hdfs://namenode:8020/p05/gold/mr1_product_tf/run_mid_001/part-r-00000');
CREATE OR REPLACE TEMPORARY VIEW f_mr2 USING text OPTIONS (path 'hdfs://namenode:8020/p05/gold/mr2_product_tfidf/run_mid_001/part-r-00000');
CREATE OR REPLACE TEMPORARY VIEW f_mr3 USING text OPTIONS (path 'hdfs://namenode:8020/p05/gold/mr3_product_month/run_mid_001/part-r-00000');

-- 1. Nombre de colonnes par ligne (separateur TAB) et nombre de lignes, pour chaque fichier.
SELECT 'ratings' AS fichier, size(split(value, '\t')) AS n_colonnes, count(*) AS n_lignes FROM f_ratings GROUP BY 1, 2
UNION ALL SELECT 'tokens', size(split(value, '\t')), count(*) FROM f_tokens GROUP BY 1, 2
UNION ALL SELECT 'mr1', size(split(value, '\t')), count(*) FROM f_mr1 GROUP BY 1, 2
UNION ALL SELECT 'mr2', size(split(value, '\t')), count(*) FROM f_mr2 GROUP BY 1, 2
UNION ALL SELECT 'mr3', size(split(value, '\t')), count(*) FROM f_mr3 GROUP BY 1, 2
ORDER BY 1, 2;

-- 2. Trois lignes brutes de chaque fichier de notes et de sorties MapReduce (pas de texte d'avis).
SELECT 'ratings' AS fichier, value AS ligne FROM f_ratings LIMIT 3;
SELECT 'mr1' AS fichier, value AS ligne FROM f_mr1 LIMIT 3;
SELECT 'mr2' AS fichier, value AS ligne FROM f_mr2 LIMIT 3;
SELECT 'mr3' AS fichier, value AS ligne FROM f_mr3 LIMIT 3;

-- 3. Fichier des jetons : structure seulement (le contenu des avis n'est pas affiche).
SELECT split(value, '\t')[0] AS col0, split(value, '\t')[1] AS col1, size(split(value, '\t')) AS n_colonnes, length(value) AS longueur_ligne FROM f_tokens LIMIT 3;
