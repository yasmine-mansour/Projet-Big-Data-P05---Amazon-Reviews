
-- sql/40_queries.sql : trois requetes reproductibles.
-- Produit de reference : le produit ayant le plus d'avis (au moins 20),
-- departage par identifiant. Aucun identifiant utilisateur.

-- Q1 : les 10 termes les plus caracteristiques (TF-IDF).
WITH product_counts AS (
    SELECT product_id, COUNT(*) AS n_reviews
    FROM lakehouse.silver.reviews
    GROUP BY product_id
),
reference_product AS (
    SELECT product_id
    FROM product_counts
    WHERE n_reviews >= 20
    ORDER BY n_reviews DESC, product_id
    LIMIT 1
)
SELECT t.product_id, t.term, t.tf, t.df, t.tfidf
FROM lakehouse.gold.product_terms t
JOIN reference_product p ON p.product_id = t.product_id
ORDER BY t.tfidf DESC, t.term
LIMIT 10;

-- Q2 : profil mensuel du meme produit (12 premiers mois).
WITH product_counts AS (
    SELECT product_id, COUNT(*) AS n_reviews
    FROM lakehouse.silver.reviews
    GROUP BY product_id
),
reference_product AS (
    SELECT product_id
    FROM product_counts
    WHERE n_reviews >= 20
    ORDER BY n_reviews DESC, product_id
    LIMIT 1
)
SELECT m.product_id, m.month, m.n_reviews, m.rating_mean,
       m.n_low, m.n_neutral, m.n_high
FROM lakehouse.gold.product_month_metrics m
JOIN reference_product p ON p.product_id = m.product_id
ORDER BY m.month
LIMIT 12;

-- Q3 : repartition des classes par jeu.
SELECT split, label3, COUNT(*) AS n
FROM lakehouse.silver.reviews
GROUP BY split, label3
ORDER BY split, label3;
