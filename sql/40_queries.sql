-- sql/40_queries.sql : trois requetes reproductibles (ORDER BY avec departage). Aucun identifiant utilisateur.
-- Produit de reference : le produit le plus commente (au moins 20 avis), departage par identifiant.

-- Q1 : les 10 termes les plus caracteristiques (TF-IDF) du produit de reference.
SELECT t.product_id, t.term, t.tf, t.df, t.tfidf
FROM lakehouse.gold.product_terms t
JOIN (SELECT product_id FROM lakehouse.silver.reviews GROUP BY product_id HAVING count(*) >= 20
      ORDER BY count(*) DESC, product_id LIMIT 1) p ON p.product_id = t.product_id
ORDER BY t.tfidf DESC, t.term
LIMIT 10;

-- Q2 : profil mensuel du meme produit (12 premiers mois).
SELECT m.product_id, m.month, m.n_reviews, m.rating_mean, m.n_low, m.n_neutral, m.n_high
FROM lakehouse.gold.product_month_metrics m
JOIN (SELECT product_id FROM lakehouse.silver.reviews GROUP BY product_id HAVING count(*) >= 20
      ORDER BY count(*) DESC, product_id LIMIT 1) p ON p.product_id = m.product_id
ORDER BY m.month
LIMIT 12;

-- Q3 : repartition des classes par jeu.
SELECT split, label3, count(*) AS n
FROM lakehouse.silver.reviews
GROUP BY split, label3
ORDER BY split, label3;
