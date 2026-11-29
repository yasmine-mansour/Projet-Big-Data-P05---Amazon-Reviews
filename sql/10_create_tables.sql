-- sql/10_create_tables.sql : espaces de noms et tables de la session 7A.
-- IDEMPOTENT (IF NOT EXISTS). Ne touche PAS a lakehouse.smoke.
CREATE NAMESPACE IF NOT EXISTS lakehouse.silver;
CREATE NAMESPACE IF NOT EXISTS lakehouse.gold;
CREATE NAMESPACE IF NOT EXISTS lakehouse.meta;

CREATE TABLE IF NOT EXISTS lakehouse.silver.reviews (
  review_id  STRING COMMENT 'cle d avis (hachage tronque) - aucun identifiant utilisateur',
  product_id STRING COMMENT 'parent_asin',
  split      STRING COMMENT 'train, val ou test (decoupage par produit)',
  month      STRING COMMENT 'AAAA-MM',
  rating     DECIMAL(2,1) COMMENT 'etoiles de 1.0 a 5.0',
  label3     STRING COMMENT 'low, neutral ou high (derive de la note)',
  tokens     STRING COMMENT 'jetons nettoyes separes par des espaces',
  silver_run STRING COMMENT 'lot silver source'
) USING iceberg;

CREATE TABLE IF NOT EXISTS lakehouse.gold.product_terms (
  product_id STRING,
  term       STRING,
  tf         BIGINT COMMENT 'frequence brute du terme dans les avis du produit',
  df         BIGINT COMMENT 'nombre de produits contenant le terme',
  n_products BIGINT COMMENT 'N : nombre de produits du lot',
  tfidf      DOUBLE COMMENT '(1 + ln(tf)) * ln((N + 1) / (df + 1))',
  mr_run     STRING,
  silver_run STRING
) USING iceberg;

CREATE TABLE IF NOT EXISTS lakehouse.gold.product_month_metrics (
  product_id  STRING,
  month       STRING COMMENT 'AAAA-MM ; un mois sans avis est absent',
  n_reviews   BIGINT,
  rating_sum  DECIMAL(12,1) COMMENT 'somme des etoiles (en etoiles, pas en dixiemes)',
  rating_mean DOUBLE,
  n_low       BIGINT COMMENT 'notes 1 et 2',
  n_neutral   BIGINT COMMENT 'note 3',
  n_high      BIGINT COMMENT 'notes 4 et 5',
  mr_run      STRING,
  silver_run  STRING
) USING iceberg;

CREATE TABLE IF NOT EXISTS lakehouse.meta.runs (
  run_id           STRING,
  job              STRING,
  source_path      STRING,
  status_in_source STRING COMMENT 'statut copie du manifeste du job',
  rows_source      BIGINT,
  rows_loaded      BIGINT,
  target_table     STRING,
  silver_run       STRING,
  loaded_at        TIMESTAMP,
  note             STRING
) USING iceberg;

SHOW TABLES IN lakehouse.silver;
SHOW TABLES IN lakehouse.gold;
SHOW TABLES IN lakehouse.meta;
SHOW TABLES IN lakehouse.smoke;

SELECT 'DDL_7A_OK' AS marqueur,
       (SELECT count(*) FROM lakehouse.silver.reviews) AS n_silver_reviews,
       (SELECT count(*) FROM lakehouse.gold.product_terms) AS n_terms,
       (SELECT count(*) FROM lakehouse.gold.product_month_metrics) AS n_months,
       (SELECT count(*) FROM lakehouse.meta.runs) AS n_runs,
       (SELECT count(*) FROM lakehouse.smoke.demo) AS n_smoke_inchange;
