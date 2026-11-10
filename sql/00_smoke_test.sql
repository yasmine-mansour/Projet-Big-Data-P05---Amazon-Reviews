CREATE NAMESPACE IF NOT EXISTS lakehouse.smoke;
CREATE TABLE IF NOT EXISTS lakehouse.smoke.demo (id INT, label STRING) USING iceberg;
INSERT INTO lakehouse.smoke.demo VALUES (1, 'ok'), (2, 'iceberg');
SELECT * FROM lakehouse.smoke.demo;
SELECT snapshot_id, operation FROM lakehouse.smoke.demo.snapshots;
