# Rassemble les preuves de 7A dans un NOUVEAU fichier docs\evidence\7a_evidence_<horodatage>.txt.
# LECTURE SEULE : aucune table Iceberg ni aucun fichier HDFS n'est modifie. Refuse d'ecraser un fichier existant.
Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force -Path "docs\evidence" | Out-Null
$stamp = Get-Date -Format "yyyyMMddTHHmmss"
$out = "docs\evidence\7a_evidence_$stamp.txt"
if (Test-Path $out) { Write-Host "ECHEC : $out existe deja" -ForegroundColor Red; exit 2 }

function Add-Section([string]$Title, $Body) {
    Add-Content -Path $out -Value "`n===== $Title =====" -Encoding utf8
    Add-Content -Path $out -Value (($Body | Out-String).TrimEnd()) -Encoding utf8
}

Add-Section "1. Git (derniers commits et etat)" (@(git log --oneline -8) + @(git status --short))
Add-Section "2. Empreintes SHA256 des fichiers SQL" (Get-ChildItem "sql\*.sql" | Get-FileHash -Algorithm SHA256 | ForEach-Object { "{0}  {1}" -f $_.Hash, (Split-Path $_.Path -Leaf) })
Add-Section "3. Conteneurs" (docker compose --profile lakehouse ps 2>&1)
Add-Section "4a. Journaux de 7A (logs\)" (Get-ChildItem "logs\7a_*.log" | Sort-Object Name | ForEach-Object { "{0}  {1} octets" -f $_.Name, $_.Length })
Add-Section "4b. Marqueurs de succes trouves dans les journaux" (Select-String -Path "logs\7a_*.log" -Pattern "DDL_7A_OK|PRECHECK_[A-Z_]+_OK|LOAD_[A-Z_]+_OK|T07_OK" | ForEach-Object { "{0} : {1}" -f $_.Filename, $_.Line.Trim() })
Add-Section "5a. HDFS : /p05" (docker compose exec -T namenode hdfs dfs -ls /p05 2>&1)
Add-Section "5b. HDFS : entrees du Lakehouse" (docker compose exec -T namenode hdfs dfs -ls /p05/lakehouse_inputs/mid_r01000 2>&1)
Add-Section "5c. splits.tsv : nombre de lignes (wc -l)" (docker compose exec -T namenode sh -c 'hdfs dfs -cat /p05/lakehouse_inputs/mid_r01000/splits.tsv | wc -l' 2>&1)
$srcFiles = @(
    "/p05/silver/mid_r01000/ratings/ratings.tsv",
    "/p05/silver/mid_r01000/tokens/tokens.tsv",
    "/p05/gold/mr1_product_tf/run_mid_001/part-r-00000",
    "/p05/gold/mr2_product_tfidf/run_mid_001/part-r-00000",
    "/p05/gold/mr3_product_month/run_mid_001/part-r-00000"
)
$counts = foreach ($f in $srcFiles) {
    $n = docker compose exec -T namenode sh -c "hdfs dfs -cat $f | wc -l" 2>&1
    "{0}  {1}" -f $f, (($n | Out-String).Trim())
}
Add-Section "5d. Effectifs independants des sources (wc -l ; attendu : 215877, 215877, 1258958, 1258958, 72950)" $counts
Add-Section "5e. Taille des tables dans l'entrepot" (docker compose exec -T namenode sh -c 'hdfs dfs -du -s -h /p05/warehouse/*' 2>&1)

$noise = 'loading settings|Ivy Default Cache|The jars for the packages|added as a dependency|resolving dependencies|confs:|found org|resolution report|modules in use|^\s*\||^\s*-+$|retrieving|artifacts copied|WARN|Setting default log level|To adjust logging|Spark Web UI|Spark master|Time taken'
$sql = docker compose --profile lakehouse exec -T spark /opt/spark/bin/spark-sql --properties-file /opt/p05/conf/spark-iceberg.conf --conf spark.sql.shuffle.partitions=8 -f /opt/p05/sql/50_evidence_7a.sql 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch $noise }
Add-Section "6. Requetes Iceberg en lecture seule (sql\50_evidence_7a.sql)" $sql
Add-Section "7. Memoire des conteneurs" (docker stats --no-stream --format "table {{.Name}}\t{{.MemUsage}}" 2>&1)
Write-Host "Preuves ecrites dans $out" -ForegroundColor Green
