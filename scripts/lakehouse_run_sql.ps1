# Lance un fichier de sql\ dans le conteneur Spark, garde le journal dans logs\ et ECHOUE si le marqueur attendu est absent.
# Usage : powershell -ExecutionPolicy Bypass -File scripts\lakehouse_run_sql.ps1 -SqlFile 15_prechecks_silver.sql -Expect PRECHECK_SILVER_OK
param(
    [Parameter(Mandatory = $true)][string]$SqlFile,
    [string]$Expect = "",
    [int]$Tail = 30
)
Set-Location (Split-Path -Parent $PSScriptRoot)
$sqlPath = Join-Path "sql" $SqlFile
if (-not (Test-Path $sqlPath)) {
    Write-Host "ECHEC : $sqlPath introuvable" -ForegroundColor Red
    exit 2
}
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
$stamp = Get-Date -Format "yyyyMMddTHHmmss"
$name = [System.IO.Path]::GetFileNameWithoutExtension($SqlFile)
$log = "logs\7a_${stamp}_${name}.log"
$cmd = "docker compose --profile lakehouse exec -T spark /opt/spark/bin/spark-sql --properties-file /opt/p05/conf/spark-iceberg.conf --conf spark.sql.shuffle.partitions=8 -f /opt/p05/sql/$SqlFile > $log 2>&1"
cmd /c $cmd
$code = $LASTEXITCODE
$text = Get-Content -Path $log -Raw -ErrorAction SilentlyContinue
if ($null -eq $text) { $text = "" }
$failed = ($code -ne 0) -or ($text -match "Error in query") -or ($text -match "AnalysisException") -or ($text -match "RuntimeException")
if ($Expect -ne "" -and -not $text.Contains($Expect)) { $failed = $true }
Write-Host "---- fin du journal : $log ----"
Get-Content -Path $log -Tail $Tail
if ($failed) {
    Write-Host "ECHEC : code de sortie=$code ; marqueur attendu '$Expect' absent ou erreur detectee. NE PASSE PAS A L'ETAPE SUIVANTE." -ForegroundColor Red
    exit 1
}
Write-Host "SUCCES : $SqlFile (code=$code, marqueur '$Expect' present)" -ForegroundColor Green
exit 0
