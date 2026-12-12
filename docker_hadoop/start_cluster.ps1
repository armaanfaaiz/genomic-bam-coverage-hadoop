# ==============================================================================
# Start Docker Heterogeneous Apache Hadoop Cluster
# ==============================================================================

$dockerExe = if (Get-Command "docker" -ErrorAction SilentlyContinue) { "docker" } elseif (Test-Path "D:\Docker\Program\resources\bin\docker.exe") { "D:\Docker\Program\resources\bin\docker.exe" } else { "C:\Program Files\Docker\Docker\resources\bin\docker.exe" }
$composeExe = if (Get-Command "docker-compose" -ErrorAction SilentlyContinue) { "docker-compose" } elseif (Test-Path "D:\Docker\Program\resources\bin\docker-compose.exe") { "D:\Docker\Program\resources\bin\docker-compose.exe" } else { "C:\Program Files\Docker\Docker\resources\bin\docker-compose.exe" }

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  STARTING MULTI-NODE HADOOP 3.2.1 CLUSTER (DOCKER)" -ForegroundColor Cyan
Write-Host "  Heterogeneous Cluster: NameNode + DataNode + RM + 4 Workers (4/3/2/1 vCores)" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

try {
    $null = & $dockerExe ps 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[!] Docker Desktop is not running. Open Docker Desktop, wait for 'Engine running', then re-run." -ForegroundColor Yellow
        exit 1
    }
} catch {
    Write-Host "[!] Docker command failed. Ensure Docker Desktop is started." -ForegroundColor Red
    exit 1
}

Set-Location $PSScriptRoot
Write-Host "[*] Launching Hadoop Containers..." -ForegroundColor Yellow
& $composeExe up -d

Write-Host "`n[*] Waiting 20 seconds for HDFS DataNode and 4 YARN NodeManagers to register..." -ForegroundColor Yellow
Start-Sleep -Seconds 20

Write-Host "`n======================================================================" -ForegroundColor Green
Write-Host " HADOOP CLUSTER IS UP AND RUNNING!" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Green
Write-Host " YARN ResourceManager UI : http://localhost:8088" -ForegroundColor Cyan
Write-Host " HDFS NameNode UI        : http://localhost:9870" -ForegroundColor Cyan
Write-Host " Job History Server UI   : http://localhost:19888" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Green
Write-Host " To run native Java MapReduce A/B benchmark: .\run_ab_hadoop_benchmark.ps1`n" -ForegroundColor Yellow
