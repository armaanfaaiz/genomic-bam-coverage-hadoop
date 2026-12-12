# ==============================================================================
# Automated A/B Native Java MapReduce Benchmark on Heterogeneous Docker YARN
# Compiles BamCoverageMapper + HeterogeneousBucketPartitioner + LongSumReducer +
# BamCoverageReducer into bam-coverage-mr.jar and compares Static vs Adaptive
# across 4 uneven YARN NodeManagers (3584/2560/1792/896 MB & 4/3/2/1 vCores).
# ==============================================================================

param (
    [string]$InputSamPath = "/workspace/data/synthetic_alignments.sam"
)

$dockerExe = if (Get-Command "docker" -ErrorAction SilentlyContinue) { "docker" } elseif (Test-Path "D:\Docker\Program\resources\bin\docker.exe") { "D:\Docker\Program\resources\bin\docker.exe" } else { "C:\Program Files\Docker\Docker\resources\bin\docker.exe" }

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  HETEROGENEOUS HADOOP 3.2.1 YARN - NATIVE JAVA MAPREDUCE A/B TEST" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

$null = & $dockerExe ps 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[!] Docker Desktop is not running. Run .\start_cluster.ps1 after opening Docker Desktop." -ForegroundColor Red
    exit 1
}

Write-Host "[1/4] Compiling native Java MapReduce JAR inside hadoop-namenode..." -ForegroundColor Yellow
& $dockerExe exec -i hadoop-namenode bash -c 'mkdir -p /tmp/mr_build && rm -rf /tmp/mr_build/* && javac -cp $(hadoop classpath) -d /tmp/mr_build /workspace/hadoop_native/*.java && jar -cvf /workspace/hadoop_native/bam-coverage-mr.jar -C /tmp/mr_build .'

Write-Host "[2/4] Staging SAM & contiguous ML-Adaptive splits into HDFS..." -ForegroundColor Yellow
& $dockerExe exec -i hadoop-namenode hdfs dfs -mkdir -p /genomics_input /genomics_input_adaptive
& $dockerExe exec -i hadoop-namenode hdfs dfs -put -f $InputSamPath /genomics_input/synthetic_alignments.sam
& $dockerExe exec -i hadoop-namenode hdfs dfs -rm -r -f /output_yarn_static /output_yarn_adaptive

Write-Host "[3/4] Running Static Baseline YARN Job (Default HashPartitioner, No Combiner)..." -ForegroundColor Yellow
$tStatic = Measure-Command {
    & $dockerExe exec -i hadoop-resourcemanager yarn jar /workspace/hadoop_native/bam-coverage-mr.jar org.genomics.hadoop.BamCoverageJob `
        -D yarn.app.mapreduce.am.resource.mb=512 -D yarn.app.mapreduce.am.command-opts=-Xmx384m `
        -D mapreduce.map.memory.mb=512 -D mapreduce.map.java.opts=-Xmx384m `
        -D mapreduce.reduce.memory.mb=768 -D mapreduce.reduce.java.opts=-Xmx512m `
        -D mapreduce.job.reduces=1 `
        /genomics_input/synthetic_alignments.sam /output_yarn_static --mode static
}

Write-Host "[4/4] Running Proposed Adaptive + Combiner + Partitioner YARN Job..." -ForegroundColor Green
$tAdapt = Measure-Command {
    & $dockerExe exec -i hadoop-resourcemanager yarn jar /workspace/hadoop_native/bam-coverage-mr.jar org.genomics.hadoop.BamCoverageJob `
        -D yarn.app.mapreduce.am.resource.mb=512 -D yarn.app.mapreduce.am.command-opts=-Xmx384m `
        -D mapreduce.map.memory.mb=512 -D mapreduce.map.java.opts=-Xmx384m `
        -D mapreduce.reduce.memory.mb=768 -D mapreduce.reduce.java.opts=-Xmx512m `
        -D mapreduce.input.fileinputformat.split.minsize=268435456 `
        -D mapreduce.map.speculative=false `
        -D mapreduce.job.reduces=1 `
        /genomics_input_adaptive /output_yarn_adaptive --mode adaptive
}

Write-Host "`n================ HETEROGENEOUS YARN A/B SUMMARY ================" -ForegroundColor Green
Write-Host ("Static YARN Runtime   : {0:N2} s" -f $tStatic.TotalSeconds)
Write-Host ("Proposed YARN Runtime : {0:N2} s" -f $tAdapt.TotalSeconds)
& $dockerExe exec -i hadoop-namenode bash -c 'hdfs dfs -cat /output_yarn_static/part-* | sha256sum'
& $dockerExe exec -i hadoop-namenode bash -c 'hdfs dfs -cat /output_yarn_adaptive/part-* | sha256sum'
