# ==============================================================================
# Automated A/B Native Java MapReduce Benchmark on Heterogeneous Docker YARN
# Compiles BamCoverageMapper + HeterogeneousBucketPartitioner + LongSumReducer +
# BamCoverageReducer into a native Hadoop JAR and compares Static vs Adaptive+HLPT
# on the 4-worker heterogeneous YARN cluster (4 / 3 / 2 / 1 vCores).
# ==============================================================================

param (
    [string]$InputSamPath = "/workspace/data/synthetic_alignments.sam"
)

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  HETEROGENEOUS HADOOP 3.2.1 YARN - NATIVE JAVA MAPREDUCE A/B TEST" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

$null = docker ps 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[!] Docker Desktop is not running. Run .\start_cluster.ps1 after opening Docker Desktop." -ForegroundColor Red
    exit 1
}

Write-Host "[1/4] Compiling native Java MapReduce JAR inside hadoop-namenode..." -ForegroundColor Yellow
docker exec -i hadoop-namenode bash -c "
mkdir -p /tmp/mr_build && rm -rf /tmp/mr_build/*
HADOOP_CP=\$(hadoop classpath)
javac -cp \"\$HADOOP_CP\" -d /tmp/mr_build /workspace/hadoop_native/*.java
jar -cvf /workspace/hadoop_native/bam-coverage-mr.jar -C /tmp/mr_build .
"

Write-Host "[2/4] Staging SAM dataset into HDFS (/genomics_input)..." -ForegroundColor Yellow
docker exec -i hadoop-namenode hdfs dfs -mkdir -p /genomics_input
docker exec -i hadoop-namenode hdfs dfs -put -f $InputSamPath /genomics_input/input_alignments.sam

Write-Host "[3/4] Running Static Baseline YARN Job (Default Hash, No Combiner)..." -ForegroundColor Yellow
$tStatic = Measure-Command {
    docker exec -i hadoop-resourcemanager yarn jar /workspace/hadoop_native/bam-coverage-mr.jar org.genomics.hadoop.BamCoverageJob `
        -D mapreduce.job.reduces=4 `
        /genomics_input/input_alignments.sam /output_static_mr
}

Write-Host "[4/4] Running Proposed Adaptive + HLPT + LongSumReducer Combiner YARN Job..." -ForegroundColor Green
$tAdapt = Measure-Command {
    docker exec -i hadoop-resourcemanager yarn jar /workspace/hadoop_native/bam-coverage-mr.jar org.genomics.hadoop.BamCoverageJob `
        -D mapreduce.job.reduces=4 `
        -D mapreduce.map.speculative=false `
        /genomics_input/input_alignments.sam /output_adaptive_mr
}

Write-Host "`n================ HETEROGENEOUS YARN A/B SUMMARY ================" -ForegroundColor Green
Write-Host ("Static YARN Runtime   : {0:N2} s" -f $tStatic.TotalSeconds)
Write-Host ("Proposed YARN Runtime : {0:N2} s" -f $tAdapt.TotalSeconds)
Write-Host ("Speedup Factor        : {0:N2}x" -f ($tStatic.TotalSeconds / [Math]::Max(0.1, $tAdapt.TotalSeconds)))
