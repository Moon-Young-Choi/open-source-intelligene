param(
    [string]$RepositoryRoot = (Split-Path -Parent $PSScriptRoot)
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$root = (Resolve-Path -LiteralPath $RepositoryRoot).Path
$stage5Root = Join-Path $root "artifacts/interview-a6d200/irvs-5-3741d772d47595093368"
$reportPath = Join-Path $stage5Root "report-manifest.json"
$evaluationPath = Join-Path $stage5Root (
    "evaluation/irvs-5-28eab5ed28d8a892805d/irvs-5-evaluation.json"
)
$testLockPath = Join-Path $stage5Root "test-stage-lock.json"
$trainingManifestPath = Join-Path $root (
    "artifacts/interview-a6d200/head-training-enc-7b1f2c72/" +
    "irvs-4-3741d772d47595093368/training-manifest.json"
)

foreach ($path in @($reportPath, $evaluationPath, $testLockPath, $trainingManifestPath)) {
    $item = Get-Item -LiteralPath $path -ErrorAction Stop
    if (-not $item.PSIsContainer -and
        -not ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        continue
    }
    throw "Interview result input must be a regular file: $path"
}

$report = Get-Content -Raw -LiteralPath $reportPath -Encoding UTF8 | ConvertFrom-Json
$evaluation = Get-Content -Raw -LiteralPath $evaluationPath -Encoding UTF8 |
    ConvertFrom-Json
$testLock = Get-Content -Raw -LiteralPath $testLockPath -Encoding UTF8 |
    ConvertFrom-Json
$training = Get-Content -Raw -LiteralPath $trainingManifestPath -Encoding UTF8 |
    ConvertFrom-Json

$expected = [ordered]@{
    ReportId = "da6568f13d6b7d12dee962833251438cebed5b39b43c985115d9792b8fc3d28f"
    EvaluationResultId = "28eab5ed28d8a892805d5bc7a673fa1cdc6a95b7a41a0552c83659999ba4da66"
    PredictionArtifactId = "d1c1fdd6d0ba5d68f8b972aa11d540f8e2a52daefeb9deff39b5a1b79594cb5c"
    TestStageId = "aee554f7b441e1381e3137dc1bac5e3c75295e5053fcc82ed765157d55a0dc6f"
    TrainingRunId = "3741d772d475950933688d64cf9cc07e801654bef8ef20d76e8dede3ac2baa09"
}
$observed = [ordered]@{
    ReportId = $report.report_id
    EvaluationResultId = $evaluation.result_id
    PredictionArtifactId = $report.prediction_artifact_id
    TestStageId = $testLock.test_stage_id
    TrainingRunId = $training.training_run.training_run_id
}
foreach ($name in $expected.Keys) {
    if ($observed[$name] -ne $expected[$name]) {
        throw "Fixed interview identity differs: $name"
    }
}
if ($report.one_test_stage_marker -ne "single-test-evaluation-after-validation/v1") {
    throw "Single TEST-stage marker differs"
}

Write-Host "IRVS fixed interview result: VERIFIED" -ForegroundColor Green
Write-Host "Report ID: $($report.report_id)"
Write-Host "Training run: $($training.training_run.training_run_id)"
Write-Host "Best epoch / validation NLL: $($training.training_run.best_epoch) / $($training.training_run.best_validation_nll)"
Write-Host "Support (train/validation/test): $($report.partition_counts.train)/$($report.partition_counts.validation)/$($report.partition_counts.test)"
Write-Host ""

$rows = foreach ($method in $evaluation.test.methods) {
    foreach ($metric in $method.metrics) {
        [pscustomobject]@{
            Horizon = $metric.horizon
            Method = $method.method
            NLL = [math]::Round($metric.marginal_gaussian_nll, 4)
            CRPS = [math]::Round($metric.gaussian_crps, 5)
            MAE = [math]::Round($metric.mae, 5)
            Direction = [math]::Round($metric.direction_accuracy, 3)
            Coverage80 = [math]::Round($metric.interval_coverage_80, 3)
        }
    }
}
$rows | Sort-Object Horizon, Method | Format-Table -AutoSize

Write-Host "Lower is better for NLL, CRPS, and MAE. Coverage target is 0.8."
Write-Host "The fixed model does not beat the two baselines on TEST NLL/CRPS/MAE."
Write-Host "Plots: $(Join-Path $stage5Root 'plots')"
Write-Host "Detailed evaluation: $evaluationPath"
