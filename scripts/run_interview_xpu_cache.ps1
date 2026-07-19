[CmdletBinding()]
param(
    [string]$RuntimeRoot = (Join-Path $env:LOCALAPPDATA "IRVS/xpu-a6d200/py312"),
    [string]$DriverVersion = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repoRoot

function Get-IntelArcDriverVersion {
    if ($DriverVersion) {
        return $DriverVersion
    }
    $deviceLines = & pnputil /enum-devices /class Display /drivers
    $arcIndex = 0..($deviceLines.Count - 1) | Where-Object {
        $deviceLines[$_] -match "Intel\(R\) Arc\(TM\) Graphics"
    } | Select-Object -First 1
    if ($null -eq $arcIndex) {
        throw "Intel Arc display device was not found."
    }
    foreach ($line in $deviceLines[$arcIndex..($deviceLines.Count - 1)]) {
        if ($line -match "(\d{2}\.\d+\.\d+\.\d+)") {
            return $Matches[1]
        }
    }
    throw "Intel Arc driver version could not be determined."
}

$observedDriver = Get-IntelArcDriverVersion
$cpuPython = Join-Path $repoRoot ".venv/Scripts/python.exe"
$runtimePath = if ([System.IO.Path]::IsPathRooted($RuntimeRoot)) {
    [System.IO.Path]::GetFullPath($RuntimeRoot)
} else {
    Join-Path $repoRoot $RuntimeRoot
}
$xpuPython = Join-Path $runtimePath "Scripts/python.exe"
if (-not (Test-Path -LiteralPath $xpuPython -PathType Leaf)) {
    throw "The isolated XPU runtime is absent. Run scripts/setup_interview_xpu.ps1 first."
}

$common = @(
    "--plan", "configs/interview-research-slice.json",
    "--encoder-amendment", "configs/interview-ibm-patchtst-amendment.json",
    "--data-root", "data",
    "--dataset-output-root", "data/processed/interview-a6d200",
    "--dataset-build-id", "6e0270a38fad96d8fe8953d7ba6dcbcebf6529b1813e10676e36ea450fb2a077",
    "--dataset-manifest-sha256", "54c48e727202392cefc3958d0a4707d627e61e415b091c38a3f10dffe3e221d0",
    "--lineage-lock", "artifacts/interview-a6d200/lineage-lock.json",
    "--lineage-lock-id", "0b1f8014e537e9b0b8b90e2776f767ceab539eb495f148550ed49de1989fd1e6"
)
$preflightPath = "artifacts/interview-xpu-a6d200/embedding-preflight.json"
$prepareOutput = & $cpuPython -m open_source_intelligene.interview.cli prepare `
    @common --preflight-manifest $preflightPath
if ($LASTEXITCODE -ne 0) {
    throw "Failed to create the code-bound XPU embedding preflight."
}
$prepareOutput | Write-Output
$preflight = $prepareOutput[-1] | ConvertFrom-Json
if ($preflight.stage -ne "embedding-preflight-ready") {
    throw "The XPU preflight did not reach the ready stage."
}

$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:TOKENIZERS_PARALLELISM = "false"
& $xpuPython -m open_source_intelligene.interview.cli xpu-cache `
    @common `
    --xpu-config configs/interview-xpu-embedding.json `
    --driver-version $observedDriver `
    --preflight-manifest $preflightPath `
    --preflight-id $preflight.preflight_id `
    --kobigbird-snapshot artifacts/model-snapshots/kobigbird/8a37e13f8166f9c9ffbd32c4040ef0d919406b66 `
    --ibm-patchtst-snapshot artifacts/model-audits/ibm-granite-patchtst/7fe295d8bc8fbac8041b60ab351882634165517f `
    --cpu-cache-directory artifacts/interview-a6d200/embedding-cache-enc-7b1f2c72/ec-b0a6f82cb4fb `
    --cache-root artifacts/interview-xpu-a6d200/embedding-cache-batch4 `
    --receipt-root artifacts/interview-xpu-a6d200/run-receipts
if ($LASTEXITCODE -ne 0) {
    throw "The XPU cache run failed."
}
