[CmdletBinding()]
param(
    [string]$RuntimeRoot = (Join-Path $env:LOCALAPPDATA "IRVS/xpu-a6d200/py312"),
    [string]$DriverVersion = "",
    [string]$BasePython = ""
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
$minimumDriver = [version]"32.0.101.6739"
if ([version]$observedDriver -lt $minimumDriver) {
    throw "Intel Arc driver $observedDriver is below the PyTorch 2.7 XPU minimum $minimumDriver. Update the OEM/Intel WHQL driver, reboot, and rerun this script."
}

$runtimePath = if ([System.IO.Path]::IsPathRooted($RuntimeRoot)) {
    [System.IO.Path]::GetFullPath($RuntimeRoot)
} else {
    Join-Path $repoRoot $RuntimeRoot
}
$pythonPath = Join-Path $runtimePath "Scripts/python.exe"
if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    if (-not $BasePython) {
        $BasePython = Join-Path $repoRoot ".venv/Scripts/python.exe"
    }
    if (-not (Test-Path -LiteralPath $BasePython -PathType Leaf)) {
        throw "Python 3.12 base interpreter was not found at $BasePython. Pass -BasePython with an exact Python 3.12 executable path."
    }
    $observedPython = & $BasePython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
    if ($observedPython -ne "3.12") {
        throw "XPU runtime requires Python 3.12, but $BasePython reports $observedPython."
    }
    & $BasePython -m venv $runtimePath
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create the isolated XPU runtime at $runtimePath."
    }
}

& $pythonPath -m pip install --disable-pip-version-check --upgrade `
    pip==25.0.1 setuptools==83.0.0 wheel==0.47.0
if ($LASTEXITCODE -ne 0) { throw "Failed to install XPU runtime packaging tools." }
& $pythonPath -m pip install --disable-pip-version-check `
    torch==2.7.0+xpu --index-url https://download.pytorch.org/whl/xpu
if ($LASTEXITCODE -ne 0) { throw "Failed to install torch 2.7.0+xpu." }
& $pythonPath -m pip install --disable-pip-version-check `
    numpy==2.2.6 safetensors==0.8.0 transformers==4.57.1 `
    pytest==9.1.1 ruff==0.15.22
if ($LASTEXITCODE -ne 0) { throw "Failed to install the pinned XPU project dependencies." }
& $pythonPath -m pip install --disable-pip-version-check --no-deps --editable .
if ($LASTEXITCODE -ne 0) { throw "Failed to install the project into the XPU runtime." }
& $pythonPath -m pip check
if ($LASTEXITCODE -ne 0) { throw "The isolated XPU runtime failed pip check." }

$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$driverTag = $observedDriver.Replace(".", "-")
$doctorPath = "artifacts/interview-xpu-a6d200/readiness/xpu-readiness-$driverTag.json"
& $pythonPath -m open_source_intelligene.interview.cli xpu-doctor `
    --xpu-config configs/interview-xpu-embedding.json `
    --driver-version $observedDriver `
    --output $doctorPath
if ($LASTEXITCODE -ne 0) { throw "XPU readiness doctor failed." }

Write-Output "XPU runtime ready: $pythonPath"
Write-Output "Readiness receipt: $doctorPath"
