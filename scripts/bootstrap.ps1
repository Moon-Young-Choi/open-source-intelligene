[CmdletBinding()]
param(
    [string]$Python = "",
    [string]$VenvPath = ".venv"
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$lockPath = Join-Path $repoRoot "requirements.lock"
$lockMetadataPath = Join-Path $repoRoot "requirements.lock.meta.json"
$pyprojectPath = Join-Path $repoRoot "pyproject.toml"

foreach ($requiredPath in ($lockPath, $lockMetadataPath, $pyprojectPath)) {
    if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
        throw "Missing bootstrap input: $requiredPath"
    }
}

$lockMetadata = Get-Content -LiteralPath $lockMetadataPath -Raw -Encoding UTF8 | ConvertFrom-Json
$lockHash = (Get-FileHash -LiteralPath $lockPath -Algorithm SHA256).Hash.ToLowerInvariant()
$pyprojectHash = (Get-FileHash -LiteralPath $pyprojectPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($lockMetadata.schema_version -ne 1 -or
    $lockMetadata.lock_sha256 -ne $lockHash -or
    $lockMetadata.pyproject_sha256 -ne $pyprojectHash) {
    throw "Dependency lock metadata does not match requirements.lock and pyproject.toml."
}
if ($env:OS -ne "Windows_NT" -or -not [Environment]::Is64BitOperatingSystem -or
    $lockMetadata.platform -ne "win_amd64") {
    throw "The committed dependency lock is verified only for 64-bit Windows."
}

if ([string]::IsNullOrWhiteSpace($Python)) {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        throw "Python was not found. Pass -Python with a CPython 3.11 or 3.12 executable."
    }
    $Python = $pythonCommand.Source
}

$pythonRuntimeJson = & $Python -c "import json,platform,struct,sys; print(json.dumps({'implementation':platform.python_implementation(),'version':f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}','machine':platform.machine(),'pointer_bits':struct.calcsize('P')*8}))"
if ($LASTEXITCODE -ne 0) {
    throw "Unable to inspect the requested Python runtime."
}
$pythonRuntime = $pythonRuntimeJson | ConvertFrom-Json
$pythonVersion = "$($pythonRuntime.implementation) $($pythonRuntime.version)"
if ($pythonVersion -ne "CPython $($lockMetadata.python_version)") {
    throw "The reference lock requires CPython $($lockMetadata.python_version); got '$pythonVersion'."
}
if ($pythonRuntime.pointer_bits -ne 64 -or $pythonRuntime.machine -notmatch '^(AMD64|x86_64)$') {
    throw "The reference lock requires 64-bit AMD64 CPython; got $($pythonRuntime.machine)/$($pythonRuntime.pointer_bits)-bit."
}

if (-not [System.IO.Path]::IsPathRooted($VenvPath)) {
    $VenvPath = Join-Path $repoRoot $VenvPath
}
$venvRoot = [System.IO.Path]::GetFullPath($VenvPath)

if ($venvRoot.Length -gt 105) {
    Write-Warning "The virtual-environment path is long. If installation hits WinError 206, use a persistent short -VenvPath or map the workspace temporarily and keep the mapping for that environment's lifetime."
}

$venvPython = Join-Path $venvRoot "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    & $Python -m venv $venvRoot
    if ($LASTEXITCODE -ne 0) {
        throw "Virtual-environment creation failed."
    }
}

$venvPythonRuntimeJson = & $venvPython -c "import json,platform,struct,sys; print(json.dumps({'implementation':platform.python_implementation(),'version':f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}','machine':platform.machine(),'pointer_bits':struct.calcsize('P')*8}))"
$venvPythonRuntime = $venvPythonRuntimeJson | ConvertFrom-Json
$venvPythonVersion = "$($venvPythonRuntime.implementation) $($venvPythonRuntime.version)"
if ($LASTEXITCODE -ne 0 -or $venvPythonVersion -ne $pythonVersion -or
    $venvPythonRuntime.pointer_bits -ne 64 -or
    $venvPythonRuntime.machine -notmatch '^(AMD64|x86_64)$') {
    throw "Existing virtual environment runtime '$venvPythonVersion' differs from the reference runtime."
}

& $venvPython -m pip install --require-hashes --only-binary=:all: -r $lockPath
if ($LASTEXITCODE -ne 0) {
    throw "Hash-locked dependency installation failed."
}

& $venvPython -m pip install --no-deps --no-build-isolation -e $repoRoot
if ($LASTEXITCODE -ne 0) {
    throw "Editable package installation failed."
}

& $venvPython -m pip check
if ($LASTEXITCODE -ne 0) {
    throw "Installed dependency set is inconsistent."
}

Write-Host "Runtime: $pythonVersion"
Write-Host "Virtual environment: $venvRoot"
Write-Host "Dependency lock SHA-256: $lockHash"
