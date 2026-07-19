[CmdletBinding()]
param(
    [string]$VenvPath = ".venv",
    [string]$PatchTSTForkPath = "",
    [string]$KoBigBirdForkPath = "",
    [switch]$RequireAdjacentForks,
    [switch]$RequireCleanWorktree
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
if (-not [System.IO.Path]::IsPathRooted($VenvPath)) {
    $VenvPath = Join-Path $repoRoot $VenvPath
}
$venvPython = Join-Path ([System.IO.Path]::GetFullPath($VenvPath)) "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    throw "Virtual-environment Python not found: $venvPython"
}

$lockPath = Join-Path $repoRoot "requirements.lock"
$lockMetadataPath = Join-Path $repoRoot "requirements.lock.meta.json"
$pyprojectPath = Join-Path $repoRoot "pyproject.toml"
$lockMetadata = Get-Content -LiteralPath $lockMetadataPath -Raw -Encoding UTF8 | ConvertFrom-Json
$lockHash = (Get-FileHash -LiteralPath $lockPath -Algorithm SHA256).Hash.ToLowerInvariant()
$pyprojectHash = (Get-FileHash -LiteralPath $pyprojectPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($lockMetadata.lock_sha256 -ne $lockHash -or
    $lockMetadata.pyproject_sha256 -ne $pyprojectHash) {
    throw "Dependency lock metadata drifted from its inputs."
}
$runtimeJson = & $venvPython -c "import json,platform,struct,sys; print(json.dumps({'implementation':platform.python_implementation(),'version':f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}','machine':platform.machine(),'pointer_bits':struct.calcsize('P')*8}))"
$runtime = $runtimeJson | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or
    $runtime.implementation -ne $lockMetadata.python_implementation -or
    $runtime.version -ne $lockMetadata.python_version -or
    $runtime.pointer_bits -ne 64 -or
    $runtime.machine -notmatch '^(AMD64|x86_64)$') {
    throw "Verification runtime differs from the locked CPython/Windows architecture."
}

$workspaceRoot = Split-Path $repoRoot -Parent
if ([string]::IsNullOrWhiteSpace($PatchTSTForkPath)) {
    $PatchTSTForkPath = Join-Path $workspaceRoot "forks\PatchTST"
}
if ([string]::IsNullOrWhiteSpace($KoBigBirdForkPath)) {
    $KoBigBirdForkPath = Join-Path $workspaceRoot "forks\KoBigBird"
}
$previousPatchTSTPath = $env:OPEN_SOURCE_INTELLIGENE_PATCHTST_FORK_ROOT

function Test-PinnedFork {
    param(
        [string]$Path,
        [string]$Revision
    )
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
        return $false
    }
    $head = (& git -C $Path rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or $head -ne $Revision) {
        throw "Fork revision mismatch at $Path"
    }
    $status = & git -C $Path status --porcelain=v1 --untracked-files=all
    if ($LASTEXITCODE -ne 0 -or $status) {
        throw "Fork worktree is dirty at $Path"
    }
    $licenseHash = (Get-FileHash -LiteralPath (Join-Path $Path "LICENSE") -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($licenseHash -ne "1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6") {
        throw "Fork license drift at $Path"
    }
    return $true
}

$patchTSTPresent = Test-PinnedFork -Path $PatchTSTForkPath -Revision "204c21efe0b39603ad6e2ca640ef5896646ab1a9"
$koBigBirdPresent = Test-PinnedFork -Path $KoBigBirdForkPath -Revision "0d46da938def21fb8120b9a39a1aa52685353c5c"
if ($RequireAdjacentForks -and (-not $patchTSTPresent -or -not $koBigBirdPresent)) {
    throw "Both pinned adjacent forks are required for this verification."
}
if ($patchTSTPresent) {
    $env:OPEN_SOURCE_INTELLIGENE_PATCHTST_FORK_ROOT = (Resolve-Path -LiteralPath $PatchTSTForkPath).Path
}

Push-Location $repoRoot
try {
    & $venvPython -m pip check
    if ($LASTEXITCODE -ne 0) { throw "pip check failed." }

    & $venvPython scripts/update_executable_code_lock.py --check
    if ($LASTEXITCODE -ne 0) { throw "Executable code lock verification failed." }

    & $venvPython -m ruff check src tests
    if ($LASTEXITCODE -ne 0) { throw "Ruff failed." }

    & $venvPython -m pytest -q -p no:cacheprovider --basetemp data/test-tmp/verify
    if ($LASTEXITCODE -ne 0) { throw "Pytest failed." }

    & git diff --check
    if ($LASTEXITCODE -ne 0) { throw "Git diff integrity check failed." }

    & git diff --cached --check
    if ($LASTEXITCODE -ne 0) { throw "Staged Git diff integrity check failed." }

    if ($RequireCleanWorktree) {
        $status = & git status --porcelain=v1 --untracked-files=all
        if ($LASTEXITCODE -ne 0 -or $status) { throw "Git worktree is not clean." }
    }

    & $venvPython -c "import hashlib,json,platform,sys; from importlib.metadata import version; import torch; print(json.dumps({'python':sys.version.split()[0],'implementation':platform.python_implementation(),'platform':platform.platform(),'machine':platform.machine(),'numpy':version('numpy'),'torch':version('torch'),'torch_cuda_available':torch.cuda.is_available(),'transformers':version('transformers'),'safetensors':version('safetensors'),'pip':version('pip'),'setuptools':version('setuptools'),'wheel':version('wheel'),'pytest':version('pytest'),'ruff':version('ruff'),'requirements_lock_sha256':hashlib.sha256(open('requirements.lock','rb').read()).hexdigest()},sort_keys=True))"
    if ($LASTEXITCODE -ne 0) { throw "Runtime inventory failed." }
}
finally {
    $env:OPEN_SOURCE_INTELLIGENE_PATCHTST_FORK_ROOT = $previousPatchTSTPath
    Pop-Location
}
