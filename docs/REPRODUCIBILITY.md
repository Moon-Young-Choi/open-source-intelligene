# Reproducibility and clean-local bootstrap

This document is the project-local authority for recreating the verified G0
baseline. Parent-workspace helper scripts and environment notes are convenient
handoff aids, but they are not part of this repository and are not sufficient
for a clean clone.

## Locked software boundary

The baseline lock was generated on Windows x86-64 with CPython 3.12 and
`pip-tools==7.6.0` from the exact direct requirements in `pyproject.toml`.
`requirements.lock` pins every resolved package and accepted distribution hash.

| Component | Locked or audited value |
|---|---|
| Python contract | CPython `>=3.11,<3.13`; verified with 3.12.13 |
| Dependency lock SHA-256 | `c1c1cec6418c0a2abc0aeb34c0f394b857982cdd447c438cb42958dbc4913838` |
| Baseline executable lock | `48ddf287dfaadb8c008f612d6a81c44abb6caf216e671a7fe387c6a6b092f97c` (78 file-level inputs) |
| pip / setuptools / wheel | 25.0.1 / 83.0.0 / 0.47.0 |
| NumPy / PyTorch / Transformers | 2.2.6 / 2.7.0 / 4.57.1 |
| pytest / Ruff | 9.1.1 / 0.15.22 |
| Parent of the G0 baseline | `780d208eb0e674aa5cf1bc3e285ef1ea116cc430` |
| KoBigBird adjacent source audit | `0d46da938def21fb8120b9a39a1aa52685353c5c` |
| PatchTST adjacent source audit | `204c21efe0b39603ad6e2ca640ef5896646ab1a9` |
| KoBigBird model-repository revision | `8a37e13f8166f9c9ffbd32c4040ef0d919406b66` (local-only; weight license and per-file hashes unresolved) |

The adjacent forks are clean at the listed commits, but the current KoBigBird
runtime adapter loads the pinned Transformers model-repository implementation;
it does not yet prove that the adjacent KoBigBird fork is the executed encoder
code. Production training must resolve that provenance boundary and generate a
tokenizer/weight file-hash manifest before G5 can close.

## Verified local machine snapshot

The G0 audit ran on Windows 11 Home 64-bit, build 26200, PowerShell
5.1.26100.8875, and Git 2.55.0.windows.3. The machine has an Intel Core Ultra 5
125H (14 physical / 18 logical cores), approximately 16 GB RAM, and Intel Arc
integrated graphics. PyTorch reported the CPU build/runtime path; no CUDA
training capability is assumed. This hardware snapshot is evidence, not a
portable dependency constraint.

## Clean bootstrap

From a short-path clone of this repository, using the exact reference runtime:

```powershell
.\bootstrap.cmd -Python C:\Path\To\Python312\python.exe
.\verify.cmd
```

The bootstrap creates `.venv`, installs `requirements.lock` with
`--require-hashes --only-binary=:all:`, installs this package editable without
dependency re-resolution or build isolation, and runs `pip check`. Verification
runs pip consistency, Ruff, the full synthetic test suite with a short ignored
`basetemp`, Git diff integrity, and a runtime-version inventory. Neither command
loads `.env` or calls DART/FSC.

The checked-in `configs/executable-code-lock.json` contains the canonical
file-level hashes for every Python file under `src/open_source_intelligene` plus
the dependency and runtime-configuration inputs named by the lock builder.
`scripts/update_executable_code_lock.py --check` and the test suite reject drift;
regeneration is an explicit reviewed action, not a side effect of verification.

The G0 clean proof used a disposable environment at the short mapped path
`T:\open-source-intelligene\data\test-tmp\g0-clean-venv`. It installed solely
from the hash-locked binary distributions, built the editable package without
dependency resolution/build isolation, passed `pip check`, verified both clean
forks, passed Ruff and all 162 tests, and reported the locked runtime inventory.
The temporary `T:` mapping was removed after verification. No credential or
provider endpoint was accessed.

The PatchTST integration smoke additionally requires the exact adjacent fork.
If it is absent, the portable synthetic suite skips only that integration test;
`verify.cmd -RequireAdjacentForks` requires both audited forks and runs the smoke.
Provision a new workspace without changing their contents:

```powershell
git clone https://github.com/monologg/KoBigBird.git ..\forks\KoBigBird
git -C ..\forks\KoBigBird checkout --detach 0d46da938def21fb8120b9a39a1aa52685353c5c
git clone https://github.com/yuqinie98/PatchTST.git ..\forks\PatchTST
git -C ..\forks\PatchTST checkout --detach 204c21efe0b39603ad6e2ca640ef5896646ab1a9
.\verify.cmd -RequireAdjacentForks
```

The verifier rejects a dirty/untracked fork and checks each audited license
hash before any PatchTST Python is imported.

To regenerate the lock after an explicitly reviewed dependency change:

```powershell
.\.venv\Scripts\pip-compile.exe pyproject.toml `
  --extra bootstrap --extra dev --extra lock --extra model `
  --generate-hashes --allow-unsafe --no-emit-index-url `
  --resolver backtracking --output-file requirements.lock
```

Regeneration is a material dependency change: update `PROJECT_STATE.md`, append
`WORKLOG.md`, verify the new lock hash, and rerun the clean bootstrap.

## Windows long-path runbook

The audited host has Windows `LongPathsEnabled=0`, and the current repository
path is long enough for deeply nested PyTorch wheels to exceed legacy Win32
limits. The repository uses LF-normalized Git attributes and should set local
Git `core.longpaths=true`, but that Git setting cannot fix wheel extraction.

The preferred remedy is a short clone path such as `C:\src\osi`, or a persistent
short absolute environment path such as
`-VenvPath C:\osi-venvs\open-source-intelligene`. For a bounded, disposable
verification in the existing workspace, map the repository to a temporary drive
and keep that mapping for the virtual environment's lifetime:

```powershell
subst T: "C:\absolute\path\to\open-source-intelligene-workspace"
Set-Location T:\open-source-intelligene
.\bootstrap.cmd -VenvPath data\test-tmp\clean-venv
.\verify.cmd -VenvPath data\test-tmp\clean-venv -RequireAdjacentForks
Set-Location C:\
subst T: /d
```

Do not remove the mapping while using that disposable environment. Do not
enable system-wide long paths or move/copy the portfolio workspace implicitly;
those are separate host-level actions.

## Data and model artifacts

Clean package/test reproduction needs no credentials. Real dataset reproduction
requires the exact ignored DART/FSC artifacts named by a source lock; credentials
and network are not substitutes for missing locked bytes. Raw/bronze/silver
provider data, `.env`, model weights, checkpoints, and sealed-test artifacts
remain local and ignored. Public artifacts may contain only aggregate results,
hashes, and evidence pointers permitted by the project governance contract.
