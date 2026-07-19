# IRVS 독립 실행 Runbook

이 문서는 Codex 없이 현재 면접용 결과를 확인하고 설명하기 위한 운영
절차다. 현재 Stage 5 TEST는 이미 한 번 실행되어 잠겼다. 따라서 기본 운영은
**결과 확인과 무결성 검증**이며, 현재 `evaluate` 명령을 다시 실행하는 것이
아니다.

## 1. 가장 짧은 사용법

PowerShell을 열고 저장소로 이동한다.

```powershell
Set-Location -LiteralPath "C:\Users\Moonyoung Choi\Documents\Portfolio Clearification 2\open-source-intelligene-workspace\open-source-intelligene"
```

현재 고정 결과와 TEST 지표를 읽기 전용으로 출력한다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\show_interview_result.ps1
```

성공하면 첫 줄에 다음 문구가 나온다.

```text
IRVS fixed interview result: VERIFIED
```

이 명령은 다음 작업만 한다.

- 고정 report, evaluation, TEST lock, training manifest의 존재 확인
- report/evaluation/prediction/TEST/training ID 비교
- TEST의 horizon별 모델·기준선 지표 출력
- 상세 결과와 plot 폴더 위치 출력

학습, 네트워크 호출, 인코딩, TEST 재평가는 하지 않는다.

## 2. 면접 직전 권장 점검 순서

### 2.1 결과 요약 확인

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\show_interview_result.ps1
```

반드시 다음 값을 확인한다.

```text
Report ID:
da6568f13d6b7d12dee962833251438cebed5b39b43c985115d9792b8fc3d28f

Training run:
3741d772d475950933688d64cf9cc07e801654bef8ef20d76e8dede3ac2baa09

Support:
22/6/8
```

### 2.2 전체 코드·환경 테스트

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\verify.ps1 -VenvPath .venv -RequireAdjacentForks
```

현재 기준 성공 조건은 다음과 같다.

- executable code lock current
- Ruff pass
- 232 tests pass
- CPython 3.12.13
- PyTorch 2.7.0 CPU
- KoBigBird/PatchTST 인접 저장소 revision·license hash pass

### 2.3 그래프 열기

학습 곡선:

```powershell
$plotRoot = Resolve-Path -LiteralPath "artifacts/interview-a6d200/irvs-5-3741d772d47595093368/plots"
Start-Process -FilePath (Join-Path $plotRoot "loss-curve.svg")
```

대표 예측구간:

```powershell
Start-Process -FilePath (Join-Path $plotRoot "representative-forecast-intervals.svg")
```

TEST MAE 비교:

```powershell
Start-Process -FilePath (Join-Path $plotRoot "test-mae.svg")
```

TEST CRPS 비교:

```powershell
Start-Process -FilePath (Join-Path $plotRoot "test-gaussian_crps.svg")
```

## 3. 현재 결과의 주요 파일

| 역할 | 경로 |
|---|---|
| 고정 계획 | `configs/interview-research-slice.json` |
| IBM/KoBigBird amendment | `configs/interview-ibm-patchtst-amendment.json` |
| 캐시 호환성 영수증 | `configs/interview-embedding-cache-compatibility.json` |
| 데이터 build | `data/processed/interview-a6d200/` |
| correction lineage | `artifacts/interview-a6d200/lineage-lock.json` |
| 임베딩 캐시 | `artifacts/interview-a6d200/embedding-cache-enc-7b1f2c72/ec-b0a6f82cb4fb/` |
| 학습 번들 | `artifacts/interview-a6d200/head-training-enc-7b1f2c72/irvs-4-3741d772d47595093368/` |
| TEST 잠금 | `artifacts/interview-a6d200/irvs-5-3741d772d47595093368/test-stage-lock.json` |
| 예측 | `artifacts/interview-a6d200/irvs-5-3741d772d47595093368/predictions/` |
| 평가 | `artifacts/interview-a6d200/irvs-5-3741d772d47595093368/evaluation/` |
| SVG | `artifacts/interview-a6d200/irvs-5-3741d772d47595093368/plots/` |
| 최종 report | `artifacts/interview-a6d200/irvs-5-3741d772d47595093368/report-manifest.json` |

`data/`와 `artifacts/`는 Git에 포함되지 않는 로컬 산출물이다. 저장소 코드만
복사하면 현재 결과가 따라오지 않는다.

## 4. 현재 캐시와 디코더 연결만 다시 확인하기

다음 명령은 TEST를 열지 않고 36개 캐시를 엄격히 복원한 후 라벨 없는
head-only forward smoke를 수행한다.

```powershell
.\.venv\Scripts\python.exe -m open_source_intelligene.interview.cli verify-cache `
  --plan configs/interview-research-slice.json `
  --encoder-amendment configs/interview-ibm-patchtst-amendment.json `
  --data-root data `
  --dataset-output-root data/processed/interview-a6d200 `
  --dataset-build-id 6e0270a38fad96d8fe8953d7ba6dcbcebf6529b1813e10676e36ea450fb2a077 `
  --dataset-manifest-sha256 54c48e727202392cefc3958d0a4707d627e61e415b091c38a3f10dffe3e221d0 `
  --lineage-lock artifacts/interview-a6d200/lineage-lock.json `
  --lineage-lock-id 0b1f8014e537e9b0b8b90e2776f767ceab539eb495f148550ed49de1989fd1e6 `
  --embedding-cache-directory artifacts/interview-a6d200/embedding-cache-enc-7b1f2c72/ec-b0a6f82cb4fb `
  --embedding-cache-id c4cadb1f125d7cdc1361d084a0188eaafa88f955e8fd641b2f944ed8d8b9cd6d `
  --cache-compatibility configs/interview-embedding-cache-compatibility.json
```

성공 JSON의 핵심은 다음과 같다.

```text
stage = embedding-cache-training-ready
observation_count = 36
partition_counts = 22 / 6 / 8
target_accessed = false
next_stage = train
```

여기서 `next_stage=train`은 CLI 상태 이름일 뿐이다. 현재 고정 실험은 이미
Stage 5까지 끝났으므로 같은 training/TEST 결과를 다시 만들라는 뜻이 아니다.

## 5. 현재 실행에서 하면 안 되는 명령

다음 현재 Stage 5 명령은 다시 실행하지 않는다.

```text
osi-interview evaluate ...
--report-manifest artifacts/interview-a6d200/irvs-5-3741d772d47595093368/report-manifest.json
--test-stage-lock artifacts/interview-a6d200/irvs-5-3741d772d47595093368/test-stage-lock.json
```

코드가 재실행을 거부하지만 운영자도 다음을 지켜야 한다.

- `test-stage-lock.json`을 삭제하거나 이름을 바꾸지 않는다.
- 현재 TEST를 보고 모델·optimizer·slot 수를 변경한 뒤 같은 TEST로 비교하지
  않는다.
- 기존 report/prediction/evaluation 파일을 덮어쓰지 않는다.
- 성능이 좋지 않다는 이유로 새로운 출력 경로에 같은 TEST를 다시 실행하지
  않는다.

## 6. 새 실험을 시작하려면

새 실험은 현재 결과를 수정하는 작업이 아니다. 별도 Git worktree 또는 별도
저장소 복사본에서 새로운 plan ID, 새로운 validation/TEST 경계, 새로운 출력
root를 사용해야 한다.

권장 순서는 다음과 같다.

1. 현재 소스와 ignored artifact를 백업한다.
2. 별도 worktree를 만든다.
3. 결과를 보지 않고 새 계획, split, head 크기, metric, baseline을 먼저
   고정한다.
4. 새 plan/amendment/preflight ID를 생성한다.
5. 새 encoder/cache code라면 새 캐시를 만든다. encoder 경계가 동일하면
   compatibility 정책에 따라 기존 캐시 사용 가능성을 검증한다.
6. 새 TRAIN/VALIDATION으로 학습한다.
7. 새 TEST-stage lock과 완전히 새로운 output root를 사용한다.
8. 새 TEST도 한 번만 연다.

현재 결과를 보존한 채 head 구조만 연구하려면 TEST를 열지 않고 TRAIN과
VALIDATION까지만 사용한다. 새 head가 결정된 뒤에는 새로운 TEST 계획이
필요하다.

## 7. 새 사전-TEST 실행의 CLI 순서

아래는 현재 고정 실행을 재현하라는 명령이 아니라 **새로운 격리 실험에서의
순서**다. 각 단계가 출력한 ID를 다음 단계의 인자로 그대로 전달한다.

### 7.1 입력 support preflight

```text
osi-interview prepare
  -> preflight_id
  -> embedding_support_sha256
```

### 7.2 정확한 encoder snapshot 준비

```text
osi-interview fetch-kobigbird
  -> immutable KoBigBird snapshot path / identity

osi-interview fetch-ibm-patchtst
  -> immutable IBM snapshot path / identity
```

네트워크가 없는 경우 현재 로컬 snapshot을 그대로 보존해야 한다.

```text
KoBigBird:
artifacts/model-snapshots/kobigbird/8a37e13f8166f9c9ffbd32c4040ef0d919406b66/

IBM PatchTST:
artifacts/model-audits/ibm-granite-patchtst/7fe295d8bc8fbac8041b60ab351882634165517f/
```

### 7.3 frozen embedding cache

```text
osi-interview cache
  --preflight-manifest <새 preflight 파일>
  --preflight-id <prepare 출력>
  --kobigbird-snapshot <정확한 snapshot>
  --ibm-patchtst-snapshot <정확한 snapshot>
  --cache-root <새 cache root>
  -> embedding_cache_id
```

KoBigBird 실행이 가장 오래 걸린다. 중단된 staging은 공식 캐시가 아니며,
완료된 canonical cache manifest와 cache ID가 있어야 다음 단계로 간다.

### 7.4 캐시 검증

```text
osi-interview verify-cache
  --embedding-cache-directory <완료 cache directory>
  --embedding-cache-id <cache 출력 ID>
  --cache-compatibility <새 compatibility receipt>
```

### 7.5 CPU head 학습

```text
osi-interview train
  --embedding-cache-directory <cache>
  --embedding-cache-id <cache ID>
  --cache-compatibility <receipt>
  --training-output-root <새 training root>
  -> training_run_id
  -> training_manifest_sha256
  -> checkpoint_sha256
```

### 7.6 단일 TEST

```text
osi-interview evaluate
  --training-run-id <train 출력>
  --training-manifest-sha256 <train 출력>
  --prediction-output-root <새 root>
  --evaluation-output-root <새 root>
  --plots-root <새 root>
  --report-manifest <새 write-once 파일>
  --test-stage-lock <새 write-once 파일>
```

`evaluate`는 TEST를 실제로 여는 명령이다. run ID와 모든 output root를 다시
확인한 뒤 한 번만 실행한다.

## 8. 장애 대응

### `Executable code lock is stale`

소스 또는 고정 config가 바뀌었다는 뜻이다. 원인을 먼저 `git diff`로 확인한다.
현재 결과를 보여주기 위해 잠금을 임의 갱신하지 않는다. 새 코드 변경이
의도된 새 실험일 때만 검토 후 `scripts/update_executable_code_lock.py`를
실행한다.

### `IRVS report already exists; the fixed TEST stage cannot reopen`

정상적인 안전장치다. 현재 TEST가 이미 끝났다는 뜻이므로 재실행하지 않는다.
결과는 `show_interview_result.ps1`로 확인한다.

### cache 또는 model snapshot이 없다고 나온다

`artifacts/`는 Git에 없으므로 다른 PC에 코드를 clone한 것만으로는 실행되지
않는다. 보관한 exact snapshot/cache를 원래 경로에 복원하거나, 새 실험으로
다시 인코딩해야 한다.

### CUDA를 찾지 못한다

현재 학습은 CPU-only가 정상이다. 검증된 환경에서도
`torch_cuda_available=false`다.

### 경로가 project root 밖이라고 나온다

보안 정책상 데이터는 `data/`, 모델·결과는 `artifacts/`, 고정 config는
`configs/` 아래에서만 허용된다. 절대경로가 아니라 저장소 root에서 위의
상대경로를 사용하는 것이 가장 안전하다.

## 9. 백업 체크리스트

현재 결과를 보존하려면 Git 외에 다음 로컬 디렉터리를 별도 보관해야 한다.

- `data/processed/interview-a6d200/`
- `artifacts/interview-a6d200/`
- exact KoBigBird snapshot
- exact IBM PatchTST snapshot
- 필요하다면 provider raw data가 있는 `data/` 전체

`.env`와 provider raw data는 공개 저장소나 면접 제출물에 포함하지 않는다.
자격증명은 별도 암호화 보관하고, 결과 artifact와 섞어서 공유하지 않는다.

## 10. 면접 당일 5분 운영 루틴

1. `show_interview_result.ps1` 실행: ID와 표 확인.
2. `loss-curve.svg` 열기: epoch 15 선택과 early stopping 설명.
3. `representative-forecast-intervals.svg` 열기: 평균·불확실성 출력 설명.
4. `test-mae.svg` 열기: 기준선보다 낮았음을 먼저 인정.
5. `INTERVIEW_PACKAGE_KO.md`의 30초 답변과 파라미터 표를 기준으로 설명.
6. 질문을 받으면 “작동 증거”와 “예측력 증거”를 구분해서 답한다.
