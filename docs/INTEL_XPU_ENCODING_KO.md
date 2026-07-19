# Intel Arc 배치 4 인코딩 실행 설계와 현재 결과

## 1. 결론

기존 CPU 캐시와 완성된 IRVS 결과는 그대로 보존하고, Intel Arc `xpu:0`에서
KoBigBird 청크 배치 크기 4로 새 임베딩을 만드는 별도 실행 경로를 구현했다.
다만 현재 설치된 그래픽 드라이버가 PyTorch 2.7 XPU의 최소 버전보다 낮아 실제
XPU 인코딩은 시작되지 않았다.

```text
관측 드라이버       31.0.101.5007
최소 드라이버       32.0.101.6739
현재 PyTorch        2.7.0+cpu
필요 PyTorch        2.7.0+xpu
현재 XPU available  false
실제 XPU 캐시       생성되지 않음
기존 CPU 캐시       해시 불변
```

최소 드라이버는 Intel의
[PyTorch 2.7 Intel GPU 사전 요구사항](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-7.html)에
따른다. 드라이버 업데이트와 재부팅은 시스템 변경이므로 자동으로 수행하지 않는다.

## 2. 기존 결과와의 격리 규칙

공식 CPU 캐시 경계는 다음과 같다.

```text
directory
  artifacts/interview-a6d200/
  embedding-cache-enc-7b1f2c72/ec-b0a6f82cb4fb

cache ID
  c4cadb1f125d7cdc1361d084a0188eaafa88f955e8fd641b2f944ed8d8b9cd6d

manifest SHA-256
  4c2062f2d630a838550826e8f9b90acd6774864d4ee5809ed37b5adb853de261
```

XPU 파일은 오직 다음 ignored 경계 아래에만 생성할 수 있다.

```text
%LOCALAPPDATA%/IRVS/xpu-a6d200/
└─ py312/                     # 별도 PyTorch XPU 가상환경(장문 경로 회피)

artifacts/interview-xpu-a6d200/
├─ readiness/                 # 드라이버/XPU 가용성 영수증
├─ embedding-preflight.json   # 현재 코드에 다시 묶은 라벨 없는 지원 집합
├─ embedding-cache-batch4/    # 새 XPU 캐시
└─ run-receipts/              # 장치·스레드·태스크·시간 영수증
```

XPU 명령은 CPU 캐시 전체를 실행 전과 실행 후에 엄격히 읽고 manifest 해시를 비교한다.
둘이 다르면 XPU 실행 결과를 게시하지 않는다. CPU 캐시를 덮어쓰거나 그 디렉터리
안에 XPU 파일을 추가할 수 없다.

## 3. 배치 4의 의미

각 문서는 먼저 손실 없이 최대 4,096토큰 청크로 나뉜다. 배치 크기 4는 한 번의
KoBigBird forward에 청크를 최대 네 개까지 쌓는다는 뜻이다.

```text
일반 배치 입력  [b, 4096], 1 <= b <= 4
KoBigBird 출력  [b, 4096, 768]
```

고정 36개 관측치에는 총 217개 청크가 있다. 관측치 경계를 넘어서 청크를 섞지
않으므로 배치 1에서는 217회였던 KoBigBird forward가 배치 4에서는 정확히
70회가 된다. 호출 수는 147회, 약 67.7% 감소한다. 이것은 호출 수 감소이지
실측 시간 단축률이 아니다. 실제 속도는 드라이버, 공유 메모리, XPU 커널과
동기화 비용을 포함해 별도로 측정한다.

## 4. 스레드와 태스크 분리

### 4.1 컨트롤러 스레드 1개

메인 Python 스레드는 다음 작업만 소유한다.

1. 계획·amendment·dataset·lineage·preflight ID 검증
2. 기존 CPU 캐시의 전체 무결성과 manifest 해시 검증
3. 36개 관측치의 고정 순서 유지
4. XPU worker에 태스크 하나를 제출하고 완료를 기다림
5. XPU 출력을 CPU float32 tensor로 복사
6. safetensors 직렬화와 새 캐시의 원자적 게시
7. 마지막 CPU 캐시 재검증과 실행 영수증 기록

### 4.2 XPU worker 스레드 1개

장치 전용 worker는 다음 작업만 수행한다.

1. KoBigBird와 IBM PatchTST를 `xpu:0`, float32로 한 번 이동
2. 관측치별 KoBigBird 문서 인코딩
3. 같은 관측치의 IBM PatchTST 시장 인코딩
4. 각 태스크 뒤 `torch.xpu.synchronize(0)` 실행

worker를 여러 개 만들지 않는다. 관측치 병렬도와 queue capacity도 모두 1이다.
따라서 458MB KoBigBird 모델이 복제되지 않고, 16GB 공유 메모리에서 여러 장문
관측치의 중간 tensor가 동시에 쌓이지 않는다.

### 4.3 전체 태스크 수

새 캐시를 처음 만들 때 controller가 worker에 제출하는 상위 태스크는 다음과 같다.

| 태스크 | 횟수 | 내부 작업 |
|---|---:|---|
| runtime transfer | 1 | 두 encoder를 XPU로 이동 |
| document encode | 36 | 내부적으로 KoBigBird forward 총 70회 |
| market encode | 36 | IBM PatchTST forward 36회 |
| 재인코딩 document audit | 3 | TRAIN/VALIDATION/TEST 각 1건 |
| 재인코딩 market audit | 3 | TRAIN/VALIDATION/TEST 각 1건 |
| 합계 | 79 | 동시에 실행되는 상위 태스크는 항상 1개 |

배치 4는 Python worker 네 개를 만드는 것이 아니다. 단일 worker가 하나의
KoBigBird 호출에 네 청크를 행렬로 묶어 Arc의 EU에 전달한다.

## 5. 결정성과 안전 규칙

체크인된 `configs/interview-xpu-embedding.json`은 다음을 고정한다.

```text
device                    xpu:0
precision                 float32
KoBigBird chunk batch     4
seed                      1729
deterministic algorithms  true
controller threads        1
XPU worker threads        1
observation parallelism   1
task queue capacity       1
PyTorch intra-op threads  1
PyTorch inter-op threads  1
tokenizer parallelism     false
target access             false
```

전체 캐시 게시 후 TRAIN, VALIDATION, TEST에서 한 관측치씩 다시 인코딩한다. 새 XPU
캐시에 저장된 문서·시장 state 및 mask와 bitwise 동일해야 실행 영수증을 만든다.
CPU 캐시와 XPU 캐시의 값이 서로 bitwise 같을 필요는 없다. 서로 다른 하드웨어
backend의 부동소수점 결과를 하나의 cache ID로 섞지 않는 것이 규칙이다.

이 실험은 encoder 입력까지만 사용한다. 기존 TEST label, prediction, metric을 다시
열거나 새 장치 선택에 이용하지 않는다.

## 6. 실행 방법

그래픽 드라이버를 `32.0.101.6739` 이상으로 업데이트하고 Windows를 재부팅한 뒤
저장소 루트에서 실행한다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\setup_interview_xpu.ps1
```

이 명령은 기존 `.venv`를 변경하지 않고 ignored XPU 환경에 정확히
`torch==2.7.0+xpu`를 설치한 후 `xpu-doctor`를 실행한다. `ready=true`를 확인한 뒤:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\run_interview_xpu_cache.ps1
```

성공하면 매 관측치 완료 메시지와 함께 다음을 출력한다.

```text
stage = xpu-embedding-cache-complete
document_chunk_batch_size = 4
observation_count = 36
cpu_cache_unchanged = true
target_accessed = false
scheduler.task_counts = 실제 태스크별 횟수
cache_build_seconds = 동기화를 포함한 실측 시간
```

## 7. 현재 실행 결과와 단일 자료 속도 점검

드라이버를 `32.0.101.8132`로 업데이트하고 재부팅했다. 격리 환경은
`torch 2.7.0+xpu`, 장치 수 1, `Intel(R) Arc(TM) Graphics`, `ready=true`를
확인했다.

정식 캐시 생성 전 다음 명령으로 목표 10청크에 가장 가까운 자료 하나만 점검했다.

```powershell
& "$env:LOCALAPPDATA\IRVS\xpu-a6d200\py312\Scripts\python.exe" `
  scripts\benchmark_xpu_single_observation.py `
  --driver-version 32.0.101.8132 --target-chunks 10
```

정확히 10청크인 자료가 선택됐으며 배치 4에서 KoBigBird forward는 3회였다.

```text
support restore             20.019962 s
model load                   6.273447 s
XPU model transfer           0.420488 s
cold KoBigBird document     23.616611 s
warm KoBigBird document     13.818160 s
cold IBM PatchTST market     1.719898 s
warm IBM PatchTST market     0.023781 s
document/market exact        true / true
target accessed              false
```

이 점검은 동일 입력을 cold/warm으로 한 번씩 실행해 장치 초기화 비용을 분리하고
bitwise 재현성을 검사한 것이다. 정식 XPU 캐시는 만들지 않았다. 전체 36건 실행은
별도의 `run_interview_xpu_cache.ps1` 명령으로만 시작한다.
