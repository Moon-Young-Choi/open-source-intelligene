# open-source-intelligene: 프로젝트 전체 현황 및 구현 계획

> **문서 상태:** 2026-07-18 16:04 KST 기준 통합 현황<br>
> **용도:** 새 계정, 새 AI, 또는 새 협업자가 채팅 기록 없이 프로젝트의 목표,
> 실제 구현 범위, 미구현 범위, 다음 실행 순서를 한 번에 파악하기 위한 기준 문서<br>
> **보안:** API 키, 토큰, 원천 응답 본문은 이 문서에 기록하지 않는다.

이 문서는 [PROJECT_CHARTER.md](PROJECT_CHARTER.md),
[PROJECT_STATE.md](PROJECT_STATE.md), [DECISIONS.md](DECISIONS.md),
[WORKLOG.md](WORKLOG.md), 코드, 테스트, 그리고 워크스페이스 manifest를 대조해
작성한 현재 기준선이다. 장기 원칙은 Charter, 즉시 다음 작업은 State, 변경 이력은
append-only Worklog가 각각 최종 권위다.

## 1. 프로젝트 정체성과 연구 질문

`open-source-intelligene`는 한국 상장사의 DART 공시 원문과 공시 이전의 KRX
시장 경로를 결합해, 사람이 미리 이름 붙이지 않은 잠재 표현을 학습하고 그 공시가
**실제로 거래 가능해진 뒤**의 수익률·변동성 경로 분포를 예측할 수 있는지 검증하는
point-in-time(PiT) 금융공학 연구 시스템이다.

핵심 연구 질문은 다음과 같다.

> 공시의 완전한 문서 구조와 텍스트, 그리고 공시 전에만 관측 가능한 시장 경로가
> 결합될 때, 다음 거래 가능 시점 이후의 가격 경로 분포에 관한 재현 가능한 예측
> 정보를 학습할 수 있는가?

이는 알파를 주장하거나 실거래를 권유하는 프로젝트가 아니다. 예측력이 없다는
결과도 누수 없는 검증을 통과한 정직한 연구 결과로 취급한다.

### 1.1 PWR-Scan과의 관계

PWR-Scan은 현재 이 프로젝트의 코드·데이터·평가 계약에 결합하지 않는다. 두 작업은
포트폴리오에서 각각 독립적인 연구개발 역량을 보여 줄 수 있지만,
`open-source-intelligene`의 MVP는 DART × KRX 일별 데이터 계약에만 집중한다.

### 1.2 사람이 정의한 이벤트를 쓰지 않는다는 뜻

여기서 “사건을 구조화한다”는 것은 `M&A`, `호재`, `실적 서프라이즈`, 감성 점수처럼
사람이 만든 이벤트 라벨을 붙인다는 뜻이 아니다. 하나의 DART 접수번호(`rcept_no`)를
아래처럼 버전·시간·근거가 연결된 연구 객체로 만드는 뜻이다.

```text
발행사 식별자 + 접수일 + 불변 원문 ZIP
  -> ZIP 멤버 전체 inventory와 개별 hash
  -> 문단 / 제목 / 목록 / 표 셀 / DOM 위치
  -> 학습된 문서 latent slot
  + 접수일 이전에만 존재했던 시장 경로
  -> 거래 가능 시점 이후의 확률적 시장경로 예측
  -> 근거 block pointer + calibration + 제약 조건 replay
```

즉, 모델 내부 잠재변수는 블랙박스여도 된다. 반면 아래 네 가지는 절대 블랙박스가
되어서는 안 된다.

- 어떤 원문에서 왔는지(artifact hash와 문서 block provenance)
- 언제 이용 가능했는지(point-in-time cutoff)
- 어느 거래 종목과 연결됐는지(DART/KRX identifier resolution)
- 어떤 시점과 가격에서 거래 가능하다고 가정했는지(execution contract)

## 2. 고정된 연구 원칙과 MVP 제외 범위

### 2.1 고정 원칙

| 주제 | 현재 결정 |
|---|---|
| 입력 특성 | 수작업 공시 유형, 감성 bucket, 재무비율을 모델 입력으로 쓰지 않음 |
| 문서 입력 | 대표 페이지가 아닌 DART 원문 ZIP 전체를 구조 보존 형태로 사용 |
| 시장 입력 | 공시일보다 엄격히 이전인 raw 일별 시장 경로만 사용 |
| 잠재표현 | 사람이 해석하지 못하는 latent variable/slot 학습을 허용 |
| 시간 규칙 | 접수일 당일 또는 이후 시장 데이터가 문서·시장 encoder 입력에 섞이면 실패 |
| 정정공시 | 기존 공시를 덮어쓰지 않고 별도의 접수/버전 객체로 보존 |
| 검증 | expanding walk-forward, purge, calibration, 거래비용/제약 replay가 필요 |
| 데이터 | 원천, bronze, silver, 모델 artifact와 credential은 Git에 넣지 않음 |

### 2.2 MVP에서 하지 않는 것

- LLM prompt, LLM이 만든 이벤트 라벨, 수작업 이벤트 taxonomy
- 일별 API만으로 추정한 intraday 공시 시각 또는 intraday 거래 주장
- 거래정지·상장/상장폐지·식별 불명 종목의 forward fill 또는 임의 보정
- 실거래 주문, 실시간 portfolio 운영, 수익률 마케팅
- DART 문서나 KRX 데이터를 권리 검토 없이 재배포
- 외부 포크의 Git history나 코드를 무단으로 메인 저장소에 vendoring

## 3. 핵심 point-in-time 계약

공시 접수일을 `D`라고 둔다. OpenDART index는 일별 접수일만 제공하므로, 접수번호
또는 페이지 순서로 intraday 공개 시각을 추측하지 않는다.

| 요소 | 일별 MVP의 고정 규칙 |
|---|---|
| 문서 입력 | `D`에 색인된 불변 원문 ZIP의 해당 버전 |
| 시장 문맥 마지막 날 | `D`보다 엄격히 이전인 마지막 관측 XKRX session |
| 최초 진입 가능일 | `D`보다 엄격히 이후인 첫 관측 XKRX session의 시가 |
| 기본 horizon | 1, 3, 5 observed sessions |
| `h`일 target | `h`번째 session 종가 / 최초 진입 session 시가 - 1 |
| 비용·슬리피지 | source label이 아니라 이후 execution replay에서 적용 |

예를 들어 금요일에 접수된 공시는, 같은 금요일 장중·종가를 보지 않고 다음 관측
거래일 시가부터만 거래 가능하다고 취급한다. 이는 보수적이지만 일별 데이터만으로
감사 가능한 계약이다.

```mermaid
flowchart LR
    A["OpenDART immutable ZIP"] --> B["member inventory + DOM/table blocks"]
    B --> C["document encoder / learned latent slots"]
    D["KRX sessions strictly before D"] --> E["causal market encoder"]
    C --> F["fusion"]
    E --> F
    F --> G["probabilistic post-execution path decoder"]
    G --> H["evidence pointers / calibration / constrained replay"]
```

여기서 decoder는 문장을 생성하는 언어 decoder가 아니라, 미래 수익률·변동성·경로
분포를 복원하는 확률적 path head를 뜻한다.

## 4. 데이터 원천, 식별자, 저장 계약

### 4.1 공식 원천

| 공급자 | 현재 사용하는 기능 | canonical 결과 |
|---|---|---|
| OpenDART | `corpCode.xml` | 법인코드, 회사명, 최신 stock code |
| OpenDART | `list.json` | 접수번호, 접수일, 법인·종목 식별자, 보고서명, 정정 lineage |
| OpenDART | `document.xml` | 해당 접수번호의 원문 ZIP 전체 |
| KRX Data Marketplace Open API | KOSPI/KOSDAQ 일별 거래정보 | OHLCV, 거래대금, 시가총액, 상장주식수 등 raw fields |
| KRX Data Marketplace Open API | KOSPI/KOSDAQ 종목 기본정보 | ISIN, short ticker, 상장 metadata |

Convenience library의 표는 향후 조사에 사용할 수 있어도 canonical dataset은 반드시
공식 API 응답에서 만든다.

### 4.2 식별자 연결 규칙

```text
DART disclosure     = corp_code + stock_code + rcept_no
KRX daily bar        = trade_date + raw short ticker
KRX instrument       = as_of_date + ISIN + short ticker

daily.raw_short_ticker == instrument.ISU_SRT_CD
```

DART 법인코드는 거래 종목의 영구 식별자가 아니다. 따라서 접수 시점의 DART
`stock_code`만으로 미래 종목 master를 가져와 보정하지 않으며, market-context cutoff
이전 또는 당일의 KRX instrument snapshot으로만 해소한다. 같은 ticker와 같은 기준일에
서로 다른 instrument row가 나오면 임의 선택하지 않고 관측치를 제외한다.

### 4.3 저장 영역과 provenance

| 영역 | 내용 | 저장 방식 |
|---|---|---|
| `data/raw/` | API의 정확한 원문 bytes (ZIP/JSON) | content SHA-256, immutable manifest |
| `data/bronze/` | API 응답을 canonical dataclass 형태로 바꾼 JSONL | source raw SHA와 함께 저장 |
| `data/silver/` | DART member inventory와 구조 보존 block JSONL | `rcept_no`, archive SHA, normalizer version 포함 |
| `data/processed/` | 향후 dataset manifest와 학습용 예제 | 아직 구현 전 |
| `artifacts/`, `checkpoints/`, `mlruns/` | 향후 모델·실험 결과 | 아직 구현 전 |

`SnapshotStore`는 같은 content를 다시 받으면 기존 immutable artifact를 재사용하고,
다른 content로 기존 artifact를 덮어쓰지 않는다. manifest에는 credential query string이
redact된 URL만 남긴다.

### 4.4 credential 및 권리

- 로컬 `.env` 또는 process environment에서만 `DART_API_KEY`, `KRX_AUTH_KEY`를 읽는다.
- OpenDART key는 query parameter가 필요하지만 persistence 전에 URL에서 redaction한다.
- KRX key는 `AUTH_KEY` HTTP header로만 보내며 URL에 넣지 않는다.
- `.env`, `data/raw/`, `data/bronze/`, `data/silver/`, model artifact는 Git ignore 대상이다.
- KRX의 실제 서비스 승인 범위, quota, 재배포·표시 권리는 실응답 수집과 함께 다시
  확인해야 한다.

## 5. 현재 워크스페이스와 공개 저장소 구성

```text
open-source-intelligene-workspace/
├─ open-source-intelligene/      # 메인 연구 시스템 (이 문서의 대상)
├─ forks/
│  ├─ KoBigBird/                 # 한국어 장문 문서 encoder 후보
│  └─ PatchTST/                  # causal market-path encoder 후보
├─ repositories.json             # 원격, 역할, 통합 방식을 기록한 manifest
├─ scripts/                      # status / fetch / bootstrap / fork 관리
├─ ENVIRONMENTS.md               # 환경 격리 정책
└─ open-source-intelligene.code-workspace
```

### 5.1 메인 저장소 상태

- 초기 기준선은 `main`의 commit `e1b6577` (`Initial open-source-intelligene
  foundation`)으로 기록됐다.
- 공개 GitHub 원격은
  [`Moon-Young-Choi/open-source-intelligene`](https://github.com/Moon-Young-Choi/open-source-intelligene)이며,
  local `main`은 `origin/main`을 추적한다.
- 코드·문서·synthetic fixture는 다른 기기에서 clone해 이어갈 수 있다. `.env`와
  Git-ignored DART/KRX raw·bronze·silver data는 원격에 올라가지 않으므로 별도의
  권리 준수 재수집·보관 정책이 필요하다.
- 앞으로도 사용자의 별도 승인 없이 commit/push, 공개 범위 확대, remote 권한 변경을
  하지 않는다.

### 5.2 이미 확보한 editable fork

| 저장소 | fork / upstream | branch | 라이선스 | 예정 역할 | 현재 상태 |
|---|---|---|---|---|---|
| KoBigBird | `Moon-Young-Choi/KoBigBird` / `monologg/KoBigBird` | `feature/open-source-intelligene-integration` | Apache-2.0 | 한국어 장문 document encoder 후보 | 포크만 존재, adapter 미구현 |
| PatchTST | `Moon-Young-Choi/PatchTST` / `yuqinie98/PatchTST` | `feature/open-source-intelligene-integration` | Apache-2.0 | causal market-path encoder 후보 | 포크만 존재, adapter 미구현 |

두 포크는 메인 저장소와 독립 Git history 및 독립 Python 환경을 유지한다. upstream을
메인에 복사하지 않고, adapter protocol, pinned revision, contract test로 통합한다.

KoBigBird는 legacy PyTorch 1.8.1 / Transformers 4.11.3, PatchTST는 legacy PyTorch
1.11.0 계열을 전제한다. 메인 프로젝트(Python 3.11-3.12)에 이 의존성을 그대로
섞지 않고 adapter branch에서 modernisation/compatibility audit를 먼저 수행한다.

### 5.3 계획에는 있으나 아직 통합하지 않은 공개 구성요소

| 후보 | 예정 방식 | 역할 | 현재 상태 |
|---|---|---|---|
| `FinanceData/OpenDartReader` | package dependency 조사 후보 | DART 수집 참고 | 직접 공식 OpenDART client가 이미 구현되어 있어 채택 미결정 |
| `microsoft/unilm:markuplm` | reference only | DOM/XPath embedding 설계 참고 | 미통합 |
| `google-research/google-research:slot_attention` | 출처 표기한 최소 clean implementation | latent disclosure slots | 미구현 |
| `deepmind-research:perceiver` | reference only | latent bottleneck / output-query 설계 | 미통합 |
| `lucidrains/vector-quantize-pytorch` | optional dependency | residual VQ 실험 | 미통합 |
| `bayesiains/nflows` | optional dependency | conditional path-flow 실험 | 미통합 |

추가 저장소를 단순히 많이 포크하는 것은 목표가 아니다. 각 후보는 interface와
license/compatibility 필요성이 확인될 때만 pin과 attribution을 남겨 사용한다.

## 6. 현재까지 실제로 구현된 내용

### 6.1 설정, 경로, 오류·보안 경계

| 구성 | 구현 내용 |
|---|---|
| `ingestion/config.py` | dependency 없는 `.env` loader, process env 우선, credential 누락 시 값 없는 typed error, data root override |
| `ingestion/http.py` | 테스트 가능한 HTTP transport protocol, 표준 library GET transport, URL sensitive-query redaction |
| `ingestion/errors.py` | credential/network/service/payload/document-unavailable/immutable-conflict typed failure |
| `paths.py` | project/workspace/fork path 경계와 fork path escape 검사 |
| `.gitignore` | credential, venv, raw/bronze/silver, processed data, checkpoint, MLflow, binary artifact 제외 |

### 6.2 OpenDART 수집 client

`ingestion/dart.py`의 `DartClient`는 다음을 구현했다.

- `corpCode.xml` ZIP 다운로드 및 기업코드 XML parse
- `list.json`의 page iteration, 최대 92일 whole-market window guard, 시장 구분
  (`Y/K/N/E`), correction row 보존
- `document.xml`의 접수번호 단위 원문 ZIP 수집 및 안전한 ZIP inventory
- DART가 문서 미제공 status를 반환하는 경우의 typed `DocumentUnavailable`
- leading zero를 보존하면서 6자리 대문자 영숫자 KRX short code를 검증
  (실제 데이터에서 `0068Y0`을 확인해 숫자 전용 가정을 제거함)

### 6.3 KRX client (코드 구현, 실응답 미검증)

`ingestion/krx.py`의 `KrxClient`는 다음 계약을 구현했다.

- KOSPI/KOSDAQ별 daily market 및 instrument master endpoint mapping
- `AUTH_KEY` header 인증, `basDd` request parameter, JSON data block 추출
- daily row를 `MarketBar`로 변환: 시가·고가·저가·종가, volume, turnover,
  market cap, listed shares
- instrument row를 `InstrumentSnapshot`으로 변환: ISIN, short ticker,
  이름, 상장일, security group 등
- 날짜·Decimal·정수 parsing 및 malformed payload rejection

아직 KRX key를 넣어 실제 KOSPI/KOSDAQ 응답 스키마를 확인하지 않았으므로, endpoint
field의 현실적 변형, historical instrument master의 의미, 가격 조정 방식, quota를
확정했다고 말할 수 없다.

### 6.4 immutable 수집 파이프라인

`ingestion/storage.py`와 `ingestion/pipeline.py`는 다음을 구현했다.

- raw source bytes의 SHA-256 및 compact content-addressed filename
- source URL, 수집 시각, query metadata, record count를 가진 immutable manifest
- DART 기업코드, 공시 page, 원문 document, KRX daily/instrument snapshot의
  raw + canonical JSONL persistence
- DART document normalisation 결과가 정확히 같은 raw archive hash에서 나왔는지
  확인한 뒤에만 silver artifact로 저장
- `DocumentBundleRef`에 raw archive와 silver entries/blocks artifact hash를 연결

### 6.5 DART 원문 ZIP normalizer

`document/normalizer.py`의 `DartDocumentNormalizer`는 현 시점의 가장 중요한
문서 경계 구현이다.

**안전성과 손실 방지 정책**

- archive를 디스크에 풀지 않고 ZIP order로 읽음
- member 수, 전체/개별 uncompressed size, compression ratio guard
- duplicate member name, path traversal, NUL/drive path, encryption 거부
- XML/HTML encoding declaration을 고려해 UTF-8-sig, UTF-8, CP949, EUC-KR을
  strict decode; replacement character로 조용히 손상시키지 않음
- entity declaration은 거부하고, well-formed XML은 strict parser,
  legacy/malformed markup은 deterministic stdlib HTML recovery parser 사용

**구조 보존 출력**

- 모든 ZIP member에 name, entry index, SHA-256, byte count, encoding, parser,
  parse status/error를 기록
- paragraph, heading, list item, table caption, native table cell을 block으로 생성
- 각 block에 source entry, DOM path, parser namespace, table ID, parent table,
  row/column, rowspan/colspan, `th`/`td` 정보를 보존
- 빈 표 셀도 source 구조의 일부로 유지
- nested table 텍스트가 outer cell에 중복되지 않게 처리
- XBRL은 inventory에는 남기되 `skipped_xbrl`로 분리; MVP text encoder에 섞지 않음

### 6.6 point-in-time 관측치와 label builder

`pit/`에는 다음의 순수 dataclass 기반 경계가 구현되어 있다. 이 계층은 아직 disk의
artifact를 직접 읽지 않으므로 synthetic fixture만으로도 네트워크 없이 검증 가능하다.

| 구성 | 현재 행동 |
|---|---|
| `ObservedSessionCalendar` | 실제 whole-market KRX daily snapshot에서 얻을 관측 session만 사용; holiday table를 하드코딩하지 않음 |
| `DailyObservationBuilder` | `D` 이전 lookback(기본 60) bars만 수집, cutoff 이후 instrument master를 거부, missing/duplicate context bar를 거부 |
| instrument resolver | cutoff 이하 최신 master만 사용하고 같은 날짜의 conflicting candidate가 있으면 fail-closed |
| `DailyDatasetExampleBuilder` | 정확히 같은 `rcept_no`의 `DocumentBundleRef` + pre-event context + execution 이후 raw future bars를 하나의 example로 결합 |
| `ExecutionPathLabel` | 1/3/5 horizon raw bars, entry session open, horizon close 기반 target을 생성; missing open/중간 bar/비양수 close/중복 bar를 거부 |

미래 bar는 `ExecutionPathLabel`에만 존재하며 document 또는 market encoder의 입력으로 전달하면 안 된다. 이 분리는 실제 KRX artifact reader가 구현될 때도 유지해야 한다.

### 6.7 현재 사용 가능한 CLI

패키지 설치 뒤 `osi-ingest`, 또는 Python module로 아래 command를 쓸 수 있다.

```powershell
# 공통 옵션: --env-file <local.env>, --data-root <ignored-data-path>
osi-ingest dart-corp-codes
osi-ingest dart-index --start 2024-01-02 --end 2024-01-02 --market Y
osi-ingest dart-document <14-digit-rcept-no> --normalize
osi-ingest krx-daily --date 2024-01-02 --market KOSPI
osi-ingest krx-instruments --date 2024-01-02 --market KOSPI
```

아직 `osi-dataset build-daily`, backfill scheduler, training, evaluation CLI는 없다.

### 6.8 실제 OpenDART smoke collection 증거

2026-07-18에 local DART credential을 값 없이 확인한 뒤 작은 실제 수집을 완료했다.

| 작업 | 결과 |
|---|---|
| corporation-code archive | raw SHA-256 prefix `d83d78e985b9de69e1a7` 저장 |
| 2024-01-02, market `Y` disclosure index | 2 page, 132 row 저장 |
| receipt `20240102800001` | 원문 ZIP 1 member, silver structural block 61개 생성 |
| document raw archive | SHA-256 prefix `2125a026ba15c97e0dbf` |

정확한 hash, artifact hash, 시점은 [WORKLOG.md](WORKLOG.md)에 남아 있다. 원천 파일은
의도적으로 local Git-ignored data zone에만 존재한다.

### 6.9 테스트와 검증 범위

현재 마지막 검증은 Ruff 통과 및 `pytest` **25개 통과**다. 기본 테스트는 외부 API를
호출하지 않고 test transport와 synthetic dataclass를 사용한다.

| 테스트 파일 | 검증 내용 | 수 |
|---|---|---:|
| `test_dart_client.py` | key redaction, corp code, pagination/correction, document unavailable | 3 |
| `test_krx_client.py` | header auth, raw OHLCV normalisation, ticker/ISIN join shape | 2 |
| `test_snapshot_store.py` | immutable artifact와 최초 manifest 보존 | 1 |
| `test_document_normalizer.py` | 표 구조, Korean legacy encoding, nested/empty table, XBRL, unsafe ZIP/entity | 6 |
| `test_document_pipeline.py` | silver row와 raw ZIP hash linkage | 1 |
| `test_pit_calendar.py` | Friday/weekend timing, same-day leakage rejection | 3 |
| `test_pit_observations.py` | pre-event context, future master rejection, ambiguous master rejection | 3 |
| `test_pit_dataset.py` | document binding, future path target, missing open/bar rejection | 4 |
| `test_workspace_layout.py` | main root와 adjacent fork layout | 2 |

## 7. 아직 구현되지 않은 부분

아래는 디렉터리만 있거나 계획/문서에만 존재하는 부분이다. 구현 완료로 표현하면 안 된다.

### 7.1 데이터·dataset 계층

- 실제 KRX credentials로 KOSPI/KOSDAQ daily 및 instrument master response 검증
- KRX 응답의 schema fixture, service error/quota handling, rate-limit/backfill policy
- bronze/silver manifest + JSONL을 canonical dataclass로 복원하는 reader/catalog
- document blocks artifact가 존재하고 encoder 대상 block이 하나 이상인지 확인하는 eligibility
- `osi-dataset build-daily` 등 별도 dataset build CLI
- index → document archive → KRX snapshots를 작은 완결 pilot 기간에서 orchestration하는 backfill
- correction, missing document, halt, delisting, ticker reuse/market move, 신규상장 edge case의 실제 데이터 테스트
- data coverage, exclusion reason, snapshot hash를 포함한 processed dataset manifest

### 7.2 document/market model 계층

- KoBigBird adapter와 modern dependency compatibility audit
- long-document chunking/tokenisation, block metadata·DOM/XPath/relative position embedding protocol
- learned latent slot aggregation (slot-attention-inspired clean implementation 후보)
- evidence pointer를 block/artifact까지 역추적하는 encoder output contract
- PatchTST adapter 또는 동일 계약의 causal market encoder
- raw market field normalisation을 training fold 안에서만 fit하는 protocol
- document latent와 market latent의 fusion/cross-attention
- multi-horizon probabilistic path decoder; distribution family, loss, calibration target 결정
- optional residual VQ 또는 conditional normalising flow 실험

### 7.3 학습·평가·거래 replay 계층

- train/validation/test를 시간순으로 확장하는 walk-forward splitter와 5-session purge
- seed, config, dependency revision, dataset hash, checkpoint, experiment tracking
- declared naive comparator와 learned ablation: document 없음, market 없음, structure metadata 없음, shuffled timing 등
- NLL/CRPS/quantile coverage 같은 distribution calibration, ranking/directional diagnostics
- validation에만 맞춘 signal rule, turnover, fees, slippage, capacity, tradability exclusion replay
- evidence UI/리포트: 예측 하나를 raw ZIP → member → silver block → input cutoff → output으로 추적
- 결과표, model/data card, thesis/portfolio report, 데모. 실거래 시스템은 범위 밖

### 7.4 저장소·환경·운영 계층

- 공개 원격 이후의 branch/PR/release 정책과 raw-data 재현성·보관 정책
- first commit 전에 `data/samples/.gitkeep`, report template 등 추적 대상과 local-only 대상 최종 검토
- KoBigBird/PatchTST fork의 compatibility branch 작업과 pinned revision lock
- `CITATIONS.bib`에 실제 사용 논문/소프트웨어 버전 추가
- `THIRD_PARTY_NOTICES.md`에 실제 도입 코드 및 attribution 기록
- 상위 폴더 rename 완료, Windows venv 재생성, Git `safe.directory` 재등록

## 8. 단계별 구현 계획과 완료 조건

### Phase 0 - 작업공간 안정화와 재현성 기반

**목표:** 코드와 데이터가 갈라지지 않도록 현재 local workspace를 안전하게 정리한다.

1. 폴더 이름 변경 lock을 해제한 뒤 `Portfolio Clearification 2`에서 숫자를 제거한다.
2. 이동 뒤 main/PWR 관련 venv를 새로 만들고 editable package를 재설치한다.
3. 새 경로에 main 및 fork Git safe-directory를 등록하고 workspace 파일을 새 위치에서 다시 연다.
4. 초기 commit과 공개 remote 연결은 2026-07-18에 완료됐다. 이후 branch/PR/release
   정책은 연구 진행에 맞춰 별도 결정한다.

**완료 조건:** 새 경로의 venv에서 lint/test가 통과하고, workspace script와 fork 상태 확인이 정상 동작한다.

**현재 blocker:** 목표 폴더는 비어 있지만 Windows가 source와 target을 사용 중으로 보고한다. 두 번의 안전한 rename 시도는 파일 이동·복사·삭제 없이 중단됐다. Codex/Explorer/terminal의 lock을 해제하거나, 사용자가 별도의 copy-and-switch migration을 명시적으로 승인해야 한다.

### Phase 1 - KRX 실응답 계약 검증

**선행 입력:** local `.env`의 `KRX_AUTH_KEY`와 필요한 네 KRX service approval.

1. 한 거래일에 KOSPI와 KOSDAQ 각각 `krx-daily`, `krx-instruments`를 실행한다.
2. key 값 대신 response metadata, row count, field name, hash만 기록한다.
3. `BAS_DD`, `ISU_CD`, `ISU_SRT_CD`, market label, numeric fields의 실제 schema를 확인한다.
4. instrument master가 과거 기준일 상태를 반환하는지, raw price가 corporate action에 대해 어떤 정의인지, quota/error payload가 어떤 형태인지 문서와 함께 확인한다.
5. minimal/redacted fixture와 validation test를 추가한다.

**완료 조건:** 실제 KOSPI/KOSDAQ response가 canonical dataclass로 손실 없이 변환되고, 오류·빈 데이터·schema drift를 test로 재현할 수 있다.

### Phase 2 - artifact reader와 PiT dataset build

1. manifest + JSONL reader를 만들어 ISO date와 Decimal을 canonical type으로 복원한다.
2. whole-market snapshot으로 session calendar를 만들고, DART index/document/silver/instrument/daily bar artifact를 hash와 version 기준으로 탐색한다.
3. 이미 구현된 `DailyDatasetExampleBuilder`로 60-session context와 1/3/5 label을 생성한다.
4. 누락된 open/bar, unresolved instrument, duplicate/conflict, correction version, document block 부재를 reason code와 함께 제외한다.
5. processed dataset에는 observation ID, source artifact hashes, normalizer version, cutoff, entry/exit sessions, exclusion statistics를 기록한다.
6. ingestion과 섞지 않은 별도 dataset CLI를 추가한다.

**완료 조건:** 한 고정 pilot window를 clean local environment에서 다시 build했을 때 예제 수, exclusion 이유, artifact hash, labels가 일치한다.

### Phase 3 - 작은 완결 pilot과 data-quality gate

1. 대규모 역사 backfill 전에 작은 연속 기간을 선택해 DART index, 필요한 document ZIP, KRX snapshots를 완결 수집한다.
2. document unavailable, malformed HTML, XBRL-only archive, correction, halt, listing change 등의 실제 빈도를 보고한다.
3. input cutoff보다 미래가 섞이는 synthetic/real regression test를 강화한다.
4. dataset coverage와 survivorship/selection bias의 한계를 데이터 카드에 기록한다.

**완료 조건:** 모든 retained example이 raw source까지 traceable하고, 모든 exclusion이 의도된 fail-closed rule로 설명된다.

### Phase 4 - encoder adapter 계약

1. main repo에 작은 `DocumentEncoder`와 `MarketEncoder` interface를 정의한다.
2. KoBigBird fork에서 modern adapter 가능성을 audit하고, tokenizer/chunking/attention-mask output을 main contract로 맞춘다.
3. Document block의 text, block kind, DOM/table metadata를 입력하는 embedding 설계를 결정한다. MarkupLM은 design reference이지 바로 의존성이 아니다.
4. PatchTST fork 또는 동등한 causal adapter에서 60-session raw market path만 처리하도록 mask와 shape를 검증한다.
5. 각 adapter revision, license, dependency lock, input/output contract test를 기록한다.

**완료 조건:** main Python environment에서 legacy dependency를 오염시키지 않고, fixture document/market path가 deterministic embedding을 반환한다.

### Phase 5 - latent fusion과 확률적 decoder

1. 문서 block embedding에서 소수의 learned latent slots를 만든다.
2. market encoder output과 document slots를 fusion/cross-attention으로 결합한다.
3. decoder는 1/3/5 horizon의 path distribution을 출력한다. 첫 버전의 출력 parameterisation, loss, calibration metric은 config/decision record에 명시한다.
4. evidence pointer는 high-attention/selected block을 raw archive와 silver block으로 역참조할 수 있어야 한다.
5. residual VQ와 flow는 baseline 경계가 안정된 뒤 optional ablation으로만 추가한다.

**완료 조건:** 시간순 training fold만 사용해 end-to-end forward/backward pass, checkpoint, sampled forecast, source evidence pointer를 재현할 수 있다.

### Phase 6 - walk-forward 연구 검증과 거래 가능성 평가

1. expanding walk-forward split과 5-session purge를 구현한다.
2. 각 fold에서 normalisation·threshold·hyperparameter를 과거 training/validation 데이터만으로 정한다.
3. forecast distribution의 calibration, ranking, directional result, horizon별 stability를 평가한다.
4. execution replay에서 next-session entry, fees, slippage, turnover, capacity, halt/untradable exclusion을 적용한다.
5. document-only, market-only, 구조 정보 제거, timing shuffle 등의 ablation을 수행한다.

**완료 조건:** headline 성과와 동일한 cutoff/비용/coverage 가정으로 재현되는 report와 negative result를 포함한 ablation table이 존재한다.

### Phase 7 - 연구 산출물과 포트폴리오 전달

1. 데이터 계약, model card, data card, dependency/license notices, experiment index를 정리한다.
2. 대표 prediction을 evidence pointer와 함께 보여 주는 정적 report 또는 안전한 local demo를 만든다.
3. 방법론, PiT 방어, 한계, 결과, 재현 명령을 담은 연구 문서를 작성한다.
4. public release 여부는 data license, source code license, credential/PII 여부를 재검토한 뒤 별도로 결정한다.

**완료 조건:** 제3자가 raw data 권리를 침해하지 않는 범위에서 코드·config·synthetic fixture·문서만으로 연구 방법과 검증 절차를 이해할 수 있다.

### Phase를 넘기기 전에 명시해야 할 설계 질문

아래 항목은 방향은 정해졌지만 아직 단일 정답을 결정하지 않았다. 임의 구현으로
고정하지 말고, 실제 source 검증 또는 pilot 결과를 본 뒤 `DECISIONS.md`에 남긴다.

| 질문 | 결정이 필요한 이유 |
|---|---|
| KOSPI/KOSDAQ session calendar 결합 | 두 whole-market snapshot의 일시적 결측 시 합집합/교집합과 exclusion 정책이 필요 |
| 부분 parse 실패 document의 eligibility | 일부 member가 실패한 bundle을 mask로 쓸지, 전체 제외할지 정보 손실과 bias가 다름 |
| 장문서 chunking/ordering | full ZIP 원칙과 GPU token budget의 충돌을 의미 기반 선택 없이 해결해야 함 |
| initial latent/fusion algorithm | slot attention, Perceiver-style bottleneck, cross-attention 가운데 첫 learned baseline을 고정해야 함 |
| decoder distribution | quantile, mixture, flow 등 target family에 따라 loss와 calibration metric이 달라짐 |
| comparator 정의 | unconditional, market-only, document-only, fusion을 같은 fold/universe에서 비교해야 함 |
| correction fold grouping | 원문과 정정본이 train/test에 흩어져 사실상 같은 정보를 공유하지 않게 해야 함 |
| replay decision rule | long-only 여부, score-to-position, 비용·슬리피지·capacity·limit rule은 source label과 분리해 검증해야 함 |
| raw-data 재현성 범위 | Git ignore data를 같은 PC 외에서 보관/재수집/권리 관리하는 정책이 필요 |

`purge_sessions: 5`는 현재 최대 horizon 5에 맞춘 초기 설정이다. horizon 또는 correction
grouping이 바뀌면 embargo/purge 길이도 함께 재검토한다.

## 9. 가장 가까운 실행 순서

KRX key가 아직 없다는 현재 상태에서, 순서를 바꾸지 말아야 한다.

1. 사용자가 local `.env`에 `KRX_AUTH_KEY`를 입력한다.
2. KOSPI/KOSDAQ 한 날짜씩 daily/instruments smoke collection을 한다.
3. 실제 schema fixture와 client validation을 확정한다.
4. bronze/silver reader 및 `osi-dataset build-daily`를 구현한다.
5. 작은 pilot을 완결 build하고 data-quality gate를 통과시킨다.
6. 그 뒤에만 KoBigBird/PatchTST adapter와 neural architecture를 구현한다.
7. 모델 training 뒤에만 walk-forward/거래 replay로 넘어간다.

이 순서는 “먼저 모델을 만들고 나중에 누수를 고치는” 상황을 막기 위한 것이다. 현재
`DailyDatasetExampleBuilder`는 준비됐지만 실제 KRX artifact reader가 없으므로, KRX
실응답 검증 전에 neural model 구현으로 건너뛰면 안 된다.

## 10. 주요 위험과 방어책

| 위험 | 현재/향후 방어 |
|---|---|
| time leakage | strict `D-1` context, `D+` execution, future bar와 input 분리, PiT tests |
| intraday 시간 추정 | 일별 MVP에서는 하지 않음; intraday는 별도 source/version 필요 |
| ticker 재사용·market 이동 | cutoff 이하 instrument snapshot, ambiguity fail-closed, ISIN 보존 |
| document parser 손실 | archive/member hash, strict decode, fallback parser, table/DOM provenance, XBRL 분리 |
| ZIP 공격/비정상 source | path/encryption/size/compression/entity guard |
| data overwriting | content-addressed immutable artifacts, manifest first-write policy |
| KRX schema/권리 불확실성 | one-day smoke + fixture + source terms review 후에만 backfill |
| legacy fork dependency 충돌 | fork isolation, modern adapter, main env 미오염 |
| 결과 과장 | calibration/ablation/cost replay, negative result 허용, live trading 제외 |
| 계정 교체·채팅 손실 | `AGENTS.md`, Charter, State, Decisions, append-only Worklog |
| 코드·문서 로컬 저장소 유실 | 공개 `origin`에 baseline이 있으나, ignored raw data와 credential은 별도 보관·재수집 필요 |

## 11. 계정·AI 간 연속 작업 규칙

프로젝트를 수정하는 계정/AI는 다음 순서를 따른다.

1. repository root의 [AGENTS.md](../AGENTS.md)를 읽는다.
2. 이 Overview, Charter, Current State, Decisions, Worklog를 읽는다.
3. `git status --short`를 확인하고 기존 uncommitted 변경을 사용자 소유로 취급한다.
4. secret/raw data를 출력하거나 로그에 넣지 않는다.
5. material change(코드, schema, data contract, dependency, model choice, experiment,
   external source operation, topology 변경) 뒤에는 State를 갱신하고 Worklog 끝에
   KST 시각의 항목을 append한다.
6. durable trade-off이면 Decisions에 새 항목을 추가한다.
7. commit, push, fork, 공개, external permission 변경, 큰 data delete는 사용자 승인 없이 하지 않는다.

동일 PC의 다른 계정은 이 local workspace를 열어 위 문서를 읽으면 이어갈 수 있다.
다른 PC에서는 공개 원격을 clone해 코드·문서를 이어갈 수 있지만, credential과
Git-ignored provider data는 복제되지 않으므로 권리와 보안 정책을 지켜 별도로 준비해야 한다.

## 12. 관련 문서와 실행 진입점

| 문서/파일 | 역할 |
|---|---|
| [AGENTS.md](../AGENTS.md) | 모든 AI/계정의 시작·종료 규칙 |
| [PROJECT_CHARTER.md](PROJECT_CHARTER.md) | 장기 목표와 MVP 완료 정의 |
| [PROJECT_STATE.md](PROJECT_STATE.md) | 즉시 다음 작업과 blocker |
| [DECISIONS.md](DECISIONS.md) | 변경하면 안 되는 연구/설계 결정 |
| [WORKLOG.md](WORKLOG.md) | append-only 구현·수집·폴더 변경 이력 |
| [data-sources.md](data-sources.md) | OpenDART/KRX source·PiT·권리 계약 |
| [document-contract.md](document-contract.md) | ZIP/HTML/DOM/table/silver provenance 계약 |
| [architecture.md](architecture.md) | 목표 모델 경계 |
| `../repositories.json` | fork와 planned component manifest |
| `../ENVIRONMENTS.md` | main/fork dependency isolation 정책 |

이 문서의 내용을 변경할 때는 선언적 계획과 실제 코드가 어긋나지 않는지 테스트, State,
Worklog와 함께 갱신한다.
