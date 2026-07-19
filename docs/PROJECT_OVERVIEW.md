# open-source-intelligene: 프로젝트 전체 현황 및 구현 계획

> **문서 상태:** 2026-07-19 13:15 KST 기준 통합 현황
> **용도:** 새 계정, 새 AI, 또는 새 협업자가 채팅 기록 없이 목표, 구현 범위,
> 현재 상태, 다음 작업 순서를 재구성하기 위한 기준 문서
> **보안:** API 키, 토큰, 원천 응답 본문, 원시 가격 데이터는 이 문서에 기록하지 않는다.

이 문서는 [PROJECT_CHARTER.md](PROJECT_CHARTER.md),
[PROJECT_STATE.md](PROJECT_STATE.md), [DECISIONS.md](DECISIONS.md),
[WORKLOG.md](WORKLOG.md), 코드와 테스트를 대조해 작성한 현재 기준선이다.
장기 원칙은 Charter, 즉시 다음 작업은 State, 변경 이력은 append-only
Worklog가 각각 최종 권위다.

아래의 기존 Phase 0–7 완료 표시는 당시 prototype 구현 단계를 기록한다. 현재의 더
엄격한 G0–G12 완료 기준은 [IMPLEMENTATION_GOAL.md](IMPLEMENTATION_GOAL.md)가
권위이며, G0 기준선은 **pre-execution contract prototype**이다. 실제 corpus model
fit, validation selection/calibration, final refit, sealed-test open은 아직 발생하지 않았다.

## 1. 프로젝트 정체성과 연구 질문

`open-source-intelligene`는 한국 상장사의 완전한 DART 공시 원문과, 그 공시를
실행 가능한 시점 전에 이용 가능했던 일별 시장 가격 경로를 결합하는 point-in-time
(PiT) 금융공학 연구 시스템이다. 사람에게 이름 붙여진 이벤트나 감성 점수를 미리
입력하지 않고, 문서 구조와 텍스트 및 시장 경로에서 잠재표현을 학습한다. 목표는
공시가 실제로 거래 가능해진 뒤의 수익률·변동성 경로 분포에 예측 정보가 있는지를
재현 가능하게 검증하는 것이다.

핵심 연구 질문은 다음과 같다.

> 완전한 공시 문서의 구조·텍스트와, 실제 실행 전에 공개된 시장 경로가 결합될 때,
> 사람이 사전에 정의하지 않은 잠재변수를 통해 미래 거래 가능 가격 경로의 분포를
> 예측할 수 있는가?

이는 알파를 주장하거나 실거래를 권유하는 프로젝트가 아니다. 예측력이 없다는
결과도 누수 없는 검증을 통과했다면 유효한 연구 결과다.

### 1.1 PWR-Scan과의 관계

PWR-Scan은 이 저장소의 코드·데이터·평가 계약에 결합하지 않는다. 두 프로젝트는
포트폴리오에서 독립적인 연구개발 역량을 보여 줄 수 있지만,
`open-source-intelligene` MVP는 DART 문서와 금융위원회 주식시세정보 API의
일별 데이터 계약에 집중한다.

### 1.2 “사건을 구조화한다”의 의미

여기서 사건 구조화는 `M&A`, 호재, 실적 서프라이즈, 긍정 감성과 같은 사람이 만든
라벨을 부여하는 일이 아니다. 하나의 DART 접수번호를 아래와 같은 버전·시간·근거가
연결된 연구 객체로 만드는 일이다.

```text
발행사 식별자 + 접수일 + 불변 원문 ZIP
  -> ZIP 멤버 전체 inventory와 개별 hash
  -> 문단 / 제목 / 목록 / 표 셀 / DOM 위치
  -> 입력별 learned gate가 활성 subset을 정하는 문서 latent slot
  + 실행 시점 전에 공개된 일별 시장 경로
  -> 거래 이후 가격 경로의 확률적 예측
  -> 근거 block pointer + calibration + 제약 조건 replay
```

모델 내부 잠재변수는 블랙박스여도 된다. 반면 원문 근거, 식별자 연결, 데이터
이용가능 시각, 실행 시점은 반드시 명시적이고 감사 가능해야 한다.

문서마다 활성 slot 수는 달라도 된다. 텐서 형상과 계산 예산 때문에 유한한
`K_max` 후보 용량은 필요하지만, 이는 계산 상한일 뿐 사람에게 의미가 정해진
slot 수나 목표 활성 수가 아니다. `K_max`와 gate 정규화는 시간 순서의 과거
train/validation과 계산 예산으로만 선택하며, 최종 test 성과로 선택하지 않는다.

## 2. 고정된 연구 원칙과 MVP 비목표

| 주제 | 현재 결정 |
|---|---|
| 문서 입력 | 대표 페이지가 아닌 DART 원문 ZIP 전체를 구조 보존 형태로 사용 |
| 시장 입력 | 실행 시점 전에 FSC가 공개한 일별 시장 경로만 사용 |
| 잠재표현 | 사람이 해석하지 못하는 latent variable/slot 학습을 허용하며, 입력별 learned gate가 활성 subset과 가중치를 정함 |
| 금지 입력 | 수작업 공시 유형, 감성 bucket, 재무비율, LLM 생성 이벤트 라벨 |
| 시점 규칙 | 미래 거래일 또는 실행 뒤에 공개된 가격을 encoder 입력에 넣으면 실패 |
| 정정공시 | 기존 공시를 덮어쓰지 않고 별도 접수/버전 객체로 보존 |
| 검증 | expanding walk-forward, purge, calibration, 비용·제약 replay가 필요 |
| 저장 | credential, raw, bronze, silver, model artifact는 Git에 넣지 않음 |

MVP에서 하지 않는 일은 다음과 같다.

- LLM prompt, LLM이 만든 이벤트 라벨, 수작업 이벤트 taxonomy
- 일별 데이터로 추정한 intraday 공시 시각 또는 intraday 매매 주장
- 실거래 주문, 실시간 포트폴리오 운용, 수익률 마케팅
- 거래정지·상장/상장폐지·식별 불명 종목의 forward fill
- 원문·원시 가격 데이터의 무단 공개 또는 재배포

## 3. Financial Services Commission 단일 가격 소스 계약

가격 데이터의 유일한 외부 연동은 공공데이터포털의
[금융위원회 주식시세정보 Open API](https://www.data.go.kr/data/15094808/openapi.do)
`getStockPriceInfo`다. 직접 거래소 API, 비공식 스크래퍼, 편의 라이브러리는
canonical dataset의 일부가 아니다.

### 3.1 수집 단위

| 공급자 | 기능 | 정규화 결과 |
|---|---|---|
| OpenDART | `corpCode.xml` | 법인코드, 회사명, 최신 공시 stock code |
| OpenDART | `list.json` | 접수번호, 접수일, 발행사, 보고서명, 정정 marker |
| OpenDART | `document.xml` | 접수번호별 원문 ZIP 전체 |
| DART 공식 viewer | `dsaf001/main.do`의 `select#family` | exact 원공시/정정 receipt family link |
| FSC 주식시세정보 | paginated `getStockPriceInfo` | 일별 OHLCV, 거래량/대금, 시가총액, 상장주식수, ticker/ISIN/name/market identity |

FSC 가격 행의 실제 응답 schema `1.0`은 `basDt`, `srtnCd`, `isinCd`,
`itmsNm`, `mrktCtg`, `clpr`, `vs`, `fltRt`, `mkp`, `hipr`, `lopr`,
`trqu`, `trPrc`, `lstgStCnt`, `mrktTotAmt`로 검증됐다. `vs`와 `fltRt`는
raw에만 보존하고 나머지 계약 필드를 정규화한다.
별도 instrument-master API를 가정하지 않는다. 같은 일자 가격 행의
ticker/ISIN/name/market 정보를 point-in-time identity observation으로 만든다.

### 3.2 credential 및 보안

로컬 `.env`에는 다음 두 값만 둔다.

```text
DART_API_KEY=<OpenDART key>
FSC_STOCK_PRICE_SERVICE_KEY=<data.go.kr serviceKey>
```

FSC `serviceKey`는 query parameter이므로 URL을 artifact/로그/예외에 남기기 전에
반드시 redaction한다. 새 키를 포함한 `.env` 값은 읽거나 출력하거나 기록하지 않는다.
원문·원시 가격 페이지·bronze·silver는 Git-ignored 영역에만 저장한다.

### 3.3 페이지 완결성 및 provenance

FSC 요청은 `pageNo`, `numOfRows`, `totalCount` 기반 페이지네이션을 사용한다. 하나의
날짜·시장 스냅샷은 advertised page가 모두 수집·검증·중복 제거되기 전에는 완결된
관측으로 취급하지 않는다. 부분 페이지 실패, 날짜 불일치, 중복 row, 누락 OHLC,
API-level 오류는 fail-closed다.

각 raw page는 독립 SHA-256, redacted URL, 조회시각, provider-declared availability를
가진다. 정규화된 bar와 identity observation은 원본 page hash 목록으로 역추적 가능해야
한다. raw/bronze/silver 데이터는 공개 저장소에 넣지 않는다.

## 4. FSC availability-aware PiT 계약

FSC는 거래일 `T`의 가격을 다음 영업일 13:00 KST 이후 공개한다고 안내한다. 따라서
`trade_date`, `available_at`, `retrieved_at`은 서로 다른 필드이며 한 날짜로 뭉개면
안 된다.

공시 접수일을 `D`라고 하면:

| 요소 | 일별 MVP 고정 규칙 |
|---|---|
| 문서 입력 | `D`에 색인된 불변 DART 원문 ZIP의 해당 버전 |
| 첫 실행 가능 세션 `E` | `D`보다 엄격히 뒤의 첫 관측 한국 주식시장 세션, 시가 |
| 시장 context 후보 | `trade_date < D`인 완결된 FSC 가격 행 |
| context 허용 조건 | 해당 행의 provider-declared `available_at < open(E)` |
| label | `E` 시가부터 각 horizon 종료 시가 아닌 종가까지의 raw bar |
| 기본 horizon | 1, 3, 5 observed sessions |

`available_at(T)`는 “`T` 다음 영업일 13:00 KST”를 기반으로 resolver가 계산한다.
달력에 `T + 1`을 하드코딩하지 않는다. 특히 `D`가 주말/휴일 전후일 때 직전 거래일
bar가 첫 실행 시점 이후에야 공개될 수 있으므로, resolver가 판정하지 못한 bar는
제외한다.

이 계약은 기존의 단순한 `D-1` 규칙보다 강하다. 일반 영업일에는 `D-1` bar가
`D+1` 시가 이전에 공개될 수 있지만, 주말·휴장일에도 같은 결론을 가정하지 않는다.
문서 접수 시각은 일별 DART에서 알 수 없으므로 intraday claim을 하지 않으며,
모든 미래 bar는 label로만 보존한다.

`h` session target은 다음과 같다.

```text
close(h-th observed session beginning at E) / open(E) - 1
```

## 5. 의도한 아키텍처

```text
DART ZIP -> structure-preserving document encoder -> input-conditioned
           dynamically gated latent slots ------------------------------+
                                                                 +-----+-> probabilistic path decoder
FSC availability-gated daily path -> causal market encoder -----+
                                                                 +-> evidence pointers / calibration / replay
```

KoBigBird는 한국어 장문서 encoder 후보이고 PatchTST는 causal market-path encoder
후보다. 두 fork는 독립 history를 유지한다. 이 저장소는 adapter, data contract,
fusion, evaluation, provenance test를 소유한다.

문서 decoder는 문장을 생성하는 언어 decoder가 아니라 1/3/5일 가격 경로 분포를
출력하는 probabilistic path head를 뜻한다.

계획상 document encoder는 block embedding에서 `K_max`개의 후보 slot을 만들고,
각 문서마다 differentiable learned gate가 slot별 활성도와 가중치를 낸다. gate가
곱해진 slot과 causal market state를 fusion한 뒤 decoder가 horizon별 수익률·변동성
경로 분포의 parameter를 낸다. 확률적 decoder의 loss에서 나온 gradient는
decoder → fusion → gate/slot aggregation → document·market encoder까지
end-to-end로 전달된다. 이 구조의 adapter와 trainable core는 synthetic test double로
구현·검증됐지만, 실제 KoBigBird weight와 persisted corpus batch를 사용한 production
학습 runtime 및 sealed-test 실행은 아직 완료되지 않았다.

## 6. 구현 현황

### 6.1 완료 및 검증된 부분

- OpenDART 법인코드, 공시 index page, 원문 ZIP 수집과 immutable hash manifest
- ZIP 안전성 검사, strict decoding, HTML/DOM/table 보존, XBRL inventory
- parser-versioned silver persistence와 raw archive hash 연결
- evidence-backed complete-session calendar, availability-gated PiT observation,
  1/3/5-session label builder
- receipt mismatch, future/missing bar, missing entry open, duplicate identity를 거절하는 test
- OpenDART 작은 실응답 smoke: 2024-01-02 index 132개 row/2 page 및 한 문서
  normalisation 검증
- `FscStockPriceClient`: query-key 인증, JSON envelope, 전체 pagination,
  API-level error, 날짜·시장·OHLC·중복 검증
- 페이지별 immutable raw 저장과 complete snapshot의 market bar / same-row
  ticker·ISIN identity bronze 저장, raw-page hash provenance
- 단일 `fsc-stock-prices` CLI; 기존 직접 거래소 CLI와 별도 instrument-master
  수집 경로 제거
- 2024-01-02 credentialed FSC smoke: KOSPI 953행/1 page, KOSDAQ
  1,704행/2 page의 완결 수집, redacted manifest 검증
- 실제 envelope를 값 없이 재현한 익명 fixture, source schema `1.0`, 양시장
  완결성 규칙, `provider_reported_unadjusted_nominal_ohlc` 가격 기준
- `OPEN_COMPLETE`/`CLOSED_VERIFIED` 연속 coverage, stable calendar fingerprint,
  다음 complete session 13:00 KST availability stamp
- 모든 context bar와 exact-cutoff identity에 strict `available_at < entry_at`,
  주말·연속 휴장·동일시각·stale identity fail-closed 회귀
- FSC 양시장 persisted snapshot을 source-neutral day evidence로 변환하는 adapter
- exact manifest/content hash를 고정하는 `SourceLockV1`/`CorpusSourceLockV1`, strict manifest/JSONL
  reader, DART/FSC companion linkage를 검증하는 locked loader
- credential과 ingestion client 없이 동작하는 `osi-dataset build`; canonical
  source lock, spec, examples, exclusions, quality summary, final manifest 출력
- 같은 lock/spec의 byte-identical output과 안정적인 `build_id`, 기존 output
  drift를 fail-closed로 검출하는 회귀 test
- 2024-01-02 단일 issuer/date pilot: 정정표식 공시 1건, 문서 1건,
  78 classified weekdays/156 FSC snapshots, 60-session context와 5-session
  label을 가진 retained example 1건, exclusion 0건
- `PILOT_DATA_CARD.md`의 availability, input/label disjointness, execution,
  ISIN continuity, document-hash trace gate 통과
- 결과 독립적인 날짜·universe·최소 support·API/raw-byte budget을 고정하는
  `CorpusPlanV1`, immutable query/date plan bundle, request-before-dispatch ledger,
  resumed artifact 재검증, multi-query exact corpus lock
- OpenDART `013` 빈 조회 응답 보존, page별 query provenance와 batch plan ID 분리,
  모든 disclosure의 문서 success/failure exact accounting

마지막 전체 검증은 exact CPython 3.12.13 hash-locked clean environment에서
adjacent-fork 검증과 Ruff를 통과했고, 짧은 workspace-local `basetemp`에서
`pytest` **162 tests passed**다. 기준 executable lock은 78개 package/config 입력의
`48ddf287dfaadb8c008f612d6a81c44abb6caf216e671a7fe387c6a6b092f97c`이다.

### 6.2 이번 단계에서 제거 완료

기존 직접 거래소 client, header 인증 설정, 분리된 instrument-master 호출, 관련 CLI와
test는 활성 코드 트리에서 제거했다. 기존 로컬 ignored artifact가 남아 있더라도 FSC
reader가 읽게 만들지 않으며, 새 artifact는 `provider=fsc` 경로로 분리한다.

### 6.3 아직 구현·실행되지 않은 부분

- 모든 하위 정책을 묶는 immutable `ExecutionPlanV1`과 전 command plan-ID 강제
- strict persisted-dataset reader, split/support/leakage gate, sealed-label capability/open ledger
- 한 개의 구체적인 result-blind chronological corpus plan 고정·수집·data card 및
  concrete corpus 전체 official-viewer correction-family registry
- file-hashed real KoBigBird/PatchTST runtime, resumable inner-validation runner,
  final pre-test refit, sealed-test 1회 평가
- complete cash/holding replay, joint/stability/ablation/stress/trace 결과와 안전한 portfolio 전달물

## 7. 저장소와 작업공간 구성

```text
open-source-intelligene-workspace/
├─ open-source-intelligene/      # 메인 연구 시스템
├─ forks/
│  ├─ KoBigBird/                 # 한국어 장문서 encoder 후보
│  └─ PatchTST/                  # causal market encoder 후보
├─ repositories.json             # remote/fork 역할 기록
├─ scripts/                      # 환경·상태·fork 관리
├─ ENVIRONMENTS.md               # main/fork dependency isolation
└─ open-source-intelligene.code-workspace
```

공개 원격은
[`Moon-Young-Choi/open-source-intelligene`](https://github.com/Moon-Young-Choi/open-source-intelligene)다.
다른 계정이나 기기에서 코드와 문서는 clone할 수 있지만 `.env`와 Git-ignored provider
data는 이동하지 않는다. 다른 AI는 먼저 `AGENTS.md`, 이 문서, Charter, State,
Decisions, Worklog를 읽고 작업을 이어야 한다.

상위 `Portfolio Clearification 2` 폴더의 이름 변경은 아직 완료되지 않았다. 대상 폴더가
비어 있어도 Windows가 source/target을 사용 중으로 보고하므로, 명시적 copy-and-switch
승인 없이는 삭제·복사·강제 이동을 하지 않는다.

## 8. 단계별 구현 계획

### Phase 0 - 작업공간 안정화와 재현성 기반

1. parent-folder lock이 해제되면 숫자 `2`를 제거하는 rename을 안전하게 완료한다.
2. 이동 후 main/fork virtual environment를 새 경로에서 재생성하고 editable package를 재설치한다.
3. Git safe-directory와 workspace file을 새 경로에서 확인한다.

완료 조건: 새 경로에서 lint/test와 workspace/fork 상태 확인이 정상 동작한다.

### Phase 1 - FSC 소스 계약 검증과 PiT migration

1. **완료:** 로컬 ignored `.env`의 `FSC_STOCK_PRICE_SERVICE_KEY`로 smoke를
   실행했다. 값은 읽거나 출력하거나 기록하지 않았다.
2. **완료:** 기존 source client를 `FscStockPriceClient`로 교체했다. 인증은 query
   `serviceKey`, 응답은 JSON, 수집은 전체 page 완료가 기본이다.
3. **완료:** 2024-01-02 KOSPI/KOSDAQ smoke에서 page count, field name,
   market/date 일치, result code, hash만 검증했다.
4. **완료:** 실제 schema `1.0`과
   `provider_reported_unadjusted_nominal_ohlc` price basis를 확정했다.
5. **완료:** raw 값을 제거한 minimal anonymised real-schema fixture와
   empty/single/multiple/pagination/two-market completeness test를 추가했다.
6. **완료:** complete session calendar와 availability resolver를 구현하고
   평일/주말/연속 휴장/동일시각 누수 regression test를 통과시켰다.

완료 조건: 한 날짜·시장 스냅샷을 raw page hash부터 complete normalised observation까지
재현할 수 있고, source availability가 실행 시점 뒤인 bar를 엄격히 거절한다.

### Phase 2 - artifact reader와 PiT dataset build

1. **완료:** 정확한 manifest/content hash를 지정하는 `SourceLockV1`을 만들고 같은 날짜의
   unversioned/schema `1.0` artifact를 자동 최신 선택하지 않는다.
2. **완료:** strict manifest + JSONL reader로 ISO date, Decimal, source hash,
   schema/price basis를 복원한다.
3. **완료:** 완결된 FSC snapshot으로 observed session calendar와 same-date identity observation을 만든다.
4. **완료:** DART index/document/silver와 결합해 60-session context 및 1/3/5 label을 생성한다.
5. **완료:** incomplete/corrupt source set은 build-fatal로 거절하고, unresolved
   identity, duplicate conflict, unavailable context, halt/missing bar는 안정된
   reason code로 제외한다. 정정공시는 별도 receipt/version 객체로 보존한다.
6. **완료:** processed dataset에는 observation ID, source hash, normalizer version,
   cutoff, entry/exit session, exclusion statistics를 저장한다.
7. **완료:** credential과 ingestion client 없이 같은 lock/spec에서 byte-identical output과
   `build_id`를 재생성한다.

구현 계약은 완료했다. 고정된 실제 pilot window에서 example 수, exclusion reason,
artifact hash, label이 반복 build마다 일치하는지는 Phase 3 gate에서 검증한다.

### Phase 3 - 작은 완결 pilot과 data-quality gate

1. **완료:** 큰 historical backfill 전에 고정한 한 issuer/date의 DART index,
   문서 ZIP과 60+5 session을 포함하는 FSC 양시장 범위를 완결 수집했다.
2. **완료:** 문서 unavailable, malformed/recovered HTML, XBRL-only archive, correction, missing price,
   identity change의 실제 빈도를 보고한다.
3. **완료:** source availability 또는 execution cutoff 뒤의 bar가 input에
   들어가지 않는 aggregate pilot gate와 synthetic regression을 통과시켰다.
4. **완료:** coverage, survivorship/selection bias, source revision 한계를
   `PILOT_DATA_CARD.md`에 기록했다.

이 pilot은 source/PiT pipeline의 기계적 gate다. 단일 사전선정 issuer이므로 모델 성능,
모집단 coverage, correction-family split 정책을 검증했다는 뜻은 아니다.

### Phase 4 - encoder adapter 계약

**구현 상태: 완료.** 정확한 revision/license/dependency와 I/O 경계는
`ADAPTER_AUDIT.md` 및 DEC-014에 고정했다. `K_max`의 실제 값은 이 단계에서
선택하지 않았으며 chronological validation selector의 입력으로 남겨 두었다.

1. 메인 저장소에 작은 `DocumentEncoder`, `MarketEncoder`, `DynamicSlotAllocator`
   interface를 정의한다. 이 단계는 source/PiT pilot이 통과한 뒤 시작한다.
2. KoBigBird fork의 modern adapter 가능성을 audit하고 tokenizer/chunking/mask/output을 맞춘다.
3. document block text, block kind, DOM/table metadata를 입력하는 embedding 설계를 확정한다.
4. PatchTST 또는 동등 causal adapter에서 availability-gated 60-session raw path만 처리한다.
5. 과거 train/validation과 계산 예산만 사용해 `K_max` 후보와 gate parameterisation을
   고르고, 최종 test는 그 선택에 사용하지 않는다.
6. 각 adapter revision, license, dependency lock, I/O contract test를 기록한다.

### Phase 5 - 입력 조건부 동적 slot, fusion, 확률적 decoder

**구현 상태: 완료.** 동적
sigmoid gate, sparsity/diversity 항, cross-modal attention, correlated Gaussian
1/3/5-session NLL 및 양쪽 encoder까지의 역전파를 검증했다. Observation별 gate
profile, immutable checkpoint, forecast evidence provenance도 구현됐다.

1. document block embedding에서 유한 `K_max`개의 후보 latent slot을 만든다. `K_max`는
   tensor/메모리 계산 상한일 뿐, 모든 문서의 활성 slot 수가 아니다.
2. 문서별 differentiable learned gate가 후보 slot의 활성도와 가중치를 결정한다. 사람이
   slot 의미, 이벤트 유형, 목표 활성 slot 수를 지정하지 않는다.
3. multi-horizon probabilistic NLL에 sparse activation과 slot diversity 압력을 더해
   모든 slot이 항상 켜지거나 같은 표현으로 붕괴하는 것을 막는다.
4. gate가 적용된 document slot과 causal market encoder output을 fusion/cross-attention으로
   결합하고, decoder가 1/3/5 horizon 수익률·변동성 경로 분포 parameter를 출력한다.
5. decoder loss의 gradient가 fusion, gate/slot aggregation, 양쪽 encoder까지 end-to-end로
   전달되는지 확인한다.
6. 각 observation의 gate profile, active-slot summary, `K_max`, 정규화 계수를
   checkpoint와 forecast provenance에 남긴다.
7. 문서별 활성 수 변화, all-zero/collapse 방지, inactive slot 영향 차단, gate-profile
   재현성을 테스트한다. residual VQ/flow는 baseline 경계가 안정된 뒤 optional ablation으로만 추가한다.

### Phase 6 - walk-forward 연구 검증과 거래 가능성 평가

**구현 상태: 평가·artifact 계약과 synthetic regression 완료, 실제 corpus 실행
대기.** purge/embargo/family isolation, validation-only selection/calibration,
probabilistic metrics, long-only constrained replay, 필수 ablation matrix와
claim-scoped report writer가 구현됐다. 현재 실제 pilot 1건으로는 fold 또는 성능
평가를 만들 수 없다. official-viewer lineage adapter/lock은 실제 pilot까지 검증됐고,
범용 corpus plan/collector도 구현됐지만 실제 연구 corpus와 그 전체 registry는 아직
고정·실행하지 않았다.

1. expanding walk-forward split과 horizon에 맞는 purge/embargo를 구현한다.
2. normalisation, threshold, hyperparameter는 과거 train/validation 데이터만으로 정한다.
3. calibration, ranking, directional result, horizon별 stability를 평가한다.
4. replay에서 next-session entry, fees, slippage, turnover, capacity, halt/untradable exclusion을 적용한다.
5. document-only, market-only, structure 제거, timing shuffle 등 ablation을 실행한다.

### Phase 7 - 연구 산출물과 포트폴리오 전달

**구현 상태: data/model/evaluation 문서와 deterministic report artifact 완료,
portfolio 결과물 대기.** 실제 sealed-test 결과가 없으므로 현재 문서는 성능 주장을
하지 않는다.

1. data contract, model card, data card, dependency/license notice, experiment index를 정리한다.
2. evidence pointer를 포함하는 정적 report 또는 안전한 local demo를 만든다.
3. 방법론, PiT 방어, 한계, 결과, 재현 명령을 담은 연구 문서를 작성한다.
4. public release 전에는 source rights, raw data, credential, PII를 다시 점검한다.

## 9. ExecutionPlanV1에서 결과를 보기 전에 고정할 설계 질문

| 질문 | 왜 결과를 보기 전에 명시적으로 고정해야 하는가 |
|---|---|
| 공식 provider-business calendar 확장 | MVP는 다음 complete market session을 보수적 proxy로 고정했으며, 더 이른 공개를 주장하려면 별도 공식 calendar와 새 policy version이 필요 |
| partial document eligibility | 일부 ZIP member parse 실패를 mask로 쓸지 전체 제외할지 bias가 다름 |
| long-document chunking/ordering | full ZIP 원칙과 GPU token budget 사이의 명시적 trade-off가 필요 |
| 동적 slot/gate와 fusion | `K_max`, differentiable gate 방식, sparse/diversity 강도, 보고용 active 기준을 과거 train/validation·계산 예산으로만 정해야 함 |
| decoder distribution | quantile, mixture, flow에 따라 loss와 calibration metric이 바뀜 |
| comparator 정의 | unconditional, market-only, document-only, fusion을 같은 fold/universe에서 비교해야 함 |
| correction fold grouping | 원문/정정본이 train/test에 섞여 정보를 공유하지 않게 해야 함 |
| replay decision rule | long-only, score-to-position, cost/slippage/capacity/limit rule을 label과 분리해야 함 |

## 10. 주요 위험과 방어

| 위험 | 현재/향후 방어 |
|---|---|
| time leakage | `trade_date`, `available_at`, `entry` 분리; strict resolver; future label/input 분리 |
| 페이지 일부 누락 | `totalCount` 기반 완결성 검사; partial snapshot fail-closed |
| ticker 재사용·market 이동 | same-source same-date ticker/ISIN identity; ambiguity fail-closed |
| corporate action/adjustment 확장 | schema `1.0`은 unadjusted nominal OHLC로 고정; 조정 계층은 별도 version으로만 허용 |
| intraday 시간 추정 | DART 일별 MVP에서는 하지 않음; intraday 확장은 별도 source/version 필요 |
| document parser 손실 | archive/member hash, strict decode, fallback parser, table/DOM provenance |
| data overwrite | content-addressed immutable artifact, first-write manifest policy |
| legacy dependency 충돌 | fork isolation, modern adapter, main environment 미오염 |
| 결과 과장 | calibration/ablation/cost replay, negative result 허용, live trading 제외 |
| 계정/대화 손실 | AGENTS, Charter, State, Decisions, append-only Worklog |

## 11. 계정·AI 간 연속 작업 규칙

1. repository root의 [AGENTS.md](../AGENTS.md)를 읽는다.
2. 이 Overview, Charter, Current State, Decisions, Worklog를 읽는다.
3. Git 상태를 확인하고 기존 uncommitted 변경은 사용자 소유로 취급한다.
4. secret/raw data를 출력하거나 문서에 넣지 않는다.
5. material change 뒤 State를 갱신하고 Worklog 끝에 KST 항목을 append한다.
6. durable trade-off는 Decisions에 새 번호로 기록한다.
7. 사용자 승인 없이 commit, push, fork, publish, credential/permission 변경, material data deletion을 하지 않는다.

## 12. 관련 문서와 진입점

| 문서/파일 | 역할 |
|---|---|
| [AGENTS.md](../AGENTS.md) | 모든 AI/계정의 시작·종료 규칙 |
| [PROJECT_CHARTER.md](PROJECT_CHARTER.md) | 장기 목표와 MVP 완료 정의 |
| [PROJECT_STATE.md](PROJECT_STATE.md) | 즉시 다음 작업과 blocker |
| [DECISIONS.md](DECISIONS.md) | 변경하면 안 되는 연구/설계 결정 |
| [WORKLOG.md](WORKLOG.md) | append-only 구현·수집·폴더 변경 이력 |
| [data-sources.md](data-sources.md) | OpenDART/FSC source·PiT·권리 계약 |
| [document-contract.md](document-contract.md) | ZIP/HTML/DOM/table/silver provenance 계약 |
| [architecture.md](architecture.md) | 목표 모델 경계 |
| `../repositories.json` | fork와 planned component manifest |
| `../ENVIRONMENTS.md` | main/fork dependency isolation 정책 |

이 문서나 source contract를 바꿀 때는 구현과 선언이 어긋나지 않는지 테스트, State,
Worklog, Decisions와 함께 갱신한다.
