# DART × FSC Daily Research MVP implementation goal

**상태:** Active — G1 master preregistration; G0 baseline frozen locally
**기준일:** 2026-07-19 KST

## Goal

현재까지의 source/PiT/model/evaluation prototype을 보존한 뒤, 정확히 잠근 DART
원문 ZIP과 FSC 일별 시세만 사용해 clean local environment에서 처음부터 끝까지
재현되는 Daily Research MVP를 완성한다. 결과가 부정적이어도 사전등록 절차를
바꾸지 않으며, 모든 예측은 raw source artifact까지 hash/evidence pointer로
역추적돼야 한다.

완료 시스템의 고정 순서는 다음과 같다.

```text
immutable execution plan
  -> bounded/resumable DART·FSC collection
  -> immutable corpus source lock
  -> credential-free point-in-time dataset + full correction registry
  -> real KoBigBird/PatchTST runtime
  -> expanding inner validation and validation-only selection/calibration
  -> final pre-test refit
  -> one auditable sealed-test opening
  -> probabilistic evaluation, ablations, constrained replay
  -> raw-source evidence trace
  -> public-safe report/local demo
  -> clean reproducibility/security/license audit
```

성능이나 양의 투자성과는 완료 조건이 아니다. Test/corpus 결과를 본 뒤 corpus,
`K_max`, gate, candidate grid, calibration, replay policy 또는 test 범위를 바꾸는
것은 금지된다.

## Goal 이름 정합성

2026-07-19 10:51 KST 이전 문서와 append-only Worklog의 `G1`–`G8`은 당시의
작은 구현 phase 이름이었다. 현재 Goal의 `G0`–`G12`와 완료 기준이 다르다.
기존 phase 구현과 기록은 보존하지만, 아래 stricter Goal을 완료했다는 뜻으로
해석하지 않는다. 특히 현재 기준선은 **pre-execution contract prototype**이며
실제 model fit이나 sealed-test open은 한 번도 발생하지 않았다.

## 현재 감사 상태

| Goal | 상태 | 보존된 구현 | 완료 전 핵심 gap |
|---|---|---|---|
| G0 baseline | 완료 | 162 synthetic tests, clean hash-locked install, 78-input executable lock, clean pinned forks | 없음; local prototype-baseline commit을 변경하지 말고 후속 변경은 새 commit으로 추적 |
| G1 master preregistration | 부분 | canonical `CorpusPlanV1`과 plan ID | model/selection/calibration/replay/sealed/terminal policy를 포함하는 `ExecutionPlanV1` 및 전 command plan-ID enforcement |
| G2 real corpus | 부분 | budget ledger, resumable collector, `CorpusSourceLockV1` | concrete result-blind plan 실행, corp-code snapshot, failure accounting, zero-request real resume |
| G3 persisted dataset/gate | 부분 | deterministic writer와 byte-drift guard | strict reader, split/support/leakage gate, full data card, failed-gate training refusal |
| G4 correction lineage | 부분 | official viewer adapter/lock, one-receipt pilot | full-corpus registry artifact와 registry ID 전파/cross-partition rejection |
| G5 production model runtime | 부분 | lossless chunks, adapters, gated fusion, Gaussian decoder | file-hashed real weights/tokenizer, persisted batch loader, real-document forward/backward, resume/checkpoint round-trip |
| G6 orchestration | 미완료 | fold trainer/selector/calibrator primitives | one resumable runner, inner-fold topology, candidate×fold runs, final refit, immutable run artifacts |
| G7 sealed test | 미완료 | test-tag rejection primitive only | separately sealed labels/capability, prerequisite gate, one-time open ledger and invalidation |
| G8 forecast/evaluation | 미완료 | marginal metric functions and report schema | real forecasts, joint/path score, covariance/stability/comparator, immutable validation/test separation |
| G9 constrained replay | 부분 | simple long-only replay primitive | cash/holding lifecycle, overlap/duplicate/capital reuse, corporate actions and stress grid |
| G10 evidence trace | 부분 | hash-only evidence-card primitives | complete artifact chain and local `osi-trace` to exact DART ZIP/FSC page |
| G11 portfolio delivery | 미완료 | prototype model/evaluation Markdown | real-result public-safe static report/local demo, experiment index and limitations |
| G12 final audit | 미완료 | local lint/test/security conventions | clean rebuild, offline restore, zero-request resume, trace, leakage/rights/large-file audit |

## G0 completion gate

G0 closes only when all pre-existing implementation is preserved in a local Git
commit, tracked documentation matches code, exact Python/dependency/OS/fork/model
provenance is recorded, the project-local hash-locked bootstrap works from a clean
environment, Windows long-path behavior has a verified runbook, forks are clean at
their locked revisions, and tests/Ruff/diff/security scans pass. This commit must
be described as a prototype baseline, not as completed G1–G8 empirical research.

## Immediate execution order

1. Add one canonical `ExecutionPlanV1` that hashes every subordinate plan and
   require its ID in collection, dataset, lineage, training, evaluation, replay,
   trace, and report commands.
2. Implement strict persisted dataset restore/gates and sealed-label isolation
   before selecting a real corpus scope.
3. Freeze one concrete corpus/candidate/compute/replay/sealed policy before any
   new provider response or empirical result is inspected.
4. Collect/build/lineage the real corpus, train only on pre-test data, select and
   calibrate on validation, final-refit, then open the sealed test once.
5. Run all preregistered full/comparator/ablation/replay/stress/trace/report work
   and complete the G12 clean/security/license audit.

The Goal is not complete until every G0–G12 gate above and the project charter's
MVP definition are satisfied.
