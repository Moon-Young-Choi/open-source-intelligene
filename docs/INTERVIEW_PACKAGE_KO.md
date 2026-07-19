# DART × FSC IRVS 면접 패키지

## 1. 프로젝트를 한 문장으로 설명하면

DART 공시 원문과 공시 이전 60거래일의 FSC 시장 데이터를 시점 안전하게
결합하고, 동결된 KoBigBird·IBM PatchTST 인코더와 직접 구현한 확률적
디코더를 이용해 공시 이후 1·3·5거래일 수익률의 결합분포를 예측한 작은
end-to-end 연구 수직 슬라이스다.

이 프로젝트의 가장 강한 주장은 높은 예측 성능이 아니다. 데이터 수집부터
시점 통제, 불변 임베딩 캐시, CPU 학습, 단 한 번의 TEST 평가, 단순 기준선과
정직한 음성 결과 기록까지 전체 연구 사이클을 실제로 작동시켰다는 것이다.

## 2. 30초 답변

> DART 공시와 공시 이전 60거래일의 FSC 가격·거래 데이터를 결합했습니다.
> 긴 공시는 동결 KoBigBird로 구조 블록별 768차원 상태로 만들고, 시장
> 시계열은 IBM의 동결 PatchTST pre-head를 이용해 48개의 128차원 토큰으로
> 만들었습니다. 비싼 인코더 결과는 불변 캐시에 저장한 뒤, 네 개의 동적
> 문서 슬롯과 cross-attention으로 두 모달리티를 결합하고 1·3·5일 수익률의
> 상관 가우시안 분포를 출력하는 디코더만 CPU로 학습했습니다. 마지막 TEST는
> 한 번만 열었고, 모델은 단순 기준선을 이기지 못했습니다. 그래서 성능을
> 과장하지 않고 작은 표본과 과대 파라미터화를 원인 후보로 기록했습니다.

## 3. 2분 설명 순서

1. **문제:** 공시 텍스트와 시장의 사전 상태를 함께 사용해 공시 이후 경로를
   점예측이 아니라 불확실성이 포함된 결합분포로 예측한다.
2. **데이터:** 공시 접수 시점 이전에 이용 가능했던 60거래일 시장 행만 입력에
   넣고, 이후 1·3·5거래일 open-to-close 수익률은 라벨로 분리했다.
3. **인코더:** 긴 문서는 KoBigBird, 시장 시계열은 IBM PatchTST를 사용했다.
   두 인코더는 정확한 weight revision으로 고정하고 학습하지 않았다.
4. **캐시:** 36개 관측치의 임베딩을 safetensors에 저장해 디코더를 바꿔도
   인코더를 다시 돌리지 않도록 했다. 인코더 관련 코드가 바뀌면 캐시를
   거부하지만 디코더 코드 변경은 허용하는 별도 호환성 영수증도 만들었다.
5. **학습 헤드:** 문서를 네 개 슬롯으로 압축하고 슬롯이 48개 시장 토큰을
   보도록 cross-attention한 뒤, 3차원 평균과 3×3 Cholesky 행렬을 출력했다.
6. **평가:** TRAIN 22, VALIDATION 6, TEST 8이다. TEST는 write-once lock을 먼저
   쓴 뒤 한 번만 평가했다. 모델은 기준선보다 낮았고, 그 결과를 그대로
   고정했다.

## 4. 전체 데이터 흐름

```mermaid
flowchart LR
    A["DART 공시 원문"] --> B["구조 블록 및 4096-token chunk"]
    B --> C["Frozen KoBigBird"]
    C --> D["문서 상태: B_i × 768"]
    E["FSC 사전 60거래일 × 8채널"] --> F["Frozen IBM PatchTST"]
    F --> G["시장 상태: 48 × 128"]
    D --> H["불변 임베딩 캐시"]
    G --> H
    H --> I["4개 입력조건부 슬롯"]
    I --> J["문서-시장 cross-attention"]
    J --> K["64차원 융합 벡터"]
    K --> L["3개 평균 + 6개 Cholesky 파라미터"]
    L --> M["1·3·5일 결합 Gaussian"]
    M --> N["VALIDATION 선택 후 단일 TEST"]
```

## 5. 기호와 고정된 수

| 기호 | 의미 | 실제 값 또는 범위 |
|---|---|---|
| `N` | 전체 인코더 캐시 관측치 수 | 36 |
| `N_tr, N_va, N_te` | TRAIN, VALIDATION, TEST | 22, 6, 8 |
| `n` | 한 미니배치의 관측치 수 | 최대 4 |
| `T` | 사전 시장 세션 수 | 60 |
| `F` | 시장 원시 채널 수 | 8 |
| `C_i` | 관측치 `i`의 KoBigBird chunk 수 | 최대 26, 전체 217 |
| `L` | 한 문서 chunk의 최대 토큰 수 | 4,096 |
| `B_i` | 관측치 `i`의 DART 구조 블록 수 | 16~785, 중앙값 96 |
| `D_d` | 문서 hidden width | 768 |
| `P` | 채널당 PatchTST 출력 위치 수 | 6 |
| `D_m` | 시장 hidden width | 128 |
| `K` | 문서 슬롯 상한 | 4 |
| `D_f` | 융합 hidden width | 64 |
| `H` | 예측 horizon 수 | 3, 즉 `(1,3,5)` |

시장 채널의 고정 순서는 다음과 같다.

```text
[open, high, low, close, volume, turnover_krw, market_cap_krw, listed_shares]
```

한 관측치의 라벨은 다음 3차원 벡터다.

```math
\mathbf y_i =
\begin{bmatrix}
r_i^{(1)} & r_i^{(3)} & r_i^{(5)}
\end{bmatrix}^{\top}
\in \mathbb R^3
```

## 6. 단계별 행렬과 수학적 아키텍처

### 6.1 시점 안전 입력

관측치 `i`의 원시 시장 입력은 다음 행렬이다.

```math
\mathbf X_i^{m} \in \mathbb R^{60 \times 8}
```

60개 행은 공시 진입 시점 전에 이용 가능했던 거래일이고, 8개 열은 위의
시장 채널이다. 미래 1·3·5일 라벨은 이 행렬에 포함되지 않는다.

문서 입력은 `B_i`개의 순서가 보존된 구조 블록이다. 각 블록은 텍스트뿐
아니라 source entry, DOM 경로, 표·행·열 위치를 가진다. 다만 현재 신경망
인코더가 직접 사용하는 값은 토큰화된 텍스트이며 구조 정보는 블록 경계와
감사 provenance를 유지하는 데 사용된다.

### 6.2 KoBigBird 문서 인코더

문서는 손실 없이 최대 4,096토큰 chunk `C_i`개로 나뉜다. chunk `c`의
KoBigBird 출력은 다음과 같다.

```math
\mathbf H_{i,c}^{tok} \in \mathbb R^{L_c \times 768},
\qquad L_c \le 4096
```

원본 블록 `b`에 속하는 모든 토큰 위치의 집합을 `T_{i,b}`라 하면 블록
상태는 토큰 상태의 평균이다.

```math
\mathbf d_{i,b}
= \frac{1}{|T_{i,b}|}
  \sum_{(c,p)\in T_{i,b}} \mathbf H_{i,c,p}^{tok}
\in \mathbb R^{768}
```

따라서 한 문서의 최종 캐시 행렬은 다음과 같다.

```math
\mathbf D_i =
\begin{bmatrix}
\mathbf d_{i,1}^{\top} \\
\cdots \\
\mathbf d_{i,B_i}^{\top}
\end{bmatrix}
\in \mathbb R^{B_i \times 768}
```

실제 `B_i`는 16~785다. 배치에서는 `B_* = max_i B_i`까지 zero padding하여
다음 tensor와 mask를 만든다.

```math
\mathbf D \in \mathbb R^{n \times B_* \times 768},
\qquad
\mathbf M_D \in \{0,1\}^{n \times B_*}
```

### 6.3 IBM PatchTST 시장 인코더

PatchTST 입력은 `X_i^m ∈ R^(60×8)`이다. patch length와 stride는 모두
12이므로 채널별로 다섯 개 patch와 한 개 CLS 위치를 사용한다. 동결된
pre-head 출력은 다음과 같다.

```math
\mathbf H_i^m \in \mathbb R^{8 \times 6 \times 128}
```

채널과 위치 축을 펼치면 48개 시장 토큰이 된다.

```math
\mathbf P_i
= reshape(\mathbf H_i^m)
\in \mathbb R^{48 \times 128}
```

배치에서는 다음과 같다.

```math
\mathbf P \in \mathbb R^{n \times 48 \times 128},
\qquad
\mathbf M_P = \mathbf 1_{n\times48}
```

IBM 체크포인트의 70개 encoder tensor만 사용하고 2개 forecast-head tensor는
버린다. 512-session 원모델의 위치 테이블 중 CLS와 마지막 다섯 patch 위치
행만 선택해 60-session 입력에 맞췄다. 이 모델은 ETTh1에 학습됐으며 금융
도메인에 학습된 모델이라고 주장하지 않는다.

### 6.4 불변 임베딩 캐시

각 관측치는 다음 두 행렬과 mask를 safetensors로 저장한다.

```math
Cache_i =
\{\mathbf D_i,\ \mathbf M_{D_i},\ \mathbf P_i,\ \mathbf M_{P_i}\}
```

상태 dtype은 float32, mask dtype은 bool이다. 텍스트·원시 시장값·라벨은
캐시에 넣지 않는다. 캐시 ID, 각 tensor 파일 SHA-256, 입력 digest, encoder
revision을 함께 검증한다.

### 6.5 입력조건부 문서 슬롯

학습 가능한 전역 query는 다음 행렬이다.

```math
\mathbf Q_0 \in \mathbb R^{4 \times 768}
```

배치마다 이를 `n`번 확장하고, 문서 상태를 key/value로 하는 4-head
attention을 수행한다. 한 attention head의 width는 `768/4 = 192`다.

```math
\widetilde{\mathbf S}
= MHA(\mathbf Q_0,\mathbf D,\mathbf D)
\in \mathbb R^{n \times 4 \times 768}
```

잔차와 LayerNorm을 거친 슬롯은 다음과 같다.

```math
\mathbf S = LN(\mathbf Q_0 + \widetilde{\mathbf S})
\in \mathbb R^{n \times 4 \times 768}
```

문서의 masked mean `d_bar_i ∈ R^768`과 각 슬롯을 이어 붙여 gate를 만든다.

```math
\bar{\mathbf d}_i
= \frac{\sum_b M_{D,i,b}\mathbf D_{i,b}}
        {\max(1,\sum_b M_{D,i,b})}
\in \mathbb R^{768}
```

```math
g_{i,k}
= \sigma\left(
  \mathbf W_2\,GELU(
  \mathbf W_1[\mathbf S_{i,k};\bar{\mathbf d}_i]+\mathbf b_1)
  + b_2\right)
```

행렬 크기는 다음과 같다.

```text
W1: [768, 1536]
b1: [768]
W2: [1, 768]
b2: [1]
g : [n, 4]
```

### 6.6 문서-시장 cross-modal fusion

문서 슬롯과 시장 토큰을 공통 64차원 공간으로 투영한다.

```math
\mathbf S_f = \mathbf S\mathbf W_d^{\top}+\mathbf b_d
\in \mathbb R^{n\times4\times64},
\qquad \mathbf W_d\in\mathbb R^{64\times768}
```

```math
\mathbf P_f = \mathbf P\mathbf W_m^{\top}+\mathbf b_m
\in \mathbb R^{n\times48\times64},
\qquad \mathbf W_m\in\mathbb R^{64\times128}
```

네 개 문서 슬롯이 48개 시장 토큰을 보는 4-head attention을 수행한다.
한 head의 width는 `64/4 = 16`이다.

```math
\widetilde{\mathbf F}
= MHA(\mathbf S_f,\mathbf P_f,\mathbf P_f)
\in \mathbb R^{n\times4\times64}
```

attention weight는 다음 shape으로 감사할 수 있다.

```math
\mathbf A^{slot\to market} \in \mathbb R^{n\times4\times48}
```

정규화된 gate로 슬롯을 합치고 시장 토큰은 masked mean한다.

```math
\alpha_{i,k}=\frac{g_{i,k}}{\sum_j g_{i,j}},
\qquad
\mathbf z_i^d=\sum_{k=1}^{4}\alpha_{i,k}\mathbf F_{i,k}
\in\mathbb R^{64}
```

```math
\mathbf z_i^m=\frac{1}{48}\sum_{p=1}^{48}\mathbf P_{f,i,p}
\in\mathbb R^{64}
```

두 벡터를 연결하고 `128 -> 64`, GELU, LayerNorm을 적용한다.

```math
\mathbf z_i
= LN\left(GELU\left(
\mathbf W_o[\mathbf z_i^d;\mathbf z_i^m]+\mathbf b_o
\right)\right)
\in\mathbb R^{64}
```

### 6.7 상관 Gaussian 디코더

마지막 선형층은 64차원 융합 벡터를 9개 값으로 바꾼다.

```math
\boldsymbol\theta_i
= \mathbf W_{dec}\mathbf z_i+\mathbf b_{dec}
\in\mathbb R^9
```

앞의 3개는 평균이고 뒤의 6개는 3×3 lower-triangular 행렬의 원소다.

```math
\boldsymbol\mu_i\in\mathbb R^3,
\qquad
\mathbf L_i=
\begin{bmatrix}
l_{11} & 0 & 0\\
l_{21} & l_{22} & 0\\
l_{31} & l_{32} & l_{33}
\end{bmatrix}
\in\mathbb R^{3\times3}
```

대각 원소는 양수가 되도록 다음 변환을 한다.

```math
l_{jj}=softplus(a_{jj})+10^{-4}
```

최종 공분산과 예측분포는 다음과 같다.

```math
\boldsymbol\Sigma_i=\mathbf L_i\mathbf L_i^{\top},
\qquad
\mathbf y_i\mid\mathbf z_i
\sim\mathcal N(\boldsymbol\mu_i,\boldsymbol\Sigma_i)
```

즉 1·3·5일 예측을 독립된 세 점으로 다루지 않고 horizon 간 공분산까지
학습한다.

### 6.8 학습 목적함수

배치의 joint Gaussian NLL은 다음과 같다.

```math
\mathcal L_{NLL}
= \frac{1}{n}\sum_{i=1}^{n}
\frac{1}{2}\left[
(\mathbf y_i-\boldsymbol\mu_i)^{\top}
\boldsymbol\Sigma_i^{-1}
(\mathbf y_i-\boldsymbol\mu_i)
+\log\det\boldsymbol\Sigma_i
+3\log(2\pi)
\right]
```

최종 손실은 slot sparsity와 diversity 항을 포함한다.

```math
\mathcal L
= \mathcal L_{NLL}
+10^{-3}\mathcal R_{sparse}
+10^{-3}\mathcal R_{diverse}
```

AdamW, learning rate `0.001`, weight decay `0.0001`, gradient clipping `1.0`,
batch size 4, seed 1729를 사용했다. 최대 40 epoch 중 epoch 15가 최적
VALIDATION NLL을 기록했고 22개 epoch를 기록한 뒤 early stopping했다.

## 7. 파라미터 수를 직접 계산하면

### 7.1 슬롯 할당기

| 항목 | 계산 | 파라미터 |
|---|---:|---:|
| slot query | `4 × 768` | 3,072 |
| 768-wide MHA | `4D² + 4D`, `D=768` | 2,362,368 |
| LayerNorm | `2 × 768` | 1,536 |
| gate `1536 -> 768 -> 1` | `768×1536+768+1×768+1` | 1,181,185 |
| 합계 |  | **3,548,161** |

### 7.2 융합 모듈

| 항목 | 계산 | 파라미터 |
|---|---:|---:|
| document projection | `64×768+64` | 49,216 |
| market projection | `64×128+64` | 8,256 |
| 64-wide MHA | `4×64²+4×64` | 16,640 |
| slot LayerNorm | `2×64` | 128 |
| output `128 -> 64` | `64×128+64` | 8,256 |
| output LayerNorm | `2×64` | 128 |
| 합계 |  | **82,624** |

### 7.3 최종 Gaussian 디코더

```text
출력 수 = 평균 3 + Cholesky 3×(3+1)/2 = 9
파라미터 = 9×64 + 9 = 585
```

전체 학습 헤드는 다음과 같다.

```text
3,548,161 + 82,624 + 585 = 3,631,370 parameters
```

면접에서 “디코더가 363만 파라미터”라고 말할 때는 슬롯·융합·Gaussian
출력을 포함한 넓은 의미의 trainable head다. 마지막 `ProbabilisticPathDecoder`
클래스 자체는 585개 파라미터다.

## 8. 실제 실행 결과

| 항목 | 값 |
|---|---|
| TRAIN / VALIDATION / TEST | 22 / 6 / 8 |
| best epoch | 15 |
| best VALIDATION NLL | -3.2648975849 |
| checkpoint tensor | float32 27개, 14,528,080 bytes |
| encoder tensor in checkpoint | 0 |
| TEST stage count | 정확히 1 |
| plot | 12개 SVG |

세 horizon의 TEST 평균은 다음과 같다. NLL·CRPS·MAE는 낮을수록 좋다.

| 방법 | NLL | CRPS | MAE | 방향 정확도 | 80% 구간 포괄률 |
|---|---:|---:|---:|---:|---:|
| 모델 | -0.9690 | 0.04285 | 0.04839 | 0.2917 | 1.0000 |
| zero return | -2.4312 | 0.01038 | 0.01143 | 0.2917 | 0.9583 |
| TRAIN historical mean | -2.4233 | 0.01060 | 0.01187 | 0.4583 | 0.9583 |

모델은 두 기준선을 이기지 못했다. 80% 목표 구간의 실제 포괄률이 100%인
것도 우수한 calibration이라기보다 구간이 지나치게 넓다는 신호로 해석한다.

## 9. 결과가 낮았던 이유를 묻는다면

가장 먼저 말할 근거는 파라미터 대 표본 비율이다.

```text
TRAIN 22개 : trainable parameters 3,631,370개
```

특히 3,548,161개가 768차원 슬롯 attention과 gate에 집중돼 있다. 동결
인코더로 feature extraction 비용은 줄였지만, 작은 표본에 비해 학습 헤드가
여전히 너무 크다. 추가 원인 후보는 다음과 같다.

- IBM PatchTST는 ETTh1 시계열에 학습됐고 금융 도메인 모델이 아니다.
- 공시 36건은 모델 비교나 일반화 주장을 하기에는 매우 작다.
- 1·3·5일 수익률은 잡음이 크고 단순 zero-return 기준선이 강하다.
- 현재 슬롯 gate가 실제 정보량보다 높은 자유도를 제공할 수 있다.
- 100% interval coverage는 분산을 크게 예측하는 방향의 불안정성을 시사한다.

## 10. 다음 실험의 우선순위

현재 TEST를 보고 현재 결과를 튜닝하면 안 된다. 다음 개선은 새 계획·새
validation/TEST 잠금 아래 별도 실험으로 진행해야 한다.

1. 문서 상태를 먼저 `768 -> 64/128`로 축소한 뒤 슬롯 attention하여 헤드
   파라미터를 크게 줄인다.
2. TRAIN 지원을 늘리고 issuer·correction family가 분리된 여러 시간 fold를
   사용한다.
3. validation에서 head 크기, slot 수, regularization을 선택한다.
4. 금융 시계열에 맞는 self-supervised/domain adaptation을 별도 검증한다.
5. calibration set에서 scale 보정을 수행하고 새 TEST는 다시 한 번만 연다.

## 11. 예상 질문과 답변

### 왜 인코더를 fine-tuning하지 않았나?

면접 기한, CPU 환경, 표본 22개라는 제약에서 fine-tuning은 계산비용과
과적합 위험이 컸다. 그래서 사전학습 인코더를 동결하고 캐시하여 작은
trainable head의 연구 사이클을 먼저 완주했다.

### PatchTST의 forecast head는 왜 버렸나?

원래 head는 ETTh1의 특정 prediction task에 맞춰져 있고 우리 목표인
1·3·5일 금융 수익률과 출력 계약이 다르다. 따라서 encoder의 70개 tensor만
사용하고 2개 forecast-head tensor는 제거했다.

### 왜 점예측 대신 Gaussian인가?

수익률은 불확실성이 크고 1·3·5일 horizon이 서로 상관된다. 평균뿐 아니라
Cholesky factor를 출력하면 양의 정부호 공분산을 보장하면서 joint NLL과
구간 포괄률을 평가할 수 있다.

### 캐시는 왜 필요한가?

KoBigBird가 가장 비싸다. 인코더 결과와 provenance를 한 번 고정하면 디코더
구조를 바꿀 때 36건의 인코딩을 반복하지 않아도 된다. 동시에 encoder 관련
코드가 바뀌면 별도 compatibility receipt가 캐시 재사용을 거부한다.

### 성능이 안 좋으면 프로젝트가 실패한 것 아닌가?

예측 우수성 목표에는 실패했다. 하지만 end-to-end 실행과 연구 거버넌스
목표에는 성공했다. 특히 단순 기준선을 미리 고정했기 때문에 작은 표본의
validation 수치만 보고 성공이라고 과장하지 않았고, TEST 이후 튜닝도
차단했다. 면접에서는 이 구분을 명확히 말한다.

### 가장 큰 기술부채는 무엇인가?

학습 데이터에 비해 슬롯 할당기가 너무 크다는 점, strict MVP 수준의 여러
시간 fold와 완전한 sealed-label capability가 아직 없다는 점, 그리고 현재
결과가 로컬 ignored artifact에 의존한다는 점이다.

## 12. 말하면 안 되는 주장

- “IBM PatchTST가 금융 데이터로 사전학습됐다.”
- “모델이 주가를 잘 예측한다.”
- “TEST 8건으로 시장 전체 성능을 입증했다.”
- “80% 구간이 100%를 포함했으므로 calibration이 완벽하다.”
- “정식 MVP G1~G12 전체가 완성됐다.”

정확한 표현은 다음과 같다.

> 면접용 수직 슬라이스의 데이터-모델-평가 사이클을 완성했고, 고정 기준선
> 비교에서는 성능 우위를 확인하지 못했다. 현재 결과는 아키텍처와 연구
> 절차의 작동 증거이며, 예측력 주장이 아니다.
