# 심리·행동 데이터 기반 투표 여부 예측 AI

> 설문 기반의 심리·행동 데이터 및 인구통계 정보를 활용한 국가 선거 투표 여부(voted) 예측 AI 알고리즘 개발

![](https://velog.velcdn.com/images/lunarian0928/post/043be5ce-3aca-445a-a8fb-2cfbf6f3b944/image.png)

## 프로젝트 개요

- **주제**: 설문 기반의 심리·행동 데이터 및 인구통계 정보를 활용한 국가 선거 투표 여부(voted) 예측
- **목적**: 개인의 심리적 성향과 실제 행동(투표) 간의 상관관계를 머신러닝 모델로 파악하고, 예측 범용성이 뛰어난 분류 아키텍처를 설계하여 데이터 이면의 행동 패턴을 도출
- **평가 지표**: AUC (Area Under the ROC Curve)
- **주최**: 오즈코딩스쿨 AI 헬스케어 머신러닝 트랙 해커톤 (2026.03.23 ~ 2026.04.03)

## 기술 스택

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=flat-square)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat-square)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=flat-square)
![Optuna](https://img.shields.io/badge/Optuna-3B4EFF?style=flat-square)

## 프로젝트 구조

```
psychological-voting-prediction/
├── data/
│   ├── train.csv                  # 학습 데이터 (45,532 rows)
│   ├── test_x.csv                 # 추론 데이터 (11,383 rows)
│   └── submission/                # 제출 파일 저장 폴더
├── models/                        # 학습된 모델 저장 폴더 (.pkl)
├── notebooks/
│   ├── EDA.ipynb                  # 데이터 탐색 및 시각화
│   └── train.ipynb                # 모델 학습 및 추론 (Colab)
├── src/
│   ├── __init__.py
│   ├── features.py                # 전처리 및 피처 엔지니어링 함수
│   ├── train.py                   # 스태킹 앙상블 클래스 및 Optuna 최적화
│   ├── predict.py                 # 추론 및 제출 파일 생성
│   └── utils.py                   # 시드 고정, 모델 저장/로드
└── requirements.txt
```

## 데이터셋

- **Train**: 45,532 rows × 78 columns
- **Test**: 11,383 rows × 77 columns
- **Target**: 지난 해 국가 선거 투표 여부 (1=투표함, 2=투표하지 않음)
- **결측치**: 없음 (0%)
- **클래스 분포**: 투표함 54.7% / 투표하지 않음 45.3% (균형 데이터)

![](https://velog.velcdn.com/images/lunarian0928/post/482fff54-7cf0-4aa2-a36b-a13a81366d8f/image.png)

독립 변수는 4가지 축으로 구성됩니다.

| 분류 | 변수 | 설명 |
|------|------|------|
| 심리 성향 문항 | Qa~Qt (응답 점수/시간) | 마키아벨리즘 측정 20개 문항 (1~5점) 및 응답 소요 시간(ms) |
| 인구통계 변수 | age_group, education, gender 등 | 연령, 학력, 성별, 인종, 종교 등 사회문화적 배경 |
| 성격 특성 지표 | tp01~tp10 | Big 5 성격 특성 (TIPI) 측정 문항 |
| 어휘 인지 지표 | wr_, wf_ | 실존 단어 / 허구 단어 인지 여부 (응답 신뢰도 지표) |

## 도메인 지식

### 마키아벨리즘 (Dark Triad)

![](https://velog.velcdn.com/images/lunarian0928/post/21ed9926-4c1d-46c9-9a0e-dd02d450e799/image.png)

Qa~Qt 문항은 'Mach-IV' 테스트를 기반으로 응답자의 반사회적 특성 및 제도에 대한 신뢰도를 수치화합니다. 마키아벨리즘 성향이 강한 집단은 합리적 선택 이론 관점에서 투표 행위의 비용(시간, 수고)이 이익보다 크다고 판단하여 기권할 가능성이 높습니다.

### Big 5 성격 특성 (TIPI)

`tp__` 지표를 통해 외향성, 친화성, 성실성, 신경증, 개방성 5가지 성격 차원을 측정합니다. 특히 성실성이 높은 개인은 투표를 시민의 의무로 규정하고 실천하려는 경향이 강하며, 신경증 수치가 높은 개인은 낮은 정치적 효능감으로 기권할 확률이 높아집니다.

### 사회적 바람직성 편향 (Social Desirability Bias)

![](https://velog.velcdn.com/images/lunarian0928/post/aa2028cb-2243-467a-a844-8f2eaa2baa2d/image.png)

존재하지 않는 허구 단어(`wf_`)의 뜻을 안다고 응답하는 행위는 자신을 긍정적으로 포장하려는 사회적 바람직성 편향의 결과입니다. 이는 설문 응답 전반의 신뢰성을 평가하는 핵심 지표로 활용됩니다.

## 탐색적 데이터 분석

### 인구통계 변수별 투표율

![](https://velog.velcdn.com/images/lunarian0928/post/6c9722a5-63f9-408e-b8e1-3c563158de01/image.png)

- **연령**: 10대(16.3%) → 70대 이상(73.6%) 단조 증가
- **학력**: 최저 학력(5.0%) vs 최고 학력(62.0%) — 57%p 격차
- **혼인 상태**: 기혼(66.7%) vs 미혼(32.3%)

### 이상치 탐지

![](https://velog.velcdn.com/images/lunarian0928/post/d35eb17c-394f-499f-9a7d-7b213d904283/image.png)

- **familysize**: 최대값 21억 (정수 오버플로우) — 캡핑 처리
- **응답 시간(QxE)**: 극단적 우편향 분포 — 로그 변환 적용

## 피처 엔지니어링

### 핵심 파생 변수

| 변수 | 수식 | 설명 |
|------|------|------|
| `Q{x}_weighted` | $Q_{xA} \times \ln(1 + Q_{xE})$ | 응답 점수 × 소요 시간 로그 (인지적 부하 반영) |
| Big 5 Score | Positive Item − Negative Item | TIPI 역채점 기반 성격 차원 점수 |
| `wr_reliability` | $\sum wr / (\sum wf + 1)$ | 응답 신뢰도 비율 |
| Pairwise Ratio | $Item_A / (Item_B + 10^{-5})$ | 심리 문항 간 상대적 강도 (235개 파생) |

### 알고리즘 맞춤형 인코딩

- **트리 모델**: 라벨 인코딩 (희소성 방지)
- **신경망 모델**: 원-핫 인코딩 + Float 변환 (거리/크기 왜곡 방지)

## 모델링 아키텍처 진화

### 성능 추이

| 모델 버전 | 핵심 변경점 | CV AUC | Test AUC |
|------|------|------|------|
| v1 | 트리 3종 스태킹 (Baseline) | - | 0.7768 |
| v4 | 트리 5종 확장 | 0.7697 | 0.7777 |
| v5 | 단일 트랙 트리 5종 앙상블 | 0.7697 | 0.7784 |
| v6 | 신경망 결합 (단일 인코딩의 한계) | 0.7699 | - |
| v7 | 투트랙 (라벨/원-핫 동기화) | 0.7707 | - |
| v8 | 하이브리드 파이프라인 (TabNet 추가) | 0.7715 | 0.7797 |
| **최종** | **RFECV 기반 Soft-Voting** | - | **0.7814** |

### 최종 아키텍처: VotingBehaviorStacker_v8

![](https://velog.velcdn.com/images/lunarian0928/post/09275c25-fc0d-4f7b-8214-f0dede3a4e10/image.png)

트리 기반 5종(LightGBM, XGBoost, RandomForest, CatBoost, ExtraTrees)과 신경망 2종(MLP, TabNet)을 결합한 투트랙 하이브리드 스태킹 앙상블입니다.

**핵심 설계:**
- 트리용 데이터(`X_tree`)와 신경망용 데이터(`X_mlp`)를 독립적으로 분리 입력
- K-Fold 동기화로 Data Leakage 차단
- OOF AUC 기반 소프트맥스 가중치 자동 산출
- LogisticRegression 메타 모델 스태킹 + Weighted Average 최적 혼합 비율(Alpha) 자동 탐색

**메타 모델 계수 해석:**

![](https://velog.velcdn.com/images/lunarian0928/post/49ca0081-2f6c-4a83-b08d-4d2b67a33259/image.png)

- **양(+) 계수**: XGB(2.1811), LGBM(2.0657) — 주성분 분류 신호
- **음(-) 계수**: RF(-1.5909), ET(-0.8774) — 부스팅 과적합 억제 페널티

### 최종 이종 앙상블 아키텍처

![](https://velog.velcdn.com/images/lunarian0928/post/d96c3a39-814d-4b58-a536-efc3a54a69df/image.png)

```
최종 예측 = 다중 신경망(NN) × 0.80 + 트리 Soft-Voting × 0.14 + LGBM-RFE × 0.06
```

- **RFECV 4-Seed 앙상블**: 4개 랜덤 시드로 독립 RFE 수행 → 하위 10% 피처 점진 제거 → 핵심 40개 이상 보존
- **NN 35 Models**: 5 Repeat × 7-Fold로 총 35개 신경망 학습 후 예측 확률 평균 → 분산 제어

## 변수 중요도 분석

### 트리 모델 기반

![](https://velog.velcdn.com/images/lunarian0928/post/618aee8b-afb4-4416-8855-b11b1bec1bc4/image.png)

`education`(117.70)과 `age_group`(117.16)이 최상위 분기 기준을 차지했습니다. 시민 자발주의 모델 가설을 알고리즘이 데이터로 입증한 결과입니다.

### RFECV 최종 선정 Top 15

![](https://velog.velcdn.com/images/lunarian0928/post/b944e1e8-001c-4520-8813-d6bd35bd52f6/image.png)

RFECV 적용 후 `Mach_score`(마키아벨리즘 총점)가 압도적인 1위로 부상했습니다. 교차 비율 파생 변수(`QaA_dv_QbA`)와 응답 소요 시간(`delay`)이 최상위권에 다수 포진하여 피처 엔지니어링 전략의 유효성이 수치로 검증되었습니다.

## 결론 및 인사이트

**1. 인구통계 vs 심리 성향의 영향력 대조**

v8 모델은 학력과 연령 등 거시적 인구통계 변수에 의존했으나, RFECV 최적화 후 마키아벨리즘 성향이 압도적 1위 예측 근거로 부상했습니다. 투표 기권의 실제 이유가 세대·학력 차이가 아니라 국가 제도에 대한 냉소주의와 이익 형량에 기반한 심리적 성향임을 알고리즘이 데이터로 증명했습니다.

**2. 도메인 기반 피처 엔지니어링의 유효성**

인간의 내밀한 심리 성향을 수학적 지표(교차 비율, 응답 시간 가중치)로 치환한 파생 변수들이 실제 노드 분기에서 가장 강력한 정보 획득량을 제공했습니다.

**3. 모델 복잡도와 노이즈 제어**

알고리즘의 수를 늘리는 것보다 데이터의 구조적 결함을 맞춤형 전처리로 치유하고 RFECV로 양질의 신호만 남겼을 때 성능이 극대화되었습니다.

## 참고

- [프로젝트 상세 분석 (Velog)](https://velog.io/@lunarian0928/AI-%ED%97%AC%EC%8A%A4%EC%BC%80%EC%96%B4-3%EA%B8%B0-%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D-%ED%8A%B8%EB%9E%99-%EC%8B%AC%EB%A6%AC-%EC%84%B1%ED%96%A5-%EC%98%88%EC%B8%A1-AI-%ED%95%B4%EC%BB%A4%ED%86%A4)
