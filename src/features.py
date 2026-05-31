"""
features.py
-----------
피처 엔지니어링 모듈

심리·행동 데이터 및 인구통계 정보를 활용한 투표 여부 예측을 위한
전처리 함수 5가지를 정의합니다.

전처리 전략 진화 순서:
- preprocess_data      (v1) : 기본 파생 변수 생성
- preprocess_data_v2   (v2) : v1 + 인구통계 교호작용 변수 추가
- preprocess_data_v3   (v3) : v2 - 노이즈(연령 교호작용) 제거 (최종 트리 기반 채택)
- preprocess_data_mlp       : v3 기반 + 원-핫 인코딩 (신경망용)
- preprocess_data_v4        : v3 기반 + 교차 비율(Pairwise Ratios) 파생 변수 추가
- preprocess_data_v4_mlp    : v4 기반 + 원-핫 인코딩 (신경망용)

도메인 지식 기반 파생 변수:
- Q{x}_weighted     : 마키아벨리즘 응답 점수 × 응답 시간 로그값 (인지적 부하 반영)
- Big 5 (TIPI)      : Extraversion, Agreeableness, Conscientiousness,
                      Emotional_Stability, Openness
- wr_score          : 실존 단어 인지 총점 (어휘 신뢰도)
- wf_score          : 허구 단어 인지 총점 (사회적 바람직성 편향 지표)
- is_bluffer        : 허구 단어를 안다고 응답한 경우 (과장 성향 플래그)
- wr_reliability    : 실존 단어 / (허구 단어 + 1) (신뢰도 비율)
- Pairwise Ratios   : 마키아벨리즘 및 TIPI 문항 간 1:1 교차 비율
                      (응답자 개인의 절대 점수 편향 상쇄)
"""

import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.preprocessing import LabelEncoder


# ============================================================
# 내부 헬퍼 함수
# ============================================================

def _add_pairwise_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """
    마키아벨리즘(QA) 및 성격 테스트(tp) 문항 간의 1:1 교차 비율을 생성합니다.

    응답 점수의 절대적 크기(편향)를 상쇄하고,
    각 성향 간의 상대적 강도를 피처화합니다.
    ZeroDivisionError 방지를 위해 분모에 1e-5를 추가합니다.

    Parameters
    ----------
    df : 입력 데이터프레임

    Returns
    -------
    교차 비율 파생 변수가 추가된 데이터프레임 (원본 보존)
    """
    df_new = df.copy()

    # 마키아벨리즘 응답(QA) 교차 비율 생성
    qa_cols = [f'Q{chr(i)}A' for i in range(ord('a'), ord('t') + 1)]
    qa_exist = [c for c in qa_cols if c in df_new.columns]

    if len(qa_exist) > 1:
        pairs_mach = {
            f"{a}_dv_{b}": df_new[a] / (df_new[b] + 1e-5)
            for a, b in combinations(qa_exist, 2)
        }
        df_new = pd.concat([df_new, pd.DataFrame(pairs_mach, index=df_new.index)], axis=1)

    # 성격 테스트(tp) 간의 교차 비율 생성
    tp_cols  = [f'tp{str(i).zfill(2)}' for i in range(1, 11)]
    tp_exist = [c for c in tp_cols if c in df_new.columns]

    if len(tp_exist) > 1:
        pairs_tipi = {
            f"tp_{a[-2:]}_dv_{b[-2:]}": df_new[a] / (df_new[b] + 1e-5)
            for a, b in combinations(tp_exist, 2)
        }
        df_new = pd.concat([df_new, pd.DataFrame(pairs_tipi, index=df_new.index)], axis=1)

    return df_new


def _add_base_features(df: pd.DataFrame) -> tuple:
    """
    모든 전처리 버전에서 공통으로 사용하는 파생 변수를 생성합니다.

    Returns
    -------
    (df_processed, qa_cols, wr_cols, wf_cols)
    """
    df_processed = df.copy()
    questions = [chr(i) for i in range(ord('a'), ord('t') + 1)]

    # 마키아벨리즘 문항 가중치 (응답 점수 × 응답 시간 로그값)
    for q in questions:
        col_a, col_e = f'Q{q}A', f'Q{q}E'
        if col_a in df_processed.columns and col_e in df_processed.columns:
            df_processed[f'Q{q}_weighted'] = df_processed[col_a] * np.log1p(df_processed[col_e])

    # 마키아벨리즘 총점
    qa_cols = [f'Q{q}A' for q in questions if f'Q{q}A' in df_processed.columns]
    df_processed['mach_total'] = df_processed[qa_cols].sum(axis=1)

    # TIPI 10문항 → Big 5 성격 특성 점수 (역채점 적용)
    df_processed['Extraversion']        = df_processed['tp01'] - df_processed['tp06']
    df_processed['Agreeableness']       = df_processed['tp07'] - df_processed['tp02']
    df_processed['Conscientiousness']   = df_processed['tp03'] - df_processed['tp08']
    df_processed['Emotional_Stability'] = df_processed['tp09'] - df_processed['tp04']
    df_processed['Openness']            = df_processed['tp05'] - df_processed['tp10']

    # 어휘력 기반 신뢰도 지표
    wr_cols = [f'wr_{i:02d}' for i in range(1, 14)]
    wf_cols = [f'wf_{i:02d}' for i in range(1, 4)]
    df_processed['wr_score']       = df_processed[wr_cols].sum(axis=1)
    df_processed['wf_score']       = df_processed[wf_cols].sum(axis=1)
    df_processed['is_bluffer']     = (df_processed['wf_score'] > 0).astype(int)
    df_processed['wr_reliability'] = df_processed['wr_score'] / (df_processed['wf_score'] + 1)

    # 가족 수 이상치 캡핑 (최대 10)
    df_processed.loc[df_processed['familysize'] > 10, 'familysize'] = 10

    return df_processed, qa_cols, wr_cols, wf_cols


# ============================================================
# 전처리 함수
# ============================================================

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    v1 전처리: 기본 파생 변수 생성 (원본 컬럼 유지, 기준 모델용)

    Parameters
    ----------
    df : 원본 데이터프레임

    Returns
    -------
    전처리된 데이터프레임
    """
    df_processed = df.copy()
    questions = [chr(i) for i in range(ord('a'), ord('t') + 1)]

    for q in questions:
        col_a, col_e = f'Q{q}A', f'Q{q}E'
        if col_a in df_processed.columns and col_e in df_processed.columns:
            df_processed[f'Q{q}_weighted'] = df_processed[col_a] * np.log1p(df_processed[col_e])

    df_processed['Extraversion']        = df_processed['tp01'] - df_processed['tp06']
    df_processed['Agreeableness']       = df_processed['tp07'] - df_processed['tp02']
    df_processed['Conscientiousness']   = df_processed['tp03'] - df_processed['tp08']
    df_processed['Emotional_Stability'] = df_processed['tp09'] - df_processed['tp04']
    df_processed['Openness']            = df_processed['tp05'] - df_processed['tp10']

    wr_cols = [f'wr_{i:02d}' for i in range(1, 14)]
    wf_cols = [f'wf_{i:02d}' for i in range(1, 4)]
    df_processed['wr_score']   = df_processed[wr_cols].sum(axis=1)
    df_processed['wf_score']   = df_processed[wf_cols].sum(axis=1)
    df_processed['is_bluffer'] = (df_processed['wf_score'] > 0).astype(int)

    df_processed.loc[df_processed['familysize'] > 10, 'familysize'] = 10
    df_processed['family_group'] = pd.cut(
        df_processed['familysize'], bins=[-1, 1, 3, 10], labels=[0, 1, 2]
    ).astype(int)

    le = LabelEncoder()
    for col in df_processed.select_dtypes(include=['object']).columns:
        df_processed[col] = le.fit_transform(df_processed[col])

    return df_processed


def preprocess_data_v2(df: pd.DataFrame) -> pd.DataFrame:
    """
    v2 전처리: v1 기반 + 인구통계 교호작용 변수 추가

    추가 변수:
    - age_x_education : 연령대 × 교육 수준
    - age_x_married   : 연령대 × 결혼 여부
    - age_x_race      : 연령대 × 인종

    Parameters
    ----------
    df : 원본 데이터프레임

    Returns
    -------
    전처리된 데이터프레임
    """
    df_processed, qa_cols, wr_cols, wf_cols = _add_base_features(df)

    le = LabelEncoder()
    for col in df_processed.select_dtypes(include=['object']).columns:
        df_processed[col] = le.fit_transform(df_processed[col])

    df_processed['age_x_education'] = df_processed['age_group'] * df_processed['education']
    df_processed['age_x_married']   = df_processed['age_group'] * df_processed['married']
    df_processed['age_x_race']      = df_processed['age_group'] * df_processed['race']

    drop_cols = [c for c in qa_cols + wr_cols + wf_cols + ['family_group'] if c in df_processed.columns]
    df_processed = df_processed.drop(columns=drop_cols)

    return df_processed


def preprocess_data_v3(df: pd.DataFrame) -> pd.DataFrame:
    """
    v3 전처리: v2 기반 - 노이즈(연령 교호작용) 제거 (최종 트리 기반 모델 채택)

    v2에서 추가한 age_x_* 변수가 오히려 노이즈로 작용하여 제거했습니다.

    Parameters
    ----------
    df : 원본 데이터프레임

    Returns
    -------
    전처리된 데이터프레임
    """
    df_processed, qa_cols, wr_cols, wf_cols = _add_base_features(df)

    le = LabelEncoder()
    for col in df_processed.select_dtypes(include=['object']).columns:
        df_processed[col] = le.fit_transform(df_processed[col])

    drop_cols = [c for c in qa_cols + wr_cols + wf_cols + ['family_group'] if c in df_processed.columns]
    df_processed = df_processed.drop(columns=drop_cols)

    return df_processed


def preprocess_data_mlp(df: pd.DataFrame) -> pd.DataFrame:
    """
    MLP 전처리: v3 기반 + 원-핫 인코딩 (신경망 모델용)

    트리 모델의 라벨 인코딩 대신 원-핫 인코딩을 적용하여
    신경망이 범주형 변수의 거리/크기 왜곡 없이 학습하도록 합니다.
    모든 컬럼을 float으로 변환합니다.

    Parameters
    ----------
    df : 원본 데이터프레임

    Returns
    -------
    전처리된 데이터프레임 (float)
    """
    df_processed, qa_cols, wr_cols, wf_cols = _add_base_features(df)

    cat_cols = df_processed.select_dtypes(include=['object']).columns
    df_processed = pd.get_dummies(df_processed, columns=cat_cols, drop_first=True)

    drop_cols = [c for c in qa_cols + wr_cols + wf_cols + ['family_group'] if c in df_processed.columns]
    df_processed = df_processed.drop(columns=drop_cols)

    return df_processed.astype(float)


def preprocess_data_v4(df: pd.DataFrame) -> pd.DataFrame:
    """
    v4 전처리: v3 기반 + 교차 비율(Pairwise Ratios) 파생 변수 추가 (트리 모델용)

    마키아벨리즘 및 TIPI 문항 간의 1:1 비율을 생성하여
    응답자 개인의 절대 점수 편향을 상쇄합니다.

    Parameters
    ----------
    df : 원본 데이터프레임

    Returns
    -------
    전처리된 데이터프레임
    """
    df_processed, qa_cols, wr_cols, wf_cols = _add_base_features(df)

    df_processed = _add_pairwise_ratios(df_processed)

    le = LabelEncoder()
    for col in df_processed.select_dtypes(include=['object']).columns:
        df_processed[col] = le.fit_transform(df_processed[col])

    drop_cols = [c for c in qa_cols + wr_cols + wf_cols + ['family_group'] if c in df_processed.columns]
    df_processed = df_processed.drop(columns=drop_cols)

    return df_processed


def preprocess_data_v4_mlp(df: pd.DataFrame) -> pd.DataFrame:
    """
    v4 MLP 전처리: v4 기반 + 원-핫 인코딩 (신경망 모델용)

    Parameters
    ----------
    df : 원본 데이터프레임

    Returns
    -------
    전처리된 데이터프레임 (float)
    """
    df_processed, qa_cols, wr_cols, wf_cols = _add_base_features(df)

    df_processed = _add_pairwise_ratios(df_processed)

    cat_cols = df_processed.select_dtypes(include=['object']).columns
    df_processed = pd.get_dummies(df_processed, columns=cat_cols, drop_first=True)

    drop_cols = [c for c in qa_cols + wr_cols + wf_cols + ['family_group'] if c in df_processed.columns]
    df_processed = df_processed.drop(columns=drop_cols)

    return df_processed.astype(float)