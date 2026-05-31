"""
predict.py
----------
추론 및 제출 파일 생성 모듈

학습된 모델로 테스트 데이터를 추론하고 제출용 CSV를 생성합니다.
단일 모델 추론과 두 모델의 앙상블 블렌딩을 지원합니다.
"""

import os
import numpy as np
import pandas as pd

from src.utils import load_model
from src.features import preprocess_data_v3, preprocess_data_mlp

MODEL_DIR      = './models'
SUBMISSION_DIR = './data/submission'


def predict_v8(
    test_raw: pd.DataFrame,
    model_name: str = 'voting_stacker_model_v8_final',
) -> pd.DataFrame:
    """
    V8 투트랙 모델로 테스트 데이터를 추론하고 제출용 CSV를 생성합니다.

    V8 모델은 트리용(X_tree)과 신경망용(X_mlp) 두 가지 데이터를 입력으로 받습니다.
    - X_tree : preprocess_data_v3 적용 (라벨 인코딩)
    - X_mlp  : preprocess_data_mlp  적용 (원-핫 인코딩)

    Parameters
    ----------
    test_raw   : 원본 테스트 데이터프레임
    model_name : 모델 파일명 (확장자 제외)

    Returns
    -------
    제출용 데이터프레임 (index, voted)
    """
    model_path = os.path.join(MODEL_DIR, f'{model_name}.pkl')
    model      = load_model(model_path)

    # 투트랙 전처리
    processed_tree = preprocess_data_v3(test_raw)
    processed_mlp  = preprocess_data_mlp(test_raw)

    X_test_tree = processed_tree.drop(columns=['index'], errors='ignore')
    X_test_mlp  = processed_mlp.drop(columns=['index'], errors='ignore')

    proba = model.predict_proba(X_test_tree, X_test_mlp)

    submission = pd.DataFrame({
        'index': test_raw['index'],
        'voted': proba[:, 1],
    })

    os.makedirs(SUBMISSION_DIR, exist_ok=True)
    save_path = os.path.join(SUBMISSION_DIR, f'submission_{model_name}.csv')
    submission.to_csv(save_path, index=False)

    print(f'[*] 제출 파일 생성 완료: {save_path}')
    print(submission.head())

    return submission


def blend_submissions(
    my_sub_path: str,
    team_sub_path: str,
    my_weight: float = 0.5,
    save_name: str = 'submission_blend_final',
) -> pd.DataFrame:
    """
    두 제출 파일을 가중 평균으로 블렌딩합니다.

    index 기준으로 병합하여 데이터 순서 오류를 방지합니다.

    Parameters
    ----------
    my_sub_path   : 본인 제출 파일 경로
    team_sub_path : 팀원 제출 파일 경로
    my_weight     : 본인 모델 가중치 (기본 0.5)
    save_name     : 저장 파일명 (확장자 제외)

    Returns
    -------
    블렌딩된 제출용 데이터프레임
    """
    my_sub   = pd.read_csv(my_sub_path)
    team_sub = pd.read_csv(team_sub_path)

    blended = pd.merge(my_sub, team_sub, on='index', suffixes=('_my', '_team'))
    blended['voted'] = (
        blended['voted_my']   * my_weight +
        blended['voted_team'] * (1 - my_weight)
    )

    final = blended[['index', 'voted']]

    os.makedirs(SUBMISSION_DIR, exist_ok=True)
    save_path = os.path.join(SUBMISSION_DIR, f'{save_name}.csv')
    final.to_csv(save_path, index=False)

    print(f'[*] 블렌딩 파일 생성 완료: {save_path}')
    print(f'    가중치 — 본인: {my_weight:.1f} | 팀원: {1 - my_weight:.1f}')
    print(final.head())

    return final


def print_model_summary(model) -> None:
    """
    V8 모델의 주요 파라미터와 가중치 정보를 출력합니다.

    Parameters
    ----------
    model : 학습된 VotingBehaviorStacker_v8 객체
    """
    print('=== Base Hyperparameters ===')
    for name, params in model.base_params.items():
        print(f'[{name.upper()}] {params}')

    print(f'\n=== Optimal Alpha ===\n{model.optimal_alpha:.4f}')

    print('\n=== Soft-Voting Weights ===')
    w_df = pd.DataFrame(
        list(model.w_dict.items()), columns=['Model', 'Weight']
    ).sort_values('Weight', ascending=False)
    print(w_df.to_string(index=False))

    print('\n=== Meta Model Coefficients ===')
    coef_df = pd.DataFrame({
        'Model'    : list(model.models_dict.keys()),
        'Meta_Coef': model.meta_model.coef_[0],
    }).sort_values('Meta_Coef', ascending=False)
    print(coef_df.to_string(index=False))