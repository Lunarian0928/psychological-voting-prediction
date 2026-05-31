"""
utils.py
--------
공통 유틸리티 모듈

- seed_everything : 재현성을 위한 랜덤 시드 고정
- save_model      : 모델 저장
- load_model      : 모델 로드
- save_submission : 제출 파일 생성
"""

import os
import random
import numpy as np
import pandas as pd
import joblib


def seed_everything(seed: int = 42) -> None:
    """재현성을 위해 Python, NumPy, 환경변수 랜덤 시드를 고정합니다."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)


def save_model(model, file_path: str) -> None:
    """
    모델을 지정된 경로에 저장합니다.
    디렉토리가 없으면 자동으로 생성합니다.

    Parameters
    ----------
    model     : 저장할 모델 객체
    file_path : 저장 경로 (.pkl)
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    joblib.dump(model, file_path)
    print(f'[*] 모델 저장 완료: {file_path}')


def load_model(file_path: str):
    """
    저장된 모델을 로드합니다.

    Parameters
    ----------
    file_path : 모델 파일 경로 (.pkl)

    Returns
    -------
    로드된 모델 객체
    """
    return joblib.load(file_path)


def save_submission(model, X_test: pd.DataFrame, sub_path: str, save_path: str) -> pd.DataFrame:
    """
    테스트 데이터 예측 후 제출용 CSV를 생성합니다.

    Parameters
    ----------
    model     : 학습된 모델 객체
    X_test    : 테스트 피처 데이터프레임
    sub_path  : sample_submission.csv 경로
    save_path : 제출 파일 저장 경로

    Returns
    -------
    제출용 데이터프레임
    """
    sub = pd.read_csv(sub_path)
    sub['voted'] = model.predict_proba(X_test)[:, 1]
    sub.to_csv(save_path, index=False)

    print(f'[*] 제출 파일 생성 완료: {save_path}')
    print(f'    예측값 샘플: {sub["voted"].values[:5]}')

    return sub