"""
train.py
--------
모델 학습 모듈

투트랙 하이브리드 스태킹 앙상블 V8 아키텍처와
Optuna 기반 하이퍼파라미터 최적화 함수를 정의합니다.

최종 채택 아키텍처 (VotingBehaviorStacker_v8):
- 트리 기반 모델 (X_tree, 라벨 인코딩)   : LightGBM, XGBoost, RandomForest, CatBoost, ExtraTrees
- 신경망 기반 모델 (X_mlp, 원-핫 인코딩) : MLP, TabNet
- 메타 모델                               : LogisticRegression
- 최종 예측 방식                          : Stacking + Weighted Average 하이브리드 블렌딩

핵심 설계:
- 트리 모델과 신경망 모델에 각기 다른 인코딩 전략 적용
  (신경망은 라벨 인코딩 시 거리/크기 왜곡 발생 → 원-핫 인코딩 사용)
- K-Fold OOF AUC 기반 소프트맥스 가중치 자동 산출
- Stacking 예측값과 Weighted Average의 최적 혼합 비율(Alpha) 자동 탐색
- Optuna 학습 체크포인트 저장 (Colab 런타임 중단 대비)
"""

import os
import numpy as np
import joblib
import optuna

from scipy.optimize import minimize_scalar
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from pytorch_tabnet.tab_model import TabNetClassifier

from src.utils import seed_everything

seed_everything(42)
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ============================================================
# 스태킹 앙상블 클래스
# ============================================================

class VotingBehaviorStacker_v8:
    """
    투트랙 하이브리드 스태킹 앙상블 V8

    트리 기반 모델 5종과 신경망 기반 모델 2종(MLP, TabNet)을 결합합니다.
    각 모델 계열에 최적화된 인코딩 데이터를 독립적으로 제공합니다.

    학습 흐름:
    1. K-Fold OOF 예측으로 베이스 모델 학습
    2. OOF AUC 기반 소프트맥스 가중치 산출
    3. LogisticRegression 메타 모델로 스태킹
    4. Stacking 예측 + Weighted Average 최적 혼합 비율(Alpha) 탐색
    """

    def __init__(self, base_params=None, n_splits=5):
        self.n_splits   = n_splits
        self.base_params = base_params if base_params is not None else {}
        self.models_dict = {'lgbm': [], 'xgb': [], 'rf': [], 'cat': [], 'et': [], 'mlp': [], 'tabnet': []}
        self.meta_model   = None
        self.w_dict       = {}
        self.optimal_alpha = 0.5

    def get_base_models(self) -> dict:
        lgbm_p   = self.base_params.get('lgbm',   {'n_estimators': 100}).copy()
        xgb_p    = self.base_params.get('xgb',    {'n_estimators': 100}).copy()
        rf_p     = self.base_params.get('rf',     {'n_estimators': 100}).copy()
        cat_p    = self.base_params.get('cat',    {'iterations': 100}).copy()
        et_p     = self.base_params.get('et',     {'n_estimators': 100}).copy()
        mlp_p    = self.base_params.get('mlp',    {'hidden_layer_sizes': (128, 64), 'max_iter': 300}).copy()
        tabnet_p = self.base_params.get('tabnet', {'n_d': 16, 'n_a': 16}).copy()

        lgbm_p.update({'random_state': 42, 'verbose': -1})
        xgb_p.update({'random_state': 42, 'eval_metric': 'logloss'})
        rf_p.update({'max_features': 'sqrt', 'random_state': 42})
        cat_p.update({'random_seed': 42, 'verbose': 0})
        et_p.update({'max_features': 'sqrt', 'random_state': 42})
        mlp_p.update({'random_state': 42})
        tabnet_p.update({'verbose': 0, 'seed': 42, 'optimizer_params': {'lr': 0.02}})

        return {
            'lgbm'  : LGBMClassifier(**lgbm_p),
            'xgb'   : XGBClassifier(**xgb_p),
            'rf'    : RandomForestClassifier(**rf_p),
            'cat'   : CatBoostClassifier(**cat_p),
            'et'    : ExtraTreesClassifier(**et_p),
            'mlp'   : make_pipeline(StandardScaler(), MLPClassifier(**mlp_p)),
            'tabnet': TabNetClassifier(**tabnet_p),
        }

    def fit(self, X_tree, X_mlp, y):
        """
        베이스 모델 K-Fold OOF 학습 및 메타 모델 학습을 수행합니다.

        Parameters
        ----------
        X_tree : 라벨 인코딩된 트리 모델용 피처 데이터프레임
        X_mlp  : 원-핫 인코딩된 신경망 모델용 피처 데이터프레임
        y      : 타겟 시리즈 (0/1)
        """
        self.models_dict = {m: [] for m in self.models_dict}
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=42)
        oof_preds = {m: np.zeros(len(y)) for m in self.models_dict}

        for fold, (tr, val) in enumerate(skf.split(X_tree, y), 1):
            X_tr_tree, y_tr = X_tree.iloc[tr], y.iloc[tr]
            X_v_tree        = X_tree.iloc[val]
            X_tr_mlp        = X_mlp.iloc[tr]
            X_v_mlp         = X_mlp.iloc[val]

            current_models = self.get_base_models()
            for m_name, m_obj in current_models.items():
                if m_name == 'tabnet':
                    m_obj.fit(
                        X_train=X_tr_mlp.values, y_train=y_tr.values,
                        eval_set=[(X_v_mlp.values, y.iloc[val].values)],
                        eval_metric=['auc'], max_epochs=50, patience=10,
                        batch_size=256, virtual_batch_size=128,
                    )
                    oof_preds[m_name][val] = m_obj.predict_proba(X_v_mlp.values)[:, 1]
                elif m_name == 'mlp':
                    m_obj.fit(X_tr_mlp, y_tr)
                    oof_preds[m_name][val] = m_obj.predict_proba(X_v_mlp)[:, 1]
                else:
                    m_obj.fit(X_tr_tree, y_tr)
                    oof_preds[m_name][val] = m_obj.predict_proba(X_v_tree)[:, 1]

                self.models_dict[m_name].append(m_obj)
            print(f'Fold {fold} base models training completed.')

        # OOF AUC 기반 소프트맥스 가중치 산출
        oof_aucs      = {m: roc_auc_score(y, preds) for m, preds in oof_preds.items()}
        scaled_scores = (np.array(list(oof_aucs.values())) - 0.5) * 10
        softmax_w     = np.exp(scaled_scores) / np.sum(np.exp(scaled_scores))
        self.w_dict   = {m: w for m, w in zip(oof_aucs.keys(), softmax_w)}

        print('\n=== V8 모델별 가중치 ===')
        for m, w in self.w_dict.items():
            print(f'{m.upper():<8}: {w:.4f} (AUC: {oof_aucs[m]:.4f})')

        # LogisticRegression 메타 모델 학습
        X_meta         = np.column_stack([oof_preds[m] for m in self.models_dict])
        self.meta_model = LogisticRegression(max_iter=1000, random_state=42)
        self.meta_model.fit(X_meta, y)

        stacking_oof = self.meta_model.predict_proba(X_meta)[:, 1]
        weighted_oof = sum(oof_preds[m] * self.w_dict[m] for m in self.models_dict)

        # Stacking + Weighted Average 최적 혼합 비율(Alpha) 탐색
        def _obj(alpha):
            return -roc_auc_score(y, alpha * stacking_oof + (1 - alpha) * weighted_oof)

        self.optimal_alpha = minimize_scalar(_obj, bounds=(0, 1), method='bounded').x
        final_oof = self.optimal_alpha * stacking_oof + (1 - self.optimal_alpha) * weighted_oof

        print(f'\nOptimal Alpha : {self.optimal_alpha:.4f}')
        print(f'Final OOF AUC : {roc_auc_score(y, final_oof):.6f}\n')

    def predict_proba(self, X_test_tree, X_test_mlp):
        """
        테스트 데이터 예측 확률을 반환합니다.

        Parameters
        ----------
        X_test_tree : 라벨 인코딩된 트리 모델용 테스트 데이터프레임
        X_test_mlp  : 원-핫 인코딩된 신경망 모델용 테스트 데이터프레임

        Returns
        -------
        (N, 2) 형태의 예측 확률 배열
        """
        base_test_preds = {}
        for m_name in self.models_dict:
            if m_name == 'tabnet':
                base_test_preds[m_name] = np.mean(
                    [m.predict_proba(X_test_mlp.values)[:, 1] for m in self.models_dict[m_name]], axis=0
                )
            elif m_name == 'mlp':
                base_test_preds[m_name] = np.mean(
                    [m.predict_proba(X_test_mlp)[:, 1] for m in self.models_dict[m_name]], axis=0
                )
            else:
                base_test_preds[m_name] = np.mean(
                    [m.predict_proba(X_test_tree)[:, 1] for m in self.models_dict[m_name]], axis=0
                )

        X_meta_test  = np.column_stack([base_test_preds[m] for m in self.models_dict])
        stacking_pred = self.meta_model.predict_proba(X_meta_test)[:, 1]
        weighted_pred = sum(base_test_preds[m] * self.w_dict[m] for m in self.models_dict)

        final_proba = self.optimal_alpha * stacking_pred + (1 - self.optimal_alpha) * weighted_pred
        return np.column_stack([1 - final_proba, final_proba])


# ============================================================
# Optuna 하이퍼파라미터 최적화 함수
# ============================================================

def _run_study(objective, study_path: str, n_trials: int):
    """Optuna 스터디 실행 (체크포인트 이어하기 지원)"""
    if os.path.exists(study_path):
        study = joblib.load(study_path)
    else:
        study = optuna.create_study(direction='maximize')

    rem = n_trials - len(study.trials)
    if rem > 0:
        study.optimize(
            objective, n_trials=rem,
            callbacks=[lambda s, t: joblib.dump(s, study_path)]
        )
    return study


def tune_lgbm(X, y, n_trials: int = 20) -> dict:
    """LightGBM 하이퍼파라미터 최적화"""
    def objective(trial):
        params = {
            'n_estimators'     : trial.suggest_int('n_estimators', 100, 300),
            'learning_rate'    : trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'max_depth'        : trial.suggest_int('max_depth', 3, 9),
            'num_leaves'       : trial.suggest_int('num_leaves', 15, 63),
            'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
            'subsample'        : trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree' : trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'random_state': 42, 'verbose': -1,
        }
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros(len(X))
        for tr, val in skf.split(X, y):
            m = LGBMClassifier(**params)
            m.fit(X.iloc[tr], y.iloc[tr])
            oof[val] = m.predict_proba(X.iloc[val])[:, 1]
        return roc_auc_score(y, oof)

    study = _run_study(objective, 'optuna_study_lgbm.pkl', n_trials)
    p = study.best_params
    p.update({'random_state': 42, 'verbose': -1})
    return p


def tune_xgb(X, y, n_trials: int = 20) -> dict:
    """XGBoost 하이퍼파라미터 최적화"""
    def objective(trial):
        params = {
            'n_estimators'    : trial.suggest_int('n_estimators', 100, 300),
            'learning_rate'   : trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'max_depth'       : trial.suggest_int('max_depth', 3, 9),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'subsample'       : trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'random_state': 42, 'eval_metric': 'logloss',
        }
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros(len(X))
        for tr, val in skf.split(X, y):
            m = XGBClassifier(**params)
            m.fit(X.iloc[tr], y.iloc[tr])
            oof[val] = m.predict_proba(X.iloc[val])[:, 1]
        return roc_auc_score(y, oof)

    study = _run_study(objective, 'optuna_study_xgb.pkl', n_trials)
    p = study.best_params
    p.update({'random_state': 42, 'eval_metric': 'logloss'})
    return p


def tune_rf(X, y, n_trials: int = 20) -> dict:
    """RandomForest 하이퍼파라미터 최적화"""
    def objective(trial):
        params = {
            'n_estimators'    : trial.suggest_int('n_estimators', 100, 300),
            'max_depth'       : trial.suggest_int('max_depth', 5, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
            'min_samples_leaf' : trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features'    : trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            'random_state': 42,
        }
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros(len(X))
        for tr, val in skf.split(X, y):
            m = RandomForestClassifier(**params)
            m.fit(X.iloc[tr], y.iloc[tr])
            oof[val] = m.predict_proba(X.iloc[val])[:, 1]
        return roc_auc_score(y, oof)

    study = _run_study(objective, 'optuna_study_rf.pkl', n_trials)
    p = study.best_params
    p['random_state'] = 42
    return p


def tune_catboost(X, y, n_trials: int = 20) -> dict:
    """CatBoost 하이퍼파라미터 최적화"""
    def objective(trial):
        params = {
            'iterations'   : trial.suggest_int('iterations', 100, 300),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'depth'        : trial.suggest_int('depth', 3, 9),
            'l2_leaf_reg'  : trial.suggest_float('l2_leaf_reg', 1, 10),
            'random_seed': 42, 'verbose': 0,
        }
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros(len(X))
        for tr, val in skf.split(X, y):
            m = CatBoostClassifier(**params)
            m.fit(X.iloc[tr], y.iloc[tr])
            oof[val] = m.predict_proba(X.iloc[val])[:, 1]
        return roc_auc_score(y, oof)

    study = _run_study(objective, 'optuna_study_cat.pkl', n_trials)
    p = study.best_params
    p.update({'random_seed': 42, 'verbose': 0})
    return p


def tune_extratrees(X, y, n_trials: int = 20) -> dict:
    """ExtraTrees 하이퍼파라미터 최적화"""
    def objective(trial):
        params = {
            'n_estimators'    : trial.suggest_int('n_estimators', 100, 300),
            'max_depth'       : trial.suggest_int('max_depth', 5, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
            'min_samples_leaf' : trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features'    : trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            'random_state': 42,
        }
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros(len(X))
        for tr, val in skf.split(X, y):
            m = ExtraTreesClassifier(**params)
            m.fit(X.iloc[tr], y.iloc[tr])
            oof[val] = m.predict_proba(X.iloc[val])[:, 1]
        return roc_auc_score(y, oof)

    study = _run_study(objective, 'optuna_study_et.pkl', n_trials)
    p = study.best_params
    p['random_state'] = 42
    return p


def tune_mlp(X, y, n_trials: int = 15) -> dict:
    """MLP 하이퍼파라미터 최적화"""
    def objective(trial):
        params = {
            'hidden_layer_sizes': trial.suggest_categorical(
                'hidden_layer_sizes', [(64,), (64, 32), (128, 64), (128, 64, 32)]
            ),
            'activation'        : trial.suggest_categorical('activation', ['relu', 'tanh']),
            'alpha'             : trial.suggest_float('alpha', 1e-4, 1e-1, log=True),
            'learning_rate_init': trial.suggest_float('learning_rate_init', 1e-4, 1e-2, log=True),
            'max_iter': 300, 'early_stopping': True, 'random_state': 42,
        }
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros(len(X))
        for tr, val in skf.split(X, y):
            model = make_pipeline(StandardScaler(), MLPClassifier(**params))
            model.fit(X.iloc[tr], y.iloc[tr])
            oof[val] = model.predict_proba(X.iloc[val])[:, 1]
        return roc_auc_score(y, oof)

    study = _run_study(objective, 'optuna_study_mlp.pkl', n_trials)
    p = study.best_params
    p.update({'max_iter': 300, 'early_stopping': True, 'random_state': 42})
    print(f'[MLP 최고 OOF AUC]: {study.best_value:.6f}')
    return p


def tune_tabnet(X, y, n_trials: int = 10) -> dict:
    """TabNet 하이퍼파라미터 최적화"""
    def objective(trial):
        n_d           = trial.suggest_int('n_d', 8, 32, step=8)
        n_steps       = trial.suggest_int('n_steps', 3, 5)
        gamma         = trial.suggest_float('gamma', 1.0, 1.5)
        lambda_sparse = trial.suggest_float('lambda_sparse', 1e-4, 1e-2, log=True)

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        oof = np.zeros(len(y))
        for tr, val in skf.split(X, y):
            model = TabNetClassifier(
                n_d=n_d, n_a=n_d, n_steps=n_steps,
                gamma=gamma, lambda_sparse=lambda_sparse,
                optimizer_params={'lr': 0.02}, verbose=0, seed=42,
            )
            model.fit(
                X_train=X.iloc[tr].values, y_train=y.iloc[tr].values,
                eval_set=[(X.iloc[val].values, y.iloc[val].values)],
                eval_metric=['auc'], max_epochs=50, patience=10,
                batch_size=256, virtual_batch_size=128,
            )
            oof[val] = model.predict_proba(X.iloc[val].values)[:, 1]
        return roc_auc_score(y, oof)

    study = _run_study(objective, 'optuna_study_tabnet.pkl', n_trials)
    p = study.best_params
    p['n_a'] = p['n_d']
    print(f'[TabNet 최고 OOF AUC]: {study.best_value:.6f}')
    return p