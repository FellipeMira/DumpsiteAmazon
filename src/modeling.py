"""
modeling.py — Treino, tuning (Optuna) e pipelines para SVM, RF e XGBoost.

Decisões-chave:
  - Optuna para busca bayesiana de hiperparâmetros
  - Scoring = f1_macro (melhor equilíbrio entre classes)
  - StandardScaler dentro do pipeline (SVM)
  - class_weight explorado como hiperparâmetro
  - Nenhum data leakage: CV sempre no treino; scaler por fold
"""

from typing import Dict, List, Any, Optional
import warnings

import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score

from xgboost import XGBClassifier

from src.config import (
    RANDOM_STATE,
    PRIORITY_CLASS,
    OPTUNA_SVM_TRIALS,
    OPTUNA_RF_TRIALS,
    OPTUNA_XGB_TRIALS,
    OPTUNA_CV_FOLDS,
    OPTUNA_SCORING,
)
from src.utils import LOG, timed, save_table

# Silenciar logs do Optuna durante otimização
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


# =============================================================================
# Helpers
# =============================================================================
def _get_cv():
    return StratifiedKFold(
        n_splits=OPTUNA_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )


def _build_class_weight(y: pd.Series, extra_weight_class0: float = 1.0) -> dict:
    """
    Constrói class_weight balanced + multiplicador extra para classe 0.
    """
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    cw = dict(zip(classes, weights))
    cw[PRIORITY_CLASS] = cw[PRIORITY_CLASS] * extra_weight_class0
    return cw


# =============================================================================
# SVM Optuna
# =============================================================================
def _svm_objective(trial, X, y, cv):
    """Objective function para Optuna — SVM."""
    C = trial.suggest_float("C", 0.01, 100.0, log=True)
    gamma = trial.suggest_float("gamma", 1e-4, 1.0, log=True)
    kernel = trial.suggest_categorical("kernel", ["rbf", "poly"])
    class0_weight = trial.suggest_float("class0_extra_weight", 1.0, 5.0)

    cw = _build_class_weight(y, extra_weight_class0=class0_weight)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            C=C, gamma=gamma, kernel=kernel,
            class_weight=cw,
            probability=True,
            random_state=RANDOM_STATE,
            cache_size=500,
        )),
    ])

    scores = cross_val_score(pipe, X, y, cv=cv, scoring=OPTUNA_SCORING, n_jobs=-1)
    return scores.mean()


@timed
def tune_svm(X_train: pd.DataFrame, y_train: pd.Series) -> Dict:
    """Tuning do SVM com Optuna. Retorna melhor pipeline e parâmetros."""
    LOG.info(f"  Optuna SVM: {OPTUNA_SVM_TRIALS} trials...")
    cv = _get_cv()

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(
        lambda trial: _svm_objective(trial, X_train, y_train, cv),
        n_trials=OPTUNA_SVM_TRIALS,
        show_progress_bar=False,
    )

    best = study.best_params
    LOG.info(f"  Melhor SVM: f1_macro={study.best_value:.4f}, params={best}")

    # Reconstruir melhor pipeline
    cw = _build_class_weight(y_train, extra_weight_class0=best["class0_extra_weight"])
    best_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            C=best["C"],
            gamma=best["gamma"],
            kernel=best["kernel"],
            class_weight=cw,
            probability=True,
            random_state=RANDOM_STATE,
        )),
    ])
    best_pipe.fit(X_train, y_train)

    return {
        "model": best_pipe,
        "best_params": best,
        "best_score": study.best_value,
        "study": study,
        "name": "SVM",
    }


# =============================================================================
# Random Forest Optuna
# =============================================================================
def _rf_objective(trial, X, y, cv):
    """Objective function para Optuna — Random Forest."""
    n_estimators = trial.suggest_int("n_estimators", 100, 1000, step=50)
    max_depth = trial.suggest_int("max_depth", 5, 50)
    min_samples_split = trial.suggest_int("min_samples_split", 2, 20)
    min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 10)
    max_features = trial.suggest_categorical("max_features", ["sqrt", "log2"])
    class0_weight = trial.suggest_float("class0_extra_weight", 1.0, 5.0)

    cw = _build_class_weight(y, extra_weight_class0=class0_weight)

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight=cw,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    scores = cross_val_score(rf, X, y, cv=cv, scoring=OPTUNA_SCORING, n_jobs=-1)
    return scores.mean()


@timed
def tune_rf(X_train: pd.DataFrame, y_train: pd.Series) -> Dict:
    """Tuning do Random Forest com Optuna."""
    LOG.info(f"  Optuna RF: {OPTUNA_RF_TRIALS} trials...")
    cv = _get_cv()

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(
        lambda trial: _rf_objective(trial, X_train, y_train, cv),
        n_trials=OPTUNA_RF_TRIALS,
        show_progress_bar=False,
    )

    best = study.best_params
    LOG.info(f"  Melhor RF: f1_macro={study.best_value:.4f}, params={best}")

    cw = _build_class_weight(y_train, extra_weight_class0=best["class0_extra_weight"])
    best_model = RandomForestClassifier(
        n_estimators=best["n_estimators"],
        max_depth=best["max_depth"],
        min_samples_split=best["min_samples_split"],
        min_samples_leaf=best["min_samples_leaf"],
        max_features=best["max_features"],
        class_weight=cw,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    best_model.fit(X_train, y_train)

    return {
        "model": best_model,
        "best_params": best,
        "best_score": study.best_value,
        "study": study,
        "name": "RandomForest",
    }


# =============================================================================
# XGBoost Optuna
# =============================================================================
def _xgb_objective(trial, X, y, cv):
    """Objective function para Optuna — XGBoost."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
    }

    # Sample weight para classe 0
    class0_weight = trial.suggest_float("class0_extra_weight", 1.0, 5.0)
    cw = _build_class_weight(y, extra_weight_class0=class0_weight)
    sample_weights = np.array([cw[label] for label in y])

    xgb = XGBClassifier(
        **params,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )

    # CV com sample_weight via fit_params
    from sklearn.model_selection import cross_val_score

    # cross_val_score não suporta fit_params diretamente para sample_weight de forma limpa
    # Usar loop manual para incorporar sample_weight
    scores = []
    for train_idx, val_idx in cv.split(X, y):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        sw_tr = sample_weights[train_idx]

        xgb_clone = XGBClassifier(
            **params,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        )
        xgb_clone.fit(X_tr, y_tr, sample_weight=sw_tr)

        from sklearn.metrics import f1_score
        y_pred = xgb_clone.predict(X_val)
        scores.append(f1_score(y_val, y_pred, average="macro"))

    return np.mean(scores)


@timed
def tune_xgb(X_train: pd.DataFrame, y_train: pd.Series) -> Dict:
    """Tuning do XGBoost com Optuna."""
    LOG.info(f"  Optuna XGBoost: {OPTUNA_XGB_TRIALS} trials...")
    cv = _get_cv()

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(
        lambda trial: _xgb_objective(trial, X_train, y_train, cv),
        n_trials=OPTUNA_XGB_TRIALS,
        show_progress_bar=False,
    )

    best = study.best_params
    LOG.info(f"  Melhor XGBoost: f1_macro={study.best_value:.4f}, params={best}")

    # Retreinar com sample_weight
    class0_weight = best.pop("class0_extra_weight")
    cw = _build_class_weight(y_train, extra_weight_class0=class0_weight)
    sample_weights = np.array([cw[label] for label in y_train])

    best_model = XGBClassifier(
        **best,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )
    best_model.fit(X_train, y_train, sample_weight=sample_weights)

    # Restaurar para registro
    best["class0_extra_weight"] = class0_weight

    return {
        "model": best_model,
        "best_params": best,
        "best_score": study.best_value,
        "study": study,
        "name": "XGBoost",
    }


# =============================================================================
# Pipeline completo de modelagem
# =============================================================================
@timed
def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_sets: Dict[str, List[str]],
    dataset_label: str = "conservative",
) -> List[Dict]:
    """
    Treina SVM, RF e XGBoost para cada conjunto de features.

    Retorna lista de dicts com modelo treinado, parâmetros e metadados.
    """
    results = []

    for fs_name, fs_cols in feature_sets.items():
        LOG.info(f"\n{'='*60}")
        LOG.info(f"Dataset: {dataset_label} | Features: {fs_name} ({len(fs_cols)})")
        LOG.info(f"{'='*60}")

        X_tr = X_train[fs_cols]

        # --- SVM ---
        svm_result = tune_svm(X_tr, y_train)
        svm_result["feature_set"] = fs_name
        svm_result["dataset"] = dataset_label
        svm_result["features"] = fs_cols
        results.append(svm_result)

        # --- Random Forest ---
        rf_result = tune_rf(X_tr, y_train)
        rf_result["feature_set"] = fs_name
        rf_result["dataset"] = dataset_label
        rf_result["features"] = fs_cols
        results.append(rf_result)

        # --- XGBoost ---
        xgb_result = tune_xgb(X_tr, y_train)
        xgb_result["feature_set"] = fs_name
        xgb_result["dataset"] = dataset_label
        xgb_result["features"] = fs_cols
        results.append(xgb_result)

    # Tabela resumo dos scores de CV
    summary_rows = []
    for r in results:
        summary_rows.append({
            "model": r["name"],
            "dataset": r["dataset"],
            "feature_set": r["feature_set"],
            "n_features": len(r["features"]),
            "cv_f1_macro": round(r["best_score"], 4),
        })
    summary_df = pd.DataFrame(summary_rows)
    save_table(summary_df, f"tuning_summary_{dataset_label}.csv", index=False)

    return results
