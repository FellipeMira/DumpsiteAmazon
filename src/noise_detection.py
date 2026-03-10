"""
noise_detection.py — Detecção e remoção robusta de amostras ruidosas/poluídas.

Estratégia combinada (ensemble de 5 métodos):
  1. Isolation Forest por classe
  2. Local Outlier Factor por classe
  3. Distância ao centroide (Mahalanobis) por classe
  4. Cross-validation OOF — amostras consistentemente mal classificadas
  5. Cleanlab confident learning — detecção de label issues

Cada método vota se uma amostra é suspeita.  Duas versões de limpeza:
  - Conservadora: remoção com ≥3 votos (≥4 para classe 0)
  - Agressiva: remoção com ≥2 votos (≥4 para classe 0)
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from scipy.spatial.distance import mahalanobis

from src.config import (
    FEATURE_COLS,
    TARGET_COL,
    INDEX_COL,
    PRIORITY_CLASS,
    RANDOM_STATE,
    N_SPLITS,
    NOISE_CONSERVATIVE_VOTES,
    NOISE_AGGRESSIVE_VOTES,
    NOISE_CLASS0_PROTECT_VOTES,
)
from src.utils import LOG, timed, save_table, class_distribution


# =============================================================================
# 1. Isolation Forest por classe
# =============================================================================
def _isolation_forest_flags(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Retorna série booleana — True se a amostra é outlier por IF."""
    LOG.info("  [Noise 1/5] Isolation Forest por classe...")
    flags = pd.Series(False, index=X.index)
    for label in sorted(y.unique()):
        mask = y == label
        X_cls = X.loc[mask]
        iso = IsolationForest(
            contamination="auto",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        preds = iso.fit_predict(X_cls)
        n_outliers = (preds == -1).sum()
        flags.loc[X_cls.index[preds == -1]] = True
        LOG.info(f"    Classe {label}: {n_outliers}/{len(X_cls)} outliers")
    return flags


# =============================================================================
# 2. Local Outlier Factor por classe
# =============================================================================
def _lof_flags(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Retorna série booleana — True se a amostra é outlier por LOF."""
    LOG.info("  [Noise 2/5] Local Outlier Factor por classe...")
    flags = pd.Series(False, index=X.index)
    for label in sorted(y.unique()):
        mask = y == label
        X_cls = X.loc[mask]
        n_neighbors = min(20, len(X_cls) - 1)
        lof = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination="auto",
            n_jobs=-1,
        )
        preds = lof.fit_predict(X_cls)
        n_outliers = (preds == -1).sum()
        flags.loc[X_cls.index[preds == -1]] = True
        LOG.info(f"    Classe {label}: {n_outliers}/{len(X_cls)} outliers")
    return flags


# =============================================================================
# 3. Distância ao centroide (Mahalanobis) por classe
# =============================================================================
def _centroid_distance_flags(
    X: pd.DataFrame, y: pd.Series, percentile: float = 95.0
) -> pd.Series:
    """
    Calcula distância de Mahalanobis ao centroide de cada classe.
    Flag amostras acima do percentil especificado.
    Usa pseudo-inversa da covariância para robustez com multicolinearidade.
    """
    LOG.info("  [Noise 3/5] Distância ao centroide (Mahalanobis) por classe...")
    flags = pd.Series(False, index=X.index)

    for label in sorted(y.unique()):
        mask = y == label
        X_cls = X.loc[mask].values
        centroid = X_cls.mean(axis=0)
        cov = np.cov(X_cls, rowvar=False)
        # Pseudo-inversa para evitar singularidade
        cov_inv = np.linalg.pinv(cov)

        dists = np.array([
            mahalanobis(row, centroid, cov_inv) for row in X_cls
        ])
        threshold = np.percentile(dists, percentile)
        outlier_mask = dists > threshold
        idx_outliers = X.loc[mask].index[outlier_mask]
        flags.loc[idx_outliers] = True
        LOG.info(
            f"    Classe {label}: {outlier_mask.sum()}/{len(X_cls)} "
            f"outliers (dist > {threshold:.2f})"
        )
    return flags


# =============================================================================
# 4. Cross-validation OOF predictions
# =============================================================================
def _oof_misclassification_flags(
    X: pd.DataFrame, y: pd.Series, prob_threshold: float = 0.3
) -> pd.Series:
    """
    Treina RF em 5-fold stratified CV e coleta probabilidades OOF.
    Marca como suspeita se P(classe real) < prob_threshold.
    """
    LOG.info("  [Noise 4/5] Cross-validation OOF predictions...")

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    cv = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )

    # Probabilidades OOF
    proba = cross_val_predict(rf, X, y, cv=cv, method="predict_proba", n_jobs=-1)

    # Para cada amostra, pegar P(classe real)
    classes = rf.fit(X, y).classes_  # para mapear índices
    # Recalcular: cross_val_predict já retorna proba alinhada com classes_
    # Mas precisamos saber o mapping — as classes são os labels únicos ordenados
    classes_sorted = np.sort(y.unique())
    class_to_idx = {c: i for i, c in enumerate(classes_sorted)}

    p_true = np.array([
        proba[i, class_to_idx[y.iloc[i]]] for i in range(len(y))
    ])

    flags = pd.Series(p_true < prob_threshold, index=X.index)
    for label in sorted(y.unique()):
        mask = y == label
        n_flagged = flags[mask].sum()
        LOG.info(
            f"    Classe {label}: {n_flagged}/{mask.sum()} "
            f"com P(classe real) < {prob_threshold}"
        )
    return flags


# =============================================================================
# 5. Cleanlab confident learning
# =============================================================================
def _cleanlab_flags(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """
    Usa cleanlab para detectar label issues via confident learning.
    Fallback para False (sem flags) se cleanlab falhar.
    """
    LOG.info("  [Noise 5/5] Cleanlab confident learning...")
    flags = pd.Series(False, index=X.index)

    try:
        from cleanlab.classification import CleanLearning

        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced",
        )
        cl = CleanLearning(clf=rf, seed=RANDOM_STATE)
        label_issues = cl.find_label_issues(X.values, y.values)

        is_issue = label_issues["is_label_issue"]
        flags = pd.Series(is_issue.values, index=X.index)

        for label in sorted(y.unique()):
            mask = y == label
            n_issues = flags[mask].sum()
            LOG.info(f"    Classe {label}: {n_issues}/{mask.sum()} label issues")

    except ImportError:
        LOG.warning("  ⚠ cleanlab não disponível — método 5 desativado.")
    except Exception as e:
        LOG.warning(f"  ⚠ Erro no cleanlab: {e} — método 5 desativado.")

    return flags


# =============================================================================
# Ensemble: combinar votos e gerar versões de limpeza
# =============================================================================
@timed
def detect_noisy_samples(
    df: pd.DataFrame,
) -> Dict:
    """
    Executa os 5 métodos de detecção de ruído e combina por votação.

    Retorna dict com:
      - 'flags_df': DataFrame com votos por método e total
      - 'df_original': dataset original
      - 'df_conservative': dataset após remoção conservadora
      - 'df_aggressive': dataset após remoção agressiva
      - 'removed_conservative': índices removidos
      - 'removed_aggressive': índices removidos
      - 'summary': tabela resumo
    """
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    # --- Executar 5 métodos ---
    flags = pd.DataFrame(index=X.index)
    flags["isolation_forest"] = _isolation_forest_flags(X, y)
    flags["lof"] = _lof_flags(X, y)
    flags["centroid_dist"] = _centroid_distance_flags(X, y)
    flags["oof_misclass"] = _oof_misclassification_flags(X, y)
    flags["cleanlab"] = _cleanlab_flags(X, y)

    flags["total_votes"] = flags.sum(axis=1).astype(int)
    flags["label"] = y.values

    # Adicionar system:index para rastreabilidade
    if INDEX_COL in df.columns:
        flags["system_index"] = df[INDEX_COL].values

    # --- Versão conservadora ---
    # Regra geral: ≥ NOISE_CONSERVATIVE_VOTES votos → remover
    # Classe 0: mesma regra (3 votos), pois queremos conservar
    conservative_mask = flags["total_votes"] >= NOISE_CONSERVATIVE_VOTES
    remove_conservative = flags.index[conservative_mask]

    # --- Versão agressiva ---
    # Regra geral: ≥ NOISE_AGGRESSIVE_VOTES votos → remover
    # Classe 0: ≥ NOISE_CLASS0_PROTECT_VOTES votos (proteção)
    is_class0 = flags["label"] == PRIORITY_CLASS
    aggressive_general = (
        (~is_class0) & (flags["total_votes"] >= NOISE_AGGRESSIVE_VOTES)
    )
    aggressive_class0 = (
        is_class0 & (flags["total_votes"] >= NOISE_CLASS0_PROTECT_VOTES)
    )
    remove_aggressive = flags.index[aggressive_general | aggressive_class0]

    # --- Criar datasets limpos ---
    df_conservative = df.drop(index=remove_conservative).reset_index(drop=True)
    df_aggressive = df.drop(index=remove_aggressive).reset_index(drop=True)

    LOG.info(f"  Amostras removidas (conservadora): {len(remove_conservative)}")
    LOG.info(f"  Amostras removidas (agressiva):    {len(remove_aggressive)}")

    # --- Tabela resumo por classe ---
    rows = []
    for label in sorted(y.unique()):
        n_orig = (y == label).sum()
        n_cons = (df_conservative[TARGET_COL] == label).sum()
        n_aggr = (df_aggressive[TARGET_COL] == label).sum()
        rows.append({
            "label": label,
            "original": n_orig,
            "conservative": n_cons,
            "removed_conservative": n_orig - n_cons,
            "aggressive": n_aggr,
            "removed_aggressive": n_orig - n_aggr,
        })
    summary = pd.DataFrame(rows).set_index("label")
    LOG.info(f"  Resumo da limpeza:\n{summary.to_string()}")
    save_table(summary, "noise_detection_summary.csv")

    # --- Salvar lista de amostras flagadas ---
    flagged = flags[flags["total_votes"] >= 1].copy()
    flagged["action_conservative"] = "keep"
    flagged.loc[
        flagged.index.isin(remove_conservative), "action_conservative"
    ] = "removed"
    flagged["action_aggressive"] = "keep"
    flagged.loc[
        flagged.index.isin(remove_aggressive), "action_aggressive"
    ] = "removed"

    # Marcar sinalizadas (classe 0 com 2 votos: sinalizar mas manter)
    sinalizar_mask = (
        is_class0.reindex(flagged.index, fill_value=False)
        & (flagged["total_votes"] >= 2)
        & (flagged["total_votes"] < NOISE_CLASS0_PROTECT_VOTES)
    )
    flagged.loc[sinalizar_mask, "action_aggressive"] = "flagged_kept"

    save_table(flagged, "flagged_samples.csv")
    LOG.info(f"  Total de amostras com ≥1 voto: {len(flagged)}")

    return {
        "flags_df": flags,
        "df_original": df,
        "df_conservative": df_conservative,
        "df_aggressive": df_aggressive,
        "removed_conservative": remove_conservative.tolist(),
        "removed_aggressive": remove_aggressive.tolist(),
        "summary": summary,
    }
