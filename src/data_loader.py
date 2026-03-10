"""
data_loader.py — Leitura, validação e preparação dos dados.

Responsabilidades:
  - Carregar CSV com embeddings AlphaEarth
  - Validar integridade (shape, tipos, nulos, duplicatas)
  - Separar features / target
  - Split estratificado treino/teste
  - Gerar tabelas de resumo
"""

from typing import Tuple, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

from src.config import (
    RAW_CSV,
    FEATURE_COLS,
    TARGET_COL,
    DROP_COLS,
    INDEX_COL,
    TEST_SIZE,
    N_SPLITS,
    RANDOM_STATE,
)
from src.utils import LOG, timed, save_table, class_distribution


# =============================================================================
# Leitura e validação
# =============================================================================
@timed
def load_and_validate(path=None) -> pd.DataFrame:
    """
    Carrega o CSV e realiza validações completas.

    Retorna:
        DataFrame completo (com todas as colunas, incluindo auxiliares).
    """
    csv_path = path or RAW_CSV
    LOG.info(f"  Carregando: {csv_path}")
    df = pd.read_csv(csv_path)

    # --- Shape ---
    LOG.info(f"  Shape: {df.shape[0]} amostras × {df.shape[1]} colunas")

    # --- Tipos de dados ---
    LOG.info("  Verificando tipos de dados...")
    for col in FEATURE_COLS:
        if col not in df.columns:
            raise ValueError(f"Feature esperada ausente: {col}")
        if not np.issubdtype(df[col].dtype, np.number):
            raise TypeError(f"Feature {col} não é numérica: {df[col].dtype}")

    if TARGET_COL not in df.columns:
        raise ValueError(f"Coluna target '{TARGET_COL}' ausente")

    # --- Valores ausentes ---
    missing = df[FEATURE_COLS + [TARGET_COL]].isnull().sum()
    total_missing = missing.sum()
    if total_missing > 0:
        LOG.warning(f"  ⚠ {total_missing} valores ausentes encontrados:")
        LOG.warning(f"  {missing[missing > 0].to_dict()}")
    else:
        LOG.info("  Sem valores ausentes nas features e target.")

    # --- Duplicatas ---
    n_dup = df[FEATURE_COLS].duplicated().sum()
    LOG.info(f"  Duplicatas (baseado em features): {n_dup}")
    if n_dup > 0:
        LOG.warning(f"  ⚠ {n_dup} linhas duplicadas nas features — mantidas para análise.")

    # --- Distribuição de classes ---
    dist = class_distribution(df[TARGET_COL], "original")
    LOG.info(f"  Distribuição de classes:\n{dist.to_string()}")
    save_table(dist, "class_distribution_original.csv")

    # --- Resumo geral ---
    summary = pd.DataFrame({
        "n_samples": [df.shape[0]],
        "n_features": [len(FEATURE_COLS)],
        "n_classes": [df[TARGET_COL].nunique()],
        "missing_total": [total_missing],
        "duplicates_features": [n_dup],
    })
    save_table(summary, "data_summary.csv", index=False)

    return df


# =============================================================================
# Separação features / target
# =============================================================================
def extract_Xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Extrai matriz de features (A00-A63) e vetor target (label)."""
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    return X, y


# =============================================================================
# Split estratificado
# =============================================================================
@timed
def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    df_full: pd.DataFrame = None,
) -> Dict:
    """
    Realiza split estratificado treino/teste.

    Retorna dict com:
        X_train, X_test, y_train, y_test,
        idx_train, idx_test (system:index, se disponível),
        cv (StratifiedKFold para tuning)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    LOG.info(f"  Treino: {X_train.shape[0]} amostras")
    LOG.info(f"  Teste:  {X_test.shape[0]} amostras")

    # Verificar estratificação
    for label in sorted(y.unique()):
        pct_train = (y_train == label).mean() * 100
        pct_test = (y_test == label).mean() * 100
        LOG.info(f"  Classe {label}: treino={pct_train:.1f}%  teste={pct_test:.1f}%")

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    result = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "cv": cv,
    }

    # Preservar system:index para rastreabilidade
    if df_full is not None and INDEX_COL in df_full.columns:
        result["idx_train"] = df_full.loc[X_train.index, INDEX_COL]
        result["idx_test"] = df_full.loc[X_test.index, INDEX_COL]

    # Salvar distribuição de classes no split
    dist_train = class_distribution(y_train, "train")
    dist_test = class_distribution(y_test, "test")
    dist_all = dist_train.join(dist_test)
    save_table(dist_all, "class_distribution_split.csv")

    return result
