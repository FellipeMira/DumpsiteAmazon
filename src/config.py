"""
config.py — Constantes globais do pipeline de classificação de lixões.

Todas as decisões de configuração ficam centralizadas aqui para
garantir reprodutibilidade e facilitar ajustes.
"""

import os
from pathlib import Path

# =============================================================================
# Reprodutibilidade
# =============================================================================
RANDOM_STATE = 42

# =============================================================================
# Caminhos
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"
TABLES_DIR = OUTPUT_DIR / "tables"
REPORTS_DIR = OUTPUT_DIR / "reports"

RAW_CSV = DATA_DIR / "training_samples_ampliado_old.csv"

# =============================================================================
# Colunas
# =============================================================================
FEATURE_COLS = [f"A{i:02d}" for i in range(64)]   # A00 … A63
TARGET_COL = "label"
DROP_COLS = ["system:index", ".geo"]               # não usar como preditoras
INDEX_COL = "system:index"                         # manter como referência

# =============================================================================
# Classe prioritária
# =============================================================================
PRIORITY_CLASS = 0   # lixões

# =============================================================================
# Split
# =============================================================================
TEST_SIZE = 0.20
N_SPLITS = 5        # folds para validação cruzada estratificada

# =============================================================================
# Detecção de ruído
# =============================================================================
NOISE_CONSERVATIVE_VOTES = 3   # mín. de métodos para remoção conservadora
NOISE_AGGRESSIVE_VOTES = 2     # mín. de métodos para remoção agressiva
NOISE_CLASS0_PROTECT_VOTES = 4 # mín. de métodos para remover classe 0 (agressiva)

# =============================================================================
# Feature selection
# =============================================================================
VARIANCE_THRESHOLD = 0.01
CORRELATION_THRESHOLD = 0.95
VIF_THRESHOLD = 10.0
MINIMAL_FEATURE_COUNT = 10     # top-K para conjunto minimal

# =============================================================================
# Optuna
# =============================================================================
OPTUNA_SVM_TRIALS = 50
OPTUNA_RF_TRIALS = 80
OPTUNA_XGB_TRIALS = 80
OPTUNA_CV_FOLDS = 5
OPTUNA_SCORING = "f1_macro"

# =============================================================================
# Criação automática de diretórios
# =============================================================================
def ensure_dirs():
    """Garante que todos os diretórios de saída existem."""
    for d in [OUTPUT_DIR, PLOTS_DIR, TABLES_DIR, REPORTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
