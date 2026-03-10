"""
utils.py — Funções auxiliares (logging, I/O, helpers).
"""

import logging
import sys
import time
from functools import wraps
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import TABLES_DIR, PLOTS_DIR, REPORTS_DIR


# =============================================================================
# Logging
# =============================================================================
def get_logger(name: str = "lixoes", level: int = logging.INFO) -> logging.Logger:
    """Retorna logger configurado com formatação padronizada."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


LOG = get_logger()


# =============================================================================
# Decorador de timing
# =============================================================================
def timed(func):
    """Decorador que loga o tempo de execução de uma função."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        LOG.info(f"▶ Iniciando: {func.__name__}")
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        LOG.info(f"✔ Concluído: {func.__name__} ({elapsed:.1f}s)")
        return result
    return wrapper


# =============================================================================
# I/O helpers
# =============================================================================
def save_table(df: pd.DataFrame, name: str, index: bool = True):
    """Salva DataFrame como CSV em outputs/tables/."""
    path = TABLES_DIR / name
    df.to_csv(path, index=index)
    LOG.info(f"  Tabela salva: {path.name}")


def save_report(text: str, name: str):
    """Salva texto em outputs/reports/."""
    path = REPORTS_DIR / name
    path.write_text(text, encoding="utf-8")
    LOG.info(f"  Relatório salvo: {path.name}")


def save_plot(fig, name: str, dpi: int = 150):
    """Salva figura matplotlib em outputs/plots/."""
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    LOG.info(f"  Gráfico salvo: {path.name}")
    import matplotlib.pyplot as plt
    plt.close(fig)


# =============================================================================
# Helpers estatísticos
# =============================================================================
def class_distribution(y: pd.Series, label: str = "") -> pd.DataFrame:
    """Retorna tabela de distribuição de classes."""
    counts = y.value_counts().sort_index()
    pct = (counts / len(y) * 100).round(2)
    df = pd.DataFrame({"count": counts, "pct": pct})
    df.index.name = "label"
    if label:
        df.columns = [f"count_{label}", f"pct_{label}"]
    return df
