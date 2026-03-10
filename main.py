#!/usr/bin/env python3
"""
main.py — Orquestrador do pipeline de classificação de lixões.

Executa sequencialmente:
  1. Leitura e validação dos dados
  2. Detecção e remoção de amostras ruidosas
  3. Seleção e ranking de features
  4. Treino e tuning de modelos (SVM, RF, XGBoost)
  5. Avaliação abrangente com foco na classe 0
  6. Geração de relatório final

Uso:
    cd /home/mira/Desktop/LIXOES_2026
    python main.py
"""

import sys
import time
import traceback
from pathlib import Path

# Garantir que o diretório do projeto está no path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ensure_dirs,
    FEATURE_COLS,
    TARGET_COL,
    RANDOM_STATE,
)
from src.utils import LOG, save_report
from src.data_loader import load_and_validate, extract_Xy, split_data
from src.noise_detection import detect_noisy_samples
from src.feature_selection import select_features
from src.modeling import train_all_models
from src.evaluation import evaluate_all_models, generate_report


def main():
    t_start = time.perf_counter()
    LOG.info("=" * 72)
    LOG.info("PIPELINE DE CLASSIFICAÇÃO DE LIXÕES — INÍCIO")
    LOG.info("Embeddings AlphaEarth | Classe prioritária: 0 (lixões)")
    LOG.info("=" * 72)

    # Criar diretórios de saída
    ensure_dirs()

    # =========================================================================
    # PARTE 1 — Leitura e validação
    # =========================================================================
    LOG.info("\n" + "=" * 60)
    LOG.info("PARTE 1 — LEITURA E VALIDAÇÃO DOS DADOS")
    LOG.info("=" * 60)

    df_raw = load_and_validate()

    # =========================================================================
    # PARTE 2 — Detecção de amostras ruidosas
    # =========================================================================
    LOG.info("\n" + "=" * 60)
    LOG.info("PARTE 2 — DETECÇÃO DE AMOSTRAS RUIDOSAS")
    LOG.info("=" * 60)

    try:
        noise_result = detect_noisy_samples(df_raw)
        # Usar versão conservadora como padrão
        df_clean = noise_result["df_conservative"]
        noise_summary = noise_result["summary"]
        LOG.info(f"  Dataset limpo (conservador): {len(df_clean)} amostras")
    except Exception as e:
        LOG.error(f"  Erro na detecção de ruído: {e}")
        LOG.error(traceback.format_exc())
        LOG.warning("  Prosseguindo com dataset original.")
        df_clean = df_raw.copy()
        noise_result = None
        noise_summary = None

    # =========================================================================
    # PARTE 3 — Split estratificado (sobre dados limpos)
    # =========================================================================
    LOG.info("\n" + "=" * 60)
    LOG.info("PARTE 3 — SPLIT ESTRATIFICADO")
    LOG.info("=" * 60)

    X_clean, y_clean = extract_Xy(df_clean)
    split = split_data(X_clean, y_clean, df_clean)

    X_train = split["X_train"]
    X_test = split["X_test"]
    y_train = split["y_train"]
    y_test = split["y_test"]

    # =========================================================================
    # PARTE 4 — Seleção de features
    # =========================================================================
    LOG.info("\n" + "=" * 60)
    LOG.info("PARTE 4 — SELEÇÃO E RANKING DE FEATURES")
    LOG.info("=" * 60)

    try:
        fs_result = select_features(X_train, y_train, X_test, y_test)
        feature_sets = {
            "full": fs_result["full"],
            "selected": fs_result["selected"],
            "minimal": fs_result["minimal"],
        }
        feature_ranking = fs_result["ranking_df"]
    except Exception as e:
        LOG.error(f"  Erro na seleção de features: {e}")
        LOG.error(traceback.format_exc())
        LOG.warning("  Prosseguindo apenas com todas as features.")
        feature_sets = {"full": FEATURE_COLS}
        feature_ranking = None

    # =========================================================================
    # PARTE 5 — Modelagem (dataset conservador, 3 conjuntos de features)
    # =========================================================================
    LOG.info("\n" + "=" * 60)
    LOG.info("PARTE 5 — MODELAGEM (TREINO + TUNING COM OPTUNA)")
    LOG.info("=" * 60)

    trained_models = train_all_models(
        X_train, y_train,
        feature_sets=feature_sets,
        dataset_label="conservative",
    )

    # --- Modelos de controle: dataset original + selected features ---
    if noise_result is not None and "selected" in feature_sets:
        LOG.info("\n  --- Controle: dataset original + selected features ---")
        X_orig, y_orig = extract_Xy(noise_result["df_original"])
        split_orig = split_data(X_orig, y_orig, noise_result["df_original"])

        control_models_orig = train_all_models(
            split_orig["X_train"], split_orig["y_train"],
            feature_sets={"selected": feature_sets["selected"]},
            dataset_label="original",
        )
        trained_models.extend(control_models_orig)

        # Também precisamos avaliar no teste correspondente
        # Guardamos referência
        split_orig["_label"] = "original"
    else:
        split_orig = None

    # --- Controle: dataset agressivo + selected features ---
    if noise_result is not None and "selected" in feature_sets:
        LOG.info("\n  --- Controle: dataset agressivo + selected features ---")
        X_aggr, y_aggr = extract_Xy(noise_result["df_aggressive"])
        split_aggr = split_data(X_aggr, y_aggr, noise_result["df_aggressive"])

        control_models_aggr = train_all_models(
            split_aggr["X_train"], split_aggr["y_train"],
            feature_sets={"selected": feature_sets["selected"]},
            dataset_label="aggressive",
        )
        trained_models.extend(control_models_aggr)
        split_aggr["_label"] = "aggressive"
    else:
        split_aggr = None

    # =========================================================================
    # PARTE 6 — Avaliação
    # =========================================================================
    LOG.info("\n" + "=" * 60)
    LOG.info("PARTE 6 — AVALIAÇÃO COM FOCO NA CLASSE 0")
    LOG.info("=" * 60)

    # Separar modelos por dataset para avaliar no teste correto
    models_conservative = [m for m in trained_models if m["dataset"] == "conservative"]
    models_original = [m for m in trained_models if m["dataset"] == "original"]
    models_aggressive = [m for m in trained_models if m["dataset"] == "aggressive"]

    all_comparisons = []

    # Avaliar modelos conservadores no teste conservador
    if models_conservative:
        comp_cons = evaluate_all_models(
            models_conservative, X_test, y_test, suffix="_conservative"
        )
        all_comparisons.append(comp_cons)

    # Avaliar modelos originais no teste original
    if models_original and split_orig:
        comp_orig = evaluate_all_models(
            models_original,
            split_orig["X_test"], split_orig["y_test"],
            suffix="_original",
        )
        all_comparisons.append(comp_orig)

    # Avaliar modelos agressivos no teste agressivo
    if models_aggressive and split_aggr:
        comp_aggr = evaluate_all_models(
            models_aggressive,
            split_aggr["X_test"], split_aggr["y_test"],
            suffix="_aggressive",
        )
        all_comparisons.append(comp_aggr)

    # Tabela comparativa consolidada
    if all_comparisons:
        comparison_all = pd.concat(all_comparisons, ignore_index=True)
        from src.utils import save_table
        save_table(comparison_all, "model_comparison_ALL.csv", index=False)
    else:
        comparison_all = pd.DataFrame()

    # =========================================================================
    # PARTE 7 — Relatório final
    # =========================================================================
    LOG.info("\n" + "=" * 60)
    LOG.info("PARTE 7 — RELATÓRIO FINAL")
    LOG.info("=" * 60)

    report = generate_report(
        comparison_df=comparison_all,
        noise_summary=noise_summary,
        feature_ranking=feature_ranking,
        feature_sets=feature_sets,
    )
    LOG.info(f"\n{report}")

    # =========================================================================
    # Resumo no console
    # =========================================================================
    elapsed = time.perf_counter() - t_start

    LOG.info("\n" + "=" * 72)
    LOG.info("PIPELINE CONCLUÍDO")
    LOG.info(f"Tempo total: {elapsed / 60:.1f} minutos")
    LOG.info("=" * 72)

    if not comparison_all.empty and "class0_f1" in comparison_all.columns:
        best_idx = comparison_all["class0_f1"].idxmax()
        best = comparison_all.loc[best_idx]
        LOG.info(f"   Melhor modelo:      {best['model']} ({best['feature_set']}, {best['dataset']})")
        LOG.info(f"   F1 classe 0:        {best['class0_f1']:.4f}")
        LOG.info(f"   Recall classe 0:    {best['class0_recall']:.4f}")
        LOG.info(f"   Precision classe 0: {best['class0_precision']:.4f}")
        LOG.info(f"   F1 macro:           {best['f1_macro']:.4f}")
        LOG.info(f"   Features:           {best['n_features']}")

    LOG.info("\nArtefatos em: outputs/plots/, outputs/tables/, outputs/reports/")


# pandas import necessário para concat
import pandas as pd


if __name__ == "__main__":
    main()
