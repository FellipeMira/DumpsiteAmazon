"""
evaluation.py — Avaliação abrangente com foco na classe 0 (lixões).

Métricas geradas:
  - Multiclasse: accuracy, balanced accuracy, macro/weighted F1, classification report
  - Classe 0: precision, recall, F1, support
  - Binário auxiliar (0 vs. resto): precision, recall, F1, AUC-ROC, AUC-PR
  - Matrizes de confusão (absoluta e normalizada)
  - PR curve e ROC curve para classe 0
  - Threshold analysis para classe 0
  - Tabela comparativa final entre modelos
"""

from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve,
    auc,
    average_precision_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from src.config import PRIORITY_CLASS, FEATURE_COLS
from src.utils import LOG, timed, save_table, save_plot, save_report


# =============================================================================
# Métricas para um modelo
# =============================================================================
def compute_metrics(
    model, X_test: pd.DataFrame, y_test: pd.Series,
    model_name: str, feature_set: str, dataset: str,
    features: list,
) -> Dict:
    """
    Calcula todas as métricas de avaliação para um modelo.
    Retorna dict com métricas escalares e objetos para gráficos.
    """
    X_eval = X_test[features]
    y_pred = model.predict(X_eval)

    # Probabilidades, se disponíveis
    has_proba = hasattr(model, "predict_proba")
    y_proba = model.predict_proba(X_eval) if has_proba else None

    classes = np.sort(np.unique(y_test))

    # -------------------------------------------------------------------------
    # Multiclasse
    # -------------------------------------------------------------------------
    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    f1_mac = f1_score(y_test, y_pred, average="macro")
    f1_wt = f1_score(y_test, y_pred, average="weighted")
    prec_mac = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_mac = recall_score(y_test, y_pred, average="macro", zero_division=0)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    # -------------------------------------------------------------------------
    # Classe 0 específico
    # -------------------------------------------------------------------------
    cls0_prec = precision_score(
        y_test, y_pred, labels=[PRIORITY_CLASS], average="micro", zero_division=0
    )
    cls0_rec = recall_score(
        y_test, y_pred, labels=[PRIORITY_CLASS], average="micro", zero_division=0
    )
    cls0_f1 = f1_score(
        y_test, y_pred, labels=[PRIORITY_CLASS], average="micro", zero_division=0
    )
    cls0_support = (y_test == PRIORITY_CLASS).sum()

    # -------------------------------------------------------------------------
    # Binário auxiliar: classe 0 vs. resto
    # -------------------------------------------------------------------------
    y_bin_true = (y_test == PRIORITY_CLASS).astype(int)
    y_bin_pred = (y_pred == PRIORITY_CLASS).astype(int)

    bin_prec = precision_score(y_bin_true, y_bin_pred, zero_division=0)
    bin_rec = recall_score(y_bin_true, y_bin_pred, zero_division=0)
    bin_f1 = f1_score(y_bin_true, y_bin_pred, zero_division=0)

    # AUC-ROC e AUC-PR para classe 0
    auc_roc_cls0 = np.nan
    auc_pr_cls0 = np.nan
    proba_cls0 = None

    if has_proba and y_proba is not None:
        # Encontrar índice da classe 0 nas probabilidades
        model_classes = model.classes_ if hasattr(model, "classes_") else classes
        if hasattr(model, "named_steps"):
            # Pipeline (SVM)
            model_classes = model.named_steps[list(model.named_steps.keys())[-1]].classes_

        if PRIORITY_CLASS in model_classes:
            cls0_idx = list(model_classes).index(PRIORITY_CLASS)
            proba_cls0 = y_proba[:, cls0_idx]

            try:
                auc_roc_cls0 = roc_auc_score(y_bin_true, proba_cls0)
            except Exception:
                pass
            try:
                auc_pr_cls0 = average_precision_score(y_bin_true, proba_cls0)
            except Exception:
                pass

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    metrics = {
        "model": model_name,
        "dataset": dataset,
        "feature_set": feature_set,
        "n_features": len(features),
        # Multiclasse
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "f1_macro": round(f1_mac, 4),
        "f1_weighted": round(f1_wt, 4),
        "precision_macro": round(prec_mac, 4),
        "recall_macro": round(rec_mac, 4),
        # Classe 0
        "class0_precision": round(cls0_prec, 4),
        "class0_recall": round(cls0_rec, 4),
        "class0_f1": round(cls0_f1, 4),
        "class0_support": cls0_support,
        # Binário auxiliar
        "binary_precision": round(bin_prec, 4),
        "binary_recall": round(bin_rec, 4),
        "binary_f1": round(bin_f1, 4),
        "auc_roc_class0": round(auc_roc_cls0, 4) if not np.isnan(auc_roc_cls0) else np.nan,
        "auc_pr_class0": round(auc_pr_cls0, 4) if not np.isnan(auc_pr_cls0) else np.nan,
        # Objetos para gráficos (não salvar na tabela)
        "_cm": cm,
        "_classes": classes,
        "_y_test": y_test,
        "_y_pred": y_pred,
        "_proba_cls0": proba_cls0,
        "_y_bin_true": y_bin_true,
        "_report": report,
    }
    return metrics


# =============================================================================
# Threshold analysis para classe 0
# =============================================================================
def threshold_analysis(
    y_bin_true: np.ndarray, proba_cls0: np.ndarray
) -> pd.DataFrame:
    """
    Varia threshold de 0.05 a 0.95 e calcula precision/recall/F1 da classe 0.
    """
    if proba_cls0 is None:
        return pd.DataFrame()

    rows = []
    for thresh in np.arange(0.05, 0.96, 0.05):
        y_pred_bin = (proba_cls0 >= thresh).astype(int)
        p = precision_score(y_bin_true, y_pred_bin, zero_division=0)
        r = recall_score(y_bin_true, y_pred_bin, zero_division=0)
        f = f1_score(y_bin_true, y_pred_bin, zero_division=0)
        rows.append({
            "threshold": round(thresh, 2),
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f, 4),
        })
    return pd.DataFrame(rows)


# =============================================================================
# Gráficos
# =============================================================================
def plot_confusion_matrix(metrics: Dict, suffix: str = ""):
    """Plota e salva matriz de confusão."""
    cm = metrics["_cm"]
    classes = metrics["_classes"]
    name = f"{metrics['model']}_{metrics['feature_set']}"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Absoluta
    disp1 = ConfusionMatrixDisplay(cm, display_labels=classes)
    disp1.plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title(f"{name} — Absoluta")

    # Normalizada
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)
    disp2 = ConfusionMatrixDisplay(cm_norm, display_labels=classes)
    disp2.plot(ax=axes[1], cmap="Blues", colorbar=False, values_format=".2f")
    axes[1].set_title(f"{name} — Normalizada")

    fig.suptitle(f"Matriz de Confusão: {name}", fontsize=12)
    fig.tight_layout()
    save_plot(fig, f"cm_{name}{suffix}.png")


def plot_pr_roc_curves(all_metrics: List[Dict], suffix: str = ""):
    """PR curve e ROC curve para classe 0, sobrepostas para todos os modelos."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- PR Curve ---
    ax_pr = axes[0]
    for m in all_metrics:
        if m["_proba_cls0"] is not None:
            prec_vals, rec_vals, _ = precision_recall_curve(
                m["_y_bin_true"], m["_proba_cls0"]
            )
            ap = m.get("auc_pr_class0", np.nan)
            label = f"{m['model']}_{m['feature_set']} (AP={ap:.3f})"
            ax_pr.plot(rec_vals, prec_vals, label=label)

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("PR Curve — Classe 0 (lixões)")
    ax_pr.legend(fontsize=7, loc="lower left")
    ax_pr.grid(True, alpha=0.3)
    ax_pr.set_xlim([0, 1])
    ax_pr.set_ylim([0, 1])

    # --- ROC Curve ---
    ax_roc = axes[1]
    for m in all_metrics:
        if m["_proba_cls0"] is not None:
            fpr, tpr, _ = roc_curve(m["_y_bin_true"], m["_proba_cls0"])
            auc_val = m.get("auc_roc_class0", np.nan)
            label = f"{m['model']}_{m['feature_set']} (AUC={auc_val:.3f})"
            ax_roc.plot(fpr, tpr, label=label)

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve — Classe 0 (lixões)")
    ax_roc.legend(fontsize=7, loc="lower right")
    ax_roc.grid(True, alpha=0.3)

    fig.tight_layout()
    save_plot(fig, f"pr_roc_class0{suffix}.png")


def plot_threshold_analysis(all_metrics: List[Dict], suffix: str = ""):
    """Gráfico de threshold analysis para classe 0."""
    fig, axes = plt.subplots(1, len(all_metrics), figsize=(5 * len(all_metrics), 4),
                              squeeze=False)

    for idx, m in enumerate(all_metrics):
        ax = axes[0][idx]
        if m["_proba_cls0"] is not None:
            ta = threshold_analysis(m["_y_bin_true"], m["_proba_cls0"])
            if not ta.empty:
                ax.plot(ta["threshold"], ta["precision"], "b-o", label="Precision", markersize=3)
                ax.plot(ta["threshold"], ta["recall"], "r-s", label="Recall", markersize=3)
                ax.plot(ta["threshold"], ta["f1"], "g-^", label="F1", markersize=3)
                # Marcar threshold ótimo (max F1)
                best_idx = ta["f1"].idxmax()
                best_thresh = ta.loc[best_idx, "threshold"]
                ax.axvline(best_thresh, color="gray", linestyle="--", alpha=0.5,
                          label=f"Melhor F1 @ {best_thresh:.2f}")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Score")
        ax.set_title(f"{m['model']}_{m['feature_set']}", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Threshold Analysis — Classe 0", fontsize=12)
    fig.tight_layout()
    save_plot(fig, f"threshold_analysis{suffix}.png")


def plot_model_comparison(comparison_df: pd.DataFrame, suffix: str = ""):
    """Barplot comparativo de métricas-chave por modelo."""
    metrics_to_plot = [
        "class0_f1", "class0_precision", "class0_recall",
        "f1_macro", "balanced_accuracy", "auc_roc_class0",
    ]
    available = [m for m in metrics_to_plot if m in comparison_df.columns]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    comparison_df["config"] = (
        comparison_df["model"] + "\n" + comparison_df["feature_set"]
    )

    for ax, metric in zip(axes.flat, available):
        data = comparison_df[["config", metric]].dropna()
        colors = plt.cm.Set2(np.linspace(0, 1, len(data)))
        bars = ax.barh(data["config"], data[metric], color=colors)
        ax.set_xlabel(metric)
        ax.set_xlim(0, 1)
        ax.grid(True, alpha=0.3, axis="x")
        # Valor na barra
        for bar, val in zip(bars, data[metric]):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center", fontsize=7)

    # Desligar eixos extras
    for ax in axes.flat[len(available):]:
        ax.set_visible(False)

    fig.suptitle("Comparação de modelos — Métricas chave", fontsize=13)
    fig.tight_layout()
    save_plot(fig, f"model_comparison{suffix}.png")


# =============================================================================
# Pipeline completo de avaliação
# =============================================================================
@timed
def evaluate_all_models(
    trained_models: List[Dict],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    suffix: str = "",
) -> pd.DataFrame:
    """
    Avalia todos os modelos treinados no conjunto de teste.
    Gera tabelas, gráficos e relatório.
    Retorna DataFrame comparativo.
    """
    all_metrics = []

    for tm in trained_models:
        LOG.info(f"  Avaliando: {tm['name']} | {tm['feature_set']} | {tm['dataset']}")
        metrics = compute_metrics(
            model=tm["model"],
            X_test=X_test,
            y_test=y_test,
            model_name=tm["name"],
            feature_set=tm["feature_set"],
            dataset=tm["dataset"],
            features=tm["features"],
        )
        all_metrics.append(metrics)

        # CM individual
        plot_confusion_matrix(metrics, suffix=suffix)

    # --- Tabela comparativa ---
    exclude_keys = [k for k in all_metrics[0] if k.startswith("_")]
    comparison_rows = [
        {k: v for k, v in m.items() if k not in exclude_keys}
        for m in all_metrics
    ]
    comparison_df = pd.DataFrame(comparison_rows)
    save_table(comparison_df, f"model_comparison{suffix}.csv", index=False)

    # --- Gráficos sobrepostos ---
    plot_pr_roc_curves(all_metrics, suffix=suffix)
    plot_threshold_analysis(all_metrics, suffix=suffix)
    plot_model_comparison(comparison_df, suffix=suffix)

    # --- Threshold ótimo por modelo ---
    thresh_rows = []
    for m in all_metrics:
        if m["_proba_cls0"] is not None:
            ta = threshold_analysis(m["_y_bin_true"], m["_proba_cls0"])
            if not ta.empty:
                best_idx = ta["f1"].idxmax()
                thresh_rows.append({
                    "model": m["model"],
                    "feature_set": m["feature_set"],
                    "best_threshold": ta.loc[best_idx, "threshold"],
                    "best_f1": ta.loc[best_idx, "f1"],
                    "precision_at_best": ta.loc[best_idx, "precision"],
                    "recall_at_best": ta.loc[best_idx, "recall"],
                })
    if thresh_rows:
        save_table(pd.DataFrame(thresh_rows), f"best_thresholds{suffix}.csv", index=False)

    LOG.info(f"\n{'='*60}")
    LOG.info("TABELA COMPARATIVA FINAL:")
    LOG.info(f"{'='*60}")
    LOG.info(f"\n{comparison_df.to_string(index=False)}")

    return comparison_df


# =============================================================================
# Relatório textual
# =============================================================================
def generate_report(
    comparison_df: pd.DataFrame,
    noise_summary: pd.DataFrame,
    feature_ranking: pd.DataFrame,
    feature_sets: Dict,
) -> str:
    """Gera relatório textual interpretativo."""
    lines = []
    lines.append("=" * 72)
    lines.append("RELATÓRIO FINAL — CLASSIFICAÇÃO DE LIXÕES (classe 0)")
    lines.append("Pipeline de classificação supervisionada com embeddings AlphaEarth")
    lines.append("=" * 72)
    lines.append("")

    # --- 1. Dados ---
    lines.append("1. DADOS")
    lines.append("-" * 40)
    lines.append(f"   Features: A00–A63 (64 embeddings AlphaEarth)")
    lines.append(f"   Classes: 7 (0=lixões, 1-6=outros usos)")
    lines.append("")

    # --- 2. Limpeza ---
    lines.append("2. LIMPEZA DE AMOSTRAS RUIDOSAS")
    lines.append("-" * 40)
    if noise_summary is not None:
        lines.append(noise_summary.to_string())
    lines.append("")

    # --- 3. Features ---
    lines.append("3. SELEÇÃO DE FEATURES")
    lines.append("-" * 40)
    for fs_name, fs_cols in feature_sets.items():
        lines.append(f"   {fs_name}: {len(fs_cols)} features")
    if feature_ranking is not None and len(feature_ranking) > 0:
        top10 = feature_ranking.head(10)
        if "feature" in top10.columns:
            lines.append(f"   Top-10: {top10['feature'].tolist()}")
        elif top10.index.name == "feature":
            lines.append(f"   Top-10: {top10.index.tolist()}")
    lines.append("")

    # --- 4. Resultados ---
    lines.append("4. RESULTADOS")
    lines.append("-" * 40)

    # Melhor modelo por F1 classe 0
    if "class0_f1" in comparison_df.columns:
        best_idx = comparison_df["class0_f1"].idxmax()
        best = comparison_df.loc[best_idx]
        lines.append(f"   MELHOR MODELO (F1 classe 0): {best['model']} "
                     f"({best['feature_set']})")
        lines.append(f"     F1 classe 0:      {best['class0_f1']:.4f}")
        lines.append(f"     Precision cls 0:  {best['class0_precision']:.4f}")
        lines.append(f"     Recall cls 0:     {best['class0_recall']:.4f}")
        lines.append(f"     F1 macro:         {best['f1_macro']:.4f}")
        lines.append(f"     Balanced Acc:     {best['balanced_accuracy']:.4f}")
        if not pd.isna(best.get("auc_roc_class0", np.nan)):
            lines.append(f"     AUC-ROC cls 0:   {best['auc_roc_class0']:.4f}")
        lines.append("")

    # Tabela resumo
    lines.append("   TABELA COMPARATIVA COMPLETA:")
    cols_display = [
        "model", "feature_set", "class0_f1", "class0_precision",
        "class0_recall", "f1_macro", "balanced_accuracy",
    ]
    avail_cols = [c for c in cols_display if c in comparison_df.columns]
    lines.append(comparison_df[avail_cols].to_string(index=False))
    lines.append("")

    # --- 5. Limitações ---
    lines.append("5. LIMITAÇÕES E CUIDADOS")
    lines.append("-" * 40)
    lines.append("   - Embeddings AlphaEarth capturam padrões espectrais/espaciais,")
    lines.append("     mas podem não distinguir lixões de outras áreas degradadas")
    lines.append("   - A limpeza de amostras é conservadora para não perder")
    lines.append("     exemplos raros de lixões")
    lines.append("   - Threshold padrão (argmax) pode não ser ótimo;")
    lines.append("     consultar análise de threshold para decisão operacional")
    lines.append("   - Validação final deve ser feita com dados independentes")
    lines.append("     (e.g., imagens de alta resolução)")
    lines.append("")

    # --- 6. Próximos passos ---
    lines.append("6. PRÓXIMOS PASSOS")
    lines.append("-" * 40)
    lines.append("   - Validar modelo em área geográfica diferente (generalização)")
    lines.append("   - Incorporar variáveis temporais (multi-temporal composites)")
    lines.append("   - Testar ensemble dos 3 modelos (stacking)")
    lines.append("   - Calibrar probabilidades (Platt / isotonic)")
    lines.append("   - Deploy no Google Earth Engine para predição wall-to-wall")
    lines.append("")
    lines.append("=" * 72)

    report_text = "\n".join(lines)
    save_report(report_text, "relatorio_final.txt")
    return report_text
