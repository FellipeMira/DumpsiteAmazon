"""
feature_selection.py — Seleção e ranking robustos de variáveis.

Métodos implementados:
  1. Variância baixa (VarianceThreshold)
  2. Correlação de Pearson par-a-par
  3. VIF (Variance Inflation Factor) iterativo
  4. Mutual Information com target
  5. Feature importance — Random Forest
  6. Feature importance — XGBoost
  7. Permutation Importance
  8. RFECV (Recursive Feature Elimination com CV)
  9. SHAP values (complementar)

Consolidação via rank médio (Borda count) com ponderação.
3 conjuntos de saída: Full, Selected (RFECV), Minimal (top-10).
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_selection import (
    VarianceThreshold,
    mutual_info_classif,
    RFECV,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import (
    FEATURE_COLS,
    TARGET_COL,
    RANDOM_STATE,
    VARIANCE_THRESHOLD,
    CORRELATION_THRESHOLD,
    VIF_THRESHOLD,
    MINIMAL_FEATURE_COUNT,
    N_SPLITS,
)
from src.utils import LOG, timed, save_table, save_plot


# =============================================================================
# 1. Variância baixa
# =============================================================================
def _low_variance_features(X: pd.DataFrame) -> List[str]:
    """Retorna lista de features com variância abaixo do threshold."""
    LOG.info(f"  [FS 1] VarianceThreshold (threshold={VARIANCE_THRESHOLD})...")
    selector = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    selector.fit(X)
    low_var = [col for col, keep in zip(X.columns, selector.get_support()) if not keep]
    LOG.info(f"    Features com variância baixa: {low_var if low_var else 'nenhuma'}")
    return low_var


# =============================================================================
# 2. Correlação par-a-par
# =============================================================================
def _high_correlation_pairs(
    X: pd.DataFrame, y: pd.Series
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Identifica pares com |r| > threshold.
    Remove a feature com menor MI com target de cada par.
    """
    LOG.info(f"  [FS 2] Correlação par-a-par (threshold={CORRELATION_THRESHOLD})...")
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = [
        (col, row, corr.loc[row, col])
        for col in upper.columns
        for row in upper.index
        if upper.loc[row, col] > CORRELATION_THRESHOLD
    ]
    LOG.info(f"    Pares altamente correlacionados: {len(pairs)}")

    if not pairs:
        return pd.DataFrame(), []

    # MI para decidir qual remover
    mi = mutual_info_classif(X, y, random_state=RANDOM_STATE)
    mi_dict = dict(zip(X.columns, mi))

    to_remove = set()
    for col_a, col_b, r in pairs:
        # Remover a com menor MI
        victim = col_a if mi_dict.get(col_a, 0) < mi_dict.get(col_b, 0) else col_b
        to_remove.add(victim)
        LOG.info(f"    {col_a} ↔ {col_b} (r={r:.3f}) → remover {victim}")

    pairs_df = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "correlation"])
    return pairs_df, list(to_remove)


# =============================================================================
# 3. VIF iterativo
# =============================================================================
def _vif_analysis(X: pd.DataFrame, max_features: int = 40) -> Tuple[pd.DataFrame, List[str]]:
    """
    Calcula VIF. Se o dataset tem muitas features, usa subset das top-MI.
    Retorna DataFrame de VIF e lista de features com VIF > threshold.
    """
    LOG.info(f"  [FS 3] VIF (Variance Inflation Factor, threshold={VIF_THRESHOLD})...")

    # VIF é computacionalmente caro com muitas features — limitar se necessário
    cols = list(X.columns)
    if len(cols) > max_features:
        LOG.info(f"    Limitando VIF a {max_features} features para eficiência")
        cols = cols[:max_features]

    X_vif = X[cols].copy()
    # Adicionar constante não é necessário para VIF do statsmodels
    vif_data = []
    for i, col in enumerate(X_vif.columns):
        try:
            vif_val = variance_inflation_factor(X_vif.values, i)
        except Exception:
            vif_val = np.inf
        vif_data.append({"feature": col, "VIF": vif_val})

    vif_df = pd.DataFrame(vif_data).sort_values("VIF", ascending=False)
    high_vif = vif_df[vif_df["VIF"] > VIF_THRESHOLD]["feature"].tolist()
    LOG.info(f"    Features com VIF > {VIF_THRESHOLD}: {len(high_vif)}")
    return vif_df, high_vif


# =============================================================================
# 4. Mutual Information
# =============================================================================
def _mutual_information(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Calcula MI de cada feature com o target."""
    LOG.info("  [FS 4] Mutual Information com target...")
    mi = mutual_info_classif(X, y, random_state=RANDOM_STATE, n_neighbors=5)
    mi_series = pd.Series(mi, index=X.columns, name="MI").sort_values(ascending=False)
    LOG.info(f"    Top-5 MI: {mi_series.head().to_dict()}")
    return mi_series


# =============================================================================
# 5–6. Feature importance (RF / XGBoost)
# =============================================================================
def _tree_importances(
    X: pd.DataFrame, y: pd.Series
) -> Tuple[pd.Series, pd.Series]:
    """Retorna importances de RF e XGBoost."""
    LOG.info("  [FS 5-6] Feature importance (RF + XGBoost)...")

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=20, random_state=RANDOM_STATE,
        n_jobs=-1, class_weight="balanced",
    )
    rf.fit(X, y)
    rf_imp = pd.Series(rf.feature_importances_, index=X.columns, name="RF_importance")

    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        random_state=RANDOM_STATE, n_jobs=-1,
        eval_metric="mlogloss",
    )
    xgb.fit(X, y)
    xgb_imp = pd.Series(xgb.feature_importances_, index=X.columns, name="XGB_importance")

    LOG.info(f"    RF  top-5: {rf_imp.sort_values(ascending=False).head().to_dict()}")
    LOG.info(f"    XGB top-5: {xgb_imp.sort_values(ascending=False).head().to_dict()}")
    return rf_imp, xgb_imp, rf


# =============================================================================
# 7. Permutation Importance
# =============================================================================
def _permutation_imp(
    rf, X_test: pd.DataFrame, y_test: pd.Series
) -> pd.Series:
    """Permutation importance usando RF treinado no conjunto de teste."""
    LOG.info("  [FS 7] Permutation Importance (RF, 10 repetições)...")
    result = permutation_importance(
        rf, X_test, y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="f1_macro",
        n_jobs=-1,
    )
    perm_imp = pd.Series(
        result.importances_mean, index=X_test.columns, name="perm_importance"
    )
    LOG.info(f"    Top-5: {perm_imp.sort_values(ascending=False).head().to_dict()}")
    return perm_imp


# =============================================================================
# 8. RFECV
# =============================================================================
def _rfecv_selection(X: pd.DataFrame, y: pd.Series) -> Tuple[List[str], int]:
    """
    RFECV com RF, scoring=f1_macro, StratifiedKFold(5).
    Retorna features selecionadas e número ótimo.
    """
    LOG.info("  [FS 8] RFECV (Recursive Feature Elimination com CV)...")
    from sklearn.model_selection import StratifiedKFold

    rf_est = RandomForestClassifier(
        n_estimators=200, max_depth=15, random_state=RANDOM_STATE,
        n_jobs=-1, class_weight="balanced",
    )
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    rfecv = RFECV(
        estimator=rf_est,
        step=1,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        min_features_to_select=5,
    )
    rfecv.fit(X, y)

    selected = list(X.columns[rfecv.support_])
    n_optimal = rfecv.n_features_
    LOG.info(f"    Número ótimo de features: {n_optimal}")
    LOG.info(f"    Features selecionadas: {selected}")

    # Plot RFECV
    fig, ax = plt.subplots(figsize=(10, 5))
    n_features_range = range(rfecv.min_features_to_select, len(X.columns) + 1)
    cv_results = rfecv.cv_results_
    ax.plot(n_features_range, cv_results["mean_test_score"], marker="o", markersize=3)
    ax.fill_between(
        n_features_range,
        cv_results["mean_test_score"] - cv_results["std_test_score"],
        cv_results["mean_test_score"] + cv_results["std_test_score"],
        alpha=0.2,
    )
    ax.axvline(n_optimal, color="red", linestyle="--", label=f"Ótimo: {n_optimal}")
    ax.set_xlabel("Número de features")
    ax.set_ylabel("F1 macro (CV)")
    ax.set_title("RFECV — Número ótimo de features")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_plot(fig, "rfecv_curve.png")

    return selected, n_optimal


# =============================================================================
# 9. SHAP
# =============================================================================
def _shap_analysis(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame,
) -> pd.Series:
    """
    SHAP com TreeExplainer sobre RF.
    Retorna média absoluta SHAP por feature.
    """
    LOG.info("  [FS 9] SHAP values (TreeExplainer)...")
    try:
        import shap

        rf = RandomForestClassifier(
            n_estimators=200, max_depth=15, random_state=RANDOM_STATE,
            n_jobs=-1, class_weight="balanced",
        )
        rf.fit(X_train, y_train)

        explainer = shap.TreeExplainer(rf)
        # Usar subconjunto do teste para eficiência
        X_sample = X_test.iloc[:min(500, len(X_test))]
        shap_values = explainer.shap_values(X_sample)

        # shap_values é lista de arrays (um por classe)
        # Queremos importância geral: média dos |SHAP| sobre todas as classes
        if isinstance(shap_values, list):
            mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
        else:
            mean_abs = np.abs(shap_values).mean(axis=0)

        shap_imp = pd.Series(mean_abs, index=X_train.columns, name="SHAP_importance")

        # Summary plot
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            shap_values, X_sample,
            feature_names=list(X_train.columns),
            show=False, max_display=20,
        )
        fig_current = plt.gcf()
        save_plot(fig_current, "shap_summary.png")

        # Bar plot
        fig2, ax2 = plt.subplots(figsize=(10, 8))
        top_idx = shap_imp.sort_values(ascending=False).head(20).index
        shap_imp[top_idx].sort_values().plot(kind="barh", ax=ax2)
        ax2.set_xlabel("Mean |SHAP|")
        ax2.set_title("SHAP Feature Importance (Top 20)")
        ax2.grid(True, alpha=0.3)
        save_plot(fig2, "shap_barplot.png")

        LOG.info(f"    Top-5 SHAP: {shap_imp.sort_values(ascending=False).head().to_dict()}")
        return shap_imp

    except ImportError:
        LOG.warning("  ⚠ shap não disponível — análise SHAP desativada.")
        return pd.Series(dtype=float, name="SHAP_importance")
    except Exception as e:
        LOG.warning(f"  ⚠ Erro no SHAP: {e}")
        return pd.Series(dtype=float, name="SHAP_importance")


# =============================================================================
# Consolidação via Borda Count
# =============================================================================
def _consolidate_rankings(ranking_df: pd.DataFrame, rfecv_selected: List[str]) -> pd.DataFrame:
    """
    Consolida rankings por Borda Count com ponderação:
      - RFECV e Permutation Importance: peso 2x
      - Demais: peso 1x
    """
    LOG.info("  Consolidando rankings via Borda Count ponderado...")

    rank_cols = {
        "MI_rank": 1,
        "RF_rank": 1,
        "XGB_rank": 1,
        "perm_rank": 2,
    }
    # RFECV contribui como bonus: se selecionada, rank 0; se não, rank = n_features
    n_features = len(ranking_df)
    ranking_df["RFECV_rank"] = ranking_df["feature"].apply(
        lambda f: 0 if f in rfecv_selected else n_features
    )
    rank_cols["RFECV_rank"] = 2

    # SHAP rank se disponível
    if "SHAP_rank" in ranking_df.columns and ranking_df["SHAP_rank"].notna().any():
        rank_cols["SHAP_rank"] = 1

    # Weighted Borda
    weighted_sum = sum(
        ranking_df[col] * weight for col, weight in rank_cols.items()
        if col in ranking_df.columns
    )
    total_weight = sum(
        weight for col, weight in rank_cols.items()
        if col in ranking_df.columns
    )
    ranking_df["weighted_rank"] = weighted_sum / total_weight
    ranking_df = ranking_df.sort_values("weighted_rank").reset_index(drop=True)

    return ranking_df


# =============================================================================
# Pipeline principal de seleção de features
# =============================================================================
@timed
def select_features(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> Dict:
    """
    Executa todos os métodos de seleção e retorna 3 conjuntos de features.

    Retorna dict com:
      - 'full': todas as features
      - 'selected': features selecionadas por RFECV
      - 'minimal': top-10 por ranking consolidado
      - 'ranking_df': DataFrame completo de ranking
      - 'corr_pairs': pares altamente correlacionados
      - 'low_var': features com variância baixa
      - 'high_vif': features com VIF alto
    """
    features = list(X_train.columns)

    # --- 1. Variância ---
    low_var = _low_variance_features(X_train)

    # --- 2. Correlação ---
    corr_pairs_df, corr_remove = _high_correlation_pairs(X_train, y_train)

    # --- 3. VIF ---
    vif_df, high_vif = _vif_analysis(X_train)
    save_table(vif_df.set_index("feature"), "vif_analysis.csv")

    # --- 4. Mutual Information ---
    mi = _mutual_information(X_train, y_train)

    # --- 5-6. Tree importances ---
    rf_imp, xgb_imp, rf_model = _tree_importances(X_train, y_train)

    # --- 7. Permutation Importance ---
    perm_imp = _permutation_imp(rf_model, X_test, y_test)

    # --- 8. RFECV ---
    rfecv_selected, n_optimal = _rfecv_selection(X_train, y_train)

    # --- 9. SHAP ---
    shap_imp = _shap_analysis(X_train, y_train, X_test)

    # --- Montar tabela de ranking ---
    ranking_data = []
    for feat in features:
        row = {"feature": feat}
        row["MI"] = mi.get(feat, 0)
        row["RF_imp"] = rf_imp.get(feat, 0)
        row["XGB_imp"] = xgb_imp.get(feat, 0)
        row["perm_imp"] = perm_imp.get(feat, 0)
        row["RFECV_selected"] = feat in rfecv_selected
        if len(shap_imp) > 0:
            row["SHAP_imp"] = shap_imp.get(feat, 0)
        ranking_data.append(row)

    ranking_df = pd.DataFrame(ranking_data)

    # Computar ranks (1 = melhor)
    ranking_df["MI_rank"] = ranking_df["MI"].rank(ascending=False).astype(int)
    ranking_df["RF_rank"] = ranking_df["RF_imp"].rank(ascending=False).astype(int)
    ranking_df["XGB_rank"] = ranking_df["XGB_imp"].rank(ascending=False).astype(int)
    ranking_df["perm_rank"] = ranking_df["perm_imp"].rank(ascending=False).astype(int)
    if "SHAP_imp" in ranking_df.columns:
        ranking_df["SHAP_rank"] = ranking_df["SHAP_imp"].rank(ascending=False).astype(int)

    # --- Consolidação ---
    ranking_df = _consolidate_rankings(ranking_df, rfecv_selected)

    # --- Definir 3 conjuntos ---
    full_features = features
    selected_features = rfecv_selected
    minimal_features = ranking_df.head(MINIMAL_FEATURE_COUNT)["feature"].tolist()

    # Decisão textual
    ranking_df["decision"] = "keep"
    # Marcar features fora do RFECV e com rank ruim
    for i, row in ranking_df.iterrows():
        reasons = []
        if row["feature"] in low_var:
            reasons.append("low_variance")
        if row["feature"] in corr_remove:
            reasons.append("high_correlation")
        if row["feature"] in high_vif:
            reasons.append("high_VIF")
        if not row["RFECV_selected"]:
            reasons.append("not_RFECV")
        if reasons and not row["RFECV_selected"]:
            ranking_df.at[i, "decision"] = f"remove ({', '.join(reasons)})"

    save_table(ranking_df.set_index("feature"), "feature_ranking.csv")

    LOG.info(f"  Conjuntos de features:")
    LOG.info(f"    Full:     {len(full_features)} features")
    LOG.info(f"    Selected: {len(selected_features)} features")
    LOG.info(f"    Minimal:  {len(minimal_features)} features")

    # --- Gráficos ---
    # Heatmap de correlação
    fig, ax = plt.subplots(figsize=(14, 12))
    corr_matrix = X_train.corr()
    im = ax.imshow(corr_matrix.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(features)))
    ax.set_xticklabels(features, rotation=90, fontsize=6)
    ax.set_yticklabels(features, fontsize=6)
    ax.set_title("Matriz de correlação (Pearson)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    save_plot(fig, "correlation_heatmap.png")

    # Barplot consolidado de importâncias
    fig2, axes = plt.subplots(2, 2, figsize=(14, 10))
    top20 = ranking_df.head(20)

    for ax, col, title in zip(
        axes.flat,
        ["MI", "RF_imp", "XGB_imp", "perm_imp"],
        ["Mutual Information", "RF Importance", "XGBoost Importance", "Permutation Importance"],
    ):
        data = top20.set_index("feature")[col].sort_values()
        data.plot(kind="barh", ax=ax, color="steelblue")
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)

    fig2.suptitle("Top 20 features por método", fontsize=13)
    fig2.tight_layout()
    save_plot(fig2, "feature_importances_comparison.png")

    return {
        "full": full_features,
        "selected": selected_features,
        "minimal": minimal_features,
        "ranking_df": ranking_df,
        "corr_pairs": corr_pairs_df,
        "low_var": low_var,
        "high_vif": high_vif,
    }
