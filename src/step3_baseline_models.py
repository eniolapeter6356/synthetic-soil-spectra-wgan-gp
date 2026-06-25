"""
=============================================================================
STEP 3 v2 — Baseline Prediction Models (Colab-Optimised)
=============================================================================
Speed changes from v1:
  - CV folds: 10 -> 5
  - PLSR max components: 20 -> 15
  - RF search: 30 random combos -> 4 targeted combos
  - SVR: off by default (enable with FIT_SVR = True)
  - Estimated Colab runtime: ~3-5 min (was ~15-30 min)

Input:  data/preprocessed/ from Step 2
Output: results/step3/ baseline results + figures/step3/ diagnostic plots
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.pipeline import Pipeline
from scipy import stats as sp_stats
import time
import warnings
warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG (COLAB-OPTIMISED)
# =============================================================================

DATA_DIR = Path("data/preprocessed")

TARGET_PROPS = ["OC", "P", "K"]

# Cross-validation — reduced for speed
CV_FOLDS = 5                # Was 10
RANDOM_STATE = 42

# PLSR — reduced search range
PLSR_MAX_COMPONENTS = 15    # Was 20

# Random Forest — targeted search instead of broad random
RF_PARAM_GRID = {
    "n_estimators": [200, 500],
    "max_depth": [15, None],
    "min_samples_leaf": [5],
    "max_features": ["sqrt"],
}
RF_N_ITER = 4               # Was 30

# SVR — disabled by default for speed, enable for final thesis run
FIT_SVR = False             # Set True for complete comparison
SVR_C_RANGE = [1, 10]
SVR_GAMMA_RANGE = ["scale"]

# Output
OUT_DIR = Path("figures/step3")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("results/step3")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300


# =============================================================================
# METRICS
# =============================================================================

def compute_metrics(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    bias = np.mean(y_pred - y_true)
    std_true = np.std(y_true)
    rpd = std_true / rmse if rmse > 0 else np.inf
    iqr = np.percentile(y_true, 75) - np.percentile(y_true, 25)
    rpiq = iqr / rmse if rmse > 0 else np.inf
    return {
        "R2": round(r2, 4), "RMSE": round(rmse, 4), "Bias": round(bias, 4),
        "RPD": round(rpd, 2), "RPIQ": round(rpiq, 2), "n": len(y_true),
    }


def rpd_category(rpd):
    if rpd >= 3.0:   return "Excellent"
    elif rpd >= 2.5: return "Very good"
    elif rpd >= 2.0: return "Good"
    elif rpd >= 1.4: return "Fair"
    else:            return "Poor"


# =============================================================================
# DATA LOADING
# =============================================================================

def load_preprocessed_data(data_dir, target_props):
    print(f"Loading preprocessed data from: {data_dir}/")
    X_train = pd.read_csv(data_dir / "X_train.csv", index_col=0)
    X_test = pd.read_csv(data_dir / "X_test.csv", index_col=0)
    Y_train = pd.read_csv(data_dir / "Y_train.csv", index_col=0)
    Y_test = pd.read_csv(data_dir / "Y_test.csv", index_col=0)
    wavelengths = np.load(data_dir / "wavelengths_preprocessed.npy")

    available = [p for p in target_props if p in Y_train.columns]
    print(f"  Train: {X_train.shape[0]} samples, {X_train.shape[1]} bands")
    print(f"  Test:  {X_test.shape[0]} samples")
    print(f"  Target properties: {available}")

    return X_train, X_test, Y_train, Y_test, wavelengths, available


# =============================================================================
# MODEL FITTING
# =============================================================================

def fit_plsr(X_train, y_train, X_test, y_test, max_comp, cv_folds):
    """PLSR with CV component selection + parsimony."""
    n_max = min(max_comp, X_train.shape[1], X_train.shape[0] - 1)
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    cv_r2, cv_rmse = [], []
    for n_comp in range(1, n_max + 1):
        pls = PLSRegression(n_components=n_comp, scale=False)
        y_cv = cross_val_predict(pls, X_train, y_train, cv=kf)
        cv_r2.append(r2_score(y_train, y_cv))
        cv_rmse.append(np.sqrt(mean_squared_error(y_train, y_cv)))

    cv_r2 = np.array(cv_r2)
    cv_rmse = np.array(cv_rmse)

    # Parsimony: smallest n within 1% of best R2
    best_idx = np.argmin(cv_rmse)
    threshold = cv_r2[best_idx] - 0.01
    chosen_n = best_idx + 1
    for j in range(best_idx):
        if cv_r2[j] >= threshold:
            chosen_n = j + 1
            break

    model = PLSRegression(n_components=chosen_n, scale=False)
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train).ravel()
    y_test_pred = model.predict(X_test).ravel()
    y_cv_pred = cross_val_predict(model, X_train, y_train, cv=kf)

    return {
        "model": model,
        "n_components": chosen_n,
        "y_test_pred": y_test_pred,
        "y_cv_pred": y_cv_pred,
        "y_train_pred": y_train_pred,
        "metrics_cv": {**compute_metrics(y_train, y_cv_pred), "set": "CV"},
        "metrics_test": {**compute_metrics(y_test, y_test_pred), "set": "Test"},
        "metrics_cal": {**compute_metrics(y_train, y_train_pred), "set": "Calibration"},
        "cv_r2_curve": cv_r2,
        "cv_rmse_curve": cv_rmse,
    }


def fit_random_forest(X_train, y_train, X_test, y_test, param_grid,
                       n_iter, cv_folds):
    """RF with randomised search."""
    from sklearn.model_selection import RandomizedSearchCV

    rf = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    search = RandomizedSearchCV(
        rf, param_grid, n_iter=n_iter, cv=cv_folds,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE, n_jobs=-1, verbose=0
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    y_cv_pred = cross_val_predict(best_model, X_train, y_train, cv=kf)
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)

    return {
        "model": best_model,
        "best_params": search.best_params_,
        "y_test_pred": y_test_pred,
        "y_cv_pred": y_cv_pred,
        "y_train_pred": y_train_pred,
        "metrics_cv": {**compute_metrics(y_train, y_cv_pred), "set": "CV"},
        "metrics_test": {**compute_metrics(y_test, y_test_pred), "set": "Test"},
        "metrics_cal": {**compute_metrics(y_train, y_train_pred), "set": "Calibration"},
        "feature_importances": best_model.feature_importances_,
    }


def fit_svr(X_train, y_train, X_test, y_test, C_range, gamma_range, cv_folds):
    """SVR with small grid search."""
    from sklearn.model_selection import GridSearchCV

    pipe = Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf"))])
    search = GridSearchCV(
        pipe, {"svr__C": C_range, "svr__gamma": gamma_range},
        cv=cv_folds, scoring="neg_root_mean_squared_error",
        n_jobs=-1, verbose=0
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    y_cv_pred = cross_val_predict(best_model, X_train, y_train, cv=kf)
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)

    return {
        "model": best_model,
        "best_params": search.best_params_,
        "y_test_pred": y_test_pred,
        "y_cv_pred": y_cv_pred,
        "y_train_pred": y_train_pred,
        "metrics_cv": {**compute_metrics(y_train, y_cv_pred), "set": "CV"},
        "metrics_test": {**compute_metrics(y_test, y_test_pred), "set": "Test"},
        "metrics_cal": {**compute_metrics(y_train, y_train_pred), "set": "Calibration"},
    }


# =============================================================================
# DIAGNOSTIC PLOTS
# =============================================================================

def plot_predicted_vs_measured(results_dict, Y_train, Y_test, prop, out_dir):
    models = list(results_dict.keys())
    n_models = len(models)

    fig, axes = plt.subplots(2, n_models, figsize=(5.5 * n_models, 10))
    if n_models == 1:
        axes = axes.reshape(2, 1)

    y_train_vals = Y_train[prop].values
    y_test_vals = Y_test[prop].values

    for j, model_name in enumerate(models):
        res = results_dict[model_name]
        for row, (y_true, y_pred, metrics, set_label, color) in enumerate([
            (y_train_vals, res["y_cv_pred"], res["metrics_cv"],
             "Cross-validation", "#6D4C41"),
            (y_test_vals, res["y_test_pred"], res["metrics_test"],
             "Independent test", "#C62828"),
        ]):
            ax = axes[row, j]
            ax.scatter(y_true, y_pred, s=18, alpha=0.5, color=color,
                       edgecolors="none")
            lims = [min(y_true.min(), y_pred.min()),
                    max(y_true.max(), y_pred.max())]
            margin = (lims[1] - lims[0]) * 0.05
            lims = [lims[0] - margin, lims[1] + margin]
            ax.plot(lims, lims, "--", color="#BDBDBD", linewidth=1, zorder=0)

            slope, intercept, _, _, _ = sp_stats.linregress(y_true, y_pred)
            x_line = np.linspace(lims[0], lims[1], 100)
            ax.plot(x_line, slope * x_line + intercept,
                    color=color, linewidth=1.2, alpha=0.7)

            rpd_cat = rpd_category(metrics["RPD"])
            stats_text = (f"R2   = {metrics['R2']:.3f}\n"
                          f"RMSE = {metrics['RMSE']:.3f}\n"
                          f"RPD  = {metrics['RPD']:.2f} ({rpd_cat})\n"
                          f"RPIQ = {metrics['RPIQ']:.2f}\n"
                          f"Bias = {metrics['Bias']:.3f}\n"
                          f"n    = {metrics['n']}")
            ax.text(0.04, 0.96, stats_text, transform=ax.transAxes,
                    fontsize=8, va="top", ha="left", fontfamily="monospace",
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.9))
            ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
            ax.tick_params(labelsize=9)
            if row == 0:
                ax.set_title(f"{model_name}", fontsize=12, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{set_label}\nPredicted {prop}", fontsize=10)
            if row == 1:
                ax.set_xlabel(f"Measured {prop}", fontsize=10)

    plt.suptitle(f"Predicted vs measured: {prop}",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / f"pred_vs_meas_{prop}.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / f'pred_vs_meas_{prop}.png'}")


def plot_plsr_component_selection(plsr_results, props, out_dir):
    n_props = len(props)
    fig, axes = plt.subplots(1, n_props, figsize=(5.5 * n_props, 4.5))
    if n_props == 1: axes = [axes]

    for i, prop in enumerate(props):
        ax = axes[i]
        res = plsr_results[prop]
        n_range = np.arange(1, len(res["cv_r2_curve"]) + 1)
        chosen = res["n_components"]

        ax.plot(n_range, res["cv_r2_curve"], "o-", color="#3E2723",
                markersize=3, linewidth=1.2, label="CV R2")
        ax2 = ax.twinx()
        ax2.plot(n_range, res["cv_rmse_curve"], "s-", color="#C62828",
                 markersize=3, linewidth=1.2, label="CV RMSE")
        ax.axvline(chosen, color="#1565C0", linestyle="--", linewidth=1.2)
        ax.text(chosen + 0.5, ax.get_ylim()[0] + 0.05 *
                (ax.get_ylim()[1] - ax.get_ylim()[0]),
                f"n={chosen}", fontsize=9, color="#1565C0", fontweight="bold")

        ax.set_xlabel("Components"); ax.set_title(prop, fontweight="bold")
        ax.set_ylabel("CV R2", color="#3E2723")
        ax2.set_ylabel("CV RMSE", color="#C62828")

    plt.suptitle("PLSR component selection", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "plsr_component_selection.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'plsr_component_selection.png'}")


def plot_rf_feature_importance(rf_results, wavelengths, props, out_dir):
    fig, axes = plt.subplots(len(props), 1, figsize=(14, 3.5 * len(props)), sharex=True)
    if len(props) == 1: axes = [axes]
    colors = {"OC": "#3E2723", "P": "#1565C0", "K": "#2E7D32"}

    for i, prop in enumerate(props):
        ax = axes[i]
        imp = rf_results[prop]["feature_importances"]
        color = colors.get(prop, "#6D4C41")
        ax.fill_between(wavelengths, 0, imp, color=color, alpha=0.3)
        ax.plot(wavelengths, imp, color=color, linewidth=1)
        top_idx = np.argsort(imp)[-5:]
        for ti in top_idx:
            ax.annotate(f"{wavelengths[ti]:.0f}", (wavelengths[ti], imp[ti]),
                        fontsize=7, color=color, fontweight="bold",
                        xytext=(0, 6), textcoords="offset points", ha="center")
        ax.set_ylabel(f"{prop}\nimportance", fontsize=10)

    axes[-1].set_xlabel("Wavelength (nm)", fontsize=11)
    axes[-1].set_xlim(wavelengths[0], wavelengths[-1])
    plt.suptitle("RF feature importance per wavelength", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "rf_feature_importance.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'rf_feature_importance.png'}")


def plot_summary_heatmap(all_results, out_dir):
    rows = []
    for prop in all_results:
        for model_name in all_results[prop]:
            m = all_results[prop][model_name]["metrics_test"]
            rows.append({"Property": prop, "Model": model_name,
                         "R2": m["R2"], "RMSE": m["RMSE"],
                         "RPD": m["RPD"], "RPIQ": m["RPIQ"]})
    df = pd.DataFrame(rows)
    models = df["Model"].unique()
    props = df["Property"].unique()

    fig, axes = plt.subplots(1, 2, figsize=(6 + 2 * len(models),
                             1.5 + 0.8 * len(props)))
    for ax_idx, metric in enumerate(["R2", "RPD"]):
        ax = axes[ax_idx]
        pivot = df.pivot(index="Property", columns="Model", values=metric)[models]
        vmin, vmax = (0, 1) if metric == "R2" else (0, max(4, pivot.max().max() + 0.5))
        cmap = "YlGn" if metric == "R2" else "YlOrRd"
        im = ax.imshow(pivot.values, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, fontsize=10, rotation=30, ha="right")
        ax.set_yticks(range(len(props)))
        ax.set_yticklabels(props, fontsize=10)
        for i in range(len(props)):
            for j in range(len(models)):
                val = pivot.values[i, j]
                tc = "white" if ((metric == "R2" and val > 0.7) or
                                 (metric == "RPD" and val > 2.5)) else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=10, fontweight="bold", color=tc)
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(f"Test {metric}", fontsize=12, fontweight="bold")

    plt.suptitle("Baseline model performance (test set)",
                 fontsize=14, fontweight="bold", y=1.05)
    plt.tight_layout()
    fig.savefig(out_dir / "summary_heatmap.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'summary_heatmap.png'}")
    return df


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  STEP 3 v2 -- Baseline Models (Colab-Optimised)")
    print("=" * 70)

    X_train, X_test, Y_train, Y_test, wavelengths, target_props = \
        load_preprocessed_data(DATA_DIR, TARGET_PROPS)

    X_train_np = X_train.values
    X_test_np = X_test.values

    all_results = {}
    plsr_results = {}
    rf_results = {}

    for prop in target_props:
        print(f"\n{'='*60}")
        print(f"  MODELLING: {prop}")
        print(f"{'='*60}")

        y_train = Y_train[prop].values
        y_test = Y_test[prop].values
        all_results[prop] = {}

        # PLSR
        t0 = time.time()
        res = fit_plsr(X_train_np, y_train, X_test_np, y_test,
                       PLSR_MAX_COMPONENTS, CV_FOLDS)
        plsr_results[prop] = res
        all_results[prop]["PLSR"] = res
        print(f"    PLSR (n={res['n_components']}): "
              f"R2={res['metrics_test']['R2']:.4f}  "
              f"RMSE={res['metrics_test']['RMSE']:.4f}  "
              f"RPD={res['metrics_test']['RPD']:.2f}  ({time.time()-t0:.1f}s)")

        # RF
        t0 = time.time()
        res = fit_random_forest(X_train_np, y_train, X_test_np, y_test,
                                RF_PARAM_GRID, RF_N_ITER, CV_FOLDS)
        rf_results[prop] = res
        all_results[prop]["RF"] = res
        print(f"    RF:           "
              f"R2={res['metrics_test']['R2']:.4f}  "
              f"RMSE={res['metrics_test']['RMSE']:.4f}  "
              f"RPD={res['metrics_test']['RPD']:.2f}  ({time.time()-t0:.1f}s)")

        # SVR (optional)
        if FIT_SVR:
            t0 = time.time()
            res = fit_svr(X_train_np, y_train, X_test_np, y_test,
                          SVR_C_RANGE, SVR_GAMMA_RANGE, CV_FOLDS)
            all_results[prop]["SVR"] = res
            print(f"    SVR:          "
                  f"R2={res['metrics_test']['R2']:.4f}  "
                  f"RMSE={res['metrics_test']['RMSE']:.4f}  "
                  f"RPD={res['metrics_test']['RPD']:.2f}  ({time.time()-t0:.1f}s)")

    # Plots
    print(f"\n{'='*60}")
    print(f"GENERATING PLOTS")
    print(f"{'='*60}")

    for prop in target_props:
        plot_predicted_vs_measured(all_results[prop], Y_train, Y_test, prop, OUT_DIR)

    plot_plsr_component_selection(plsr_results, target_props, OUT_DIR)
    plot_rf_feature_importance(rf_results, wavelengths, target_props, OUT_DIR)
    summary_df = plot_summary_heatmap(all_results, OUT_DIR)

    # Save results
    full_results = []
    for prop in all_results:
        for model_name in all_results[prop]:
            res = all_results[prop][model_name]
            for metrics, set_name in [(res["metrics_cal"], "Calibration"),
                                       (res["metrics_cv"], "CV"),
                                       (res["metrics_test"], "Test")]:
                row = {"Property": prop, "Model": model_name}
                row.update(metrics)
                full_results.append(row)

    results_df = pd.DataFrame(full_results)
    results_df.to_csv(RESULTS_DIR / "baseline_results_full.csv", index=False)
    test_only = results_df[results_df["set"] == "Test"]
    test_only.to_csv(RESULTS_DIR / "baseline_results_test.csv", index=False)

    for prop in all_results:
        pred_df = pd.DataFrame({"measured": Y_test[prop].values})
        for mn in all_results[prop]:
            pred_df[f"pred_{mn}"] = all_results[prop][mn]["y_test_pred"]
        pred_df.to_csv(RESULTS_DIR / f"predictions_{prop}.csv", index=False)

    print(f"\n{'='*70}")
    print(f"  STEP 3 COMPLETE — BASELINE RESULTS (Test Set)")
    print(f"{'='*70}")
    header = f"  {'Property':>8s}  {'Model':>6s}  {'R2':>7s}  {'RMSE':>8s}  {'RPD':>6s}  {'Rating':>10s}"
    print(header)
    print(f"  {'-'*len(header)}")
    for _, row in test_only.sort_values(["Property", "Model"]).iterrows():
        print(f"  {row['Property']:>8s}  {row['Model']:>6s}  {row['R2']:>7.4f}  "
              f"{row['RMSE']:>8.4f}  {row['RPD']:>6.2f}  {rpd_category(row['RPD']):>10s}")
    print(f"\n  Results: {RESULTS_DIR}/  |  Figures: {OUT_DIR}/")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
