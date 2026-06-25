"""
=============================================================================
STEP 6 v2 — Augmented Model Comparison (Colab-Optimised)
=============================================================================
Changes from v1:
  - CV folds: 10 -> 5
  - RF search: 30 -> 4 targeted combos
  - SVR: minimal grid (C=[1,10], gamma=["scale"])
  - Post-generation filtering on GAN synthetics before training
  - Estimated Colab runtime: ~5-10 min (was ~30-60 min)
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
from sklearn.model_selection import cross_val_predict, KFold, RandomizedSearchCV, GridSearchCV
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
AUG_DIR = Path("data/augmented")
BASELINE_RESULTS = Path("results/step3/baseline_results_test.csv")

TARGET_PROPS = ["OC", "P", "K"]
CONDITION_PROP = "OC"

CV_FOLDS = 5
RANDOM_STATE = 42
PLSR_MAX_COMPONENTS = 15

RF_PARAMS = {
    "n_estimators": [200, 500],
    "max_depth": [15, None],
    "min_samples_leaf": [5],
    "max_features": ["sqrt"],
}
RF_N_ITER = 4

SVR_C_RANGE = [1, 10]
SVR_GAMMA_RANGE = ["scale"]

SMOTE_K_NEIGHBORS = 5
EMSA_N_AUGMENTED = 200

# Post-generation filtering thresholds
FILTER_MAX_STD_RATIO = 3.0
FILTER_MIN_CORR = 0.5

# Statistical tests
N_BOOTSTRAP = 500        # Was 1000
ALPHA = 0.05

OUT_DIR = Path("figures/step6")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("results/step6")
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
    return {"R2": round(r2, 4), "RMSE": round(rmse, 4), "Bias": round(bias, 4),
            "RPD": round(rpd, 2), "RPIQ": round(rpiq, 2), "n_train": len(y_true)}


def rpd_category(rpd):
    if rpd >= 3.0:   return "Excellent"
    elif rpd >= 2.5: return "Very good"
    elif rpd >= 2.0: return "Good"
    elif rpd >= 1.4: return "Fair"
    else:            return "Poor"


# =============================================================================
# POST-GENERATION FILTERING
# =============================================================================

def filter_synthetic_spectra(real_spectra, synth_spectra, synth_conditions,
                              max_std_ratio=3.0, min_corr=0.5):
    """Remove unrealistic synthetic spectra before training."""
    real = real_spectra.values if hasattr(real_spectra, "values") else real_spectra
    n_before = len(synth_spectra)

    # Clip to real range per wavelength (10% margin)
    real_min = real.min(axis=0)
    real_max = real.max(axis=0)
    margin = (real_max - real_min) * 0.1
    synth_clipped = np.clip(synth_spectra, real_min - margin, real_max + margin)

    # Remove excessive variation
    real_spec_std = real.std(axis=1)
    synth_spec_std = synth_clipped.std(axis=1)
    std_threshold = np.median(real_spec_std) * max_std_ratio
    std_mask = synth_spec_std < std_threshold

    # Remove low correlation to real mean
    real_mean = real.mean(axis=0)
    corr_vals = np.array([np.corrcoef(real_mean, s)[0, 1] for s in synth_clipped])
    corr_vals = np.nan_to_num(corr_vals, nan=0.0)
    corr_mask = corr_vals > min_corr

    keep = std_mask & corr_mask
    n_after = keep.sum()

    print(f"    Filtering: {n_before} -> {n_after} "
          f"(removed {n_before - n_after}: "
          f"{(~std_mask).sum()} high-std, {(~corr_mask).sum()} low-corr)")

    return synth_clipped[keep], synth_conditions[keep]


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data():
    print("Loading data...")
    X_train = pd.read_csv(DATA_DIR / "X_train.csv", index_col=0)
    X_test = pd.read_csv(DATA_DIR / "X_test.csv", index_col=0)
    Y_train = pd.read_csv(DATA_DIR / "Y_train.csv", index_col=0)
    Y_test = pd.read_csv(DATA_DIR / "Y_test.csv", index_col=0)
    wavelengths = np.load(DATA_DIR / "wavelengths_preprocessed.npy")
    print(f"  Real train: {X_train.shape}, Test: {X_test.shape}")

    # GAN-augmented data
    X_aug = pd.read_csv(AUG_DIR / "X_train_augmented.csv")
    Y_aug = pd.read_csv(AUG_DIR / "Y_train_augmented.csv")
    source_col = X_aug.pop("_source") if "_source" in X_aug.columns else None
    if "_source" in Y_aug.columns:
        Y_aug = Y_aug.drop(columns=["_source"])

    # Filter GAN synthetics
    if source_col is not None:
        synth_mask = (source_col == "synthetic").values
        real_mask = ~synth_mask
        X_synth_raw = X_aug.values[synth_mask]
        Y_synth_raw = Y_aug[CONDITION_PROP].values[synth_mask]

        print(f"  GAN synthetics before filtering: {synth_mask.sum()}")
        X_synth_filtered, Y_synth_filtered = filter_synthetic_spectra(
            X_train, X_synth_raw, Y_synth_raw,
            FILTER_MAX_STD_RATIO, FILTER_MIN_CORR
        )

        # Rebuild augmented set with filtered synthetics
        X_real_part = X_aug.values[real_mask]
        Y_real_part = Y_aug.values[real_mask]

        X_aug_filtered = np.vstack([X_real_part, X_synth_filtered])

        # Rebuild Y with NaN for non-conditioned props in synthetic rows
        Y_synth_df = pd.DataFrame(
            np.full((len(X_synth_filtered), Y_aug.shape[1]), np.nan),
            columns=Y_aug.columns
        )
        Y_synth_df[CONDITION_PROP] = Y_synth_filtered
        Y_aug_filtered = pd.concat([
            pd.DataFrame(Y_real_part, columns=Y_aug.columns),
            Y_synth_df
        ], ignore_index=True)

        X_aug = pd.DataFrame(X_aug_filtered, columns=X_train.columns)
        Y_aug = Y_aug_filtered
        print(f"  GAN augmented (after filtering): {X_aug.shape}")
    else:
        print(f"  GAN augmented: {X_aug.shape}")

    available = [p for p in TARGET_PROPS if p in Y_train.columns]
    return X_train, X_test, Y_train, Y_test, wavelengths, X_aug, Y_aug, available


# =============================================================================
# AUGMENTATION GENERATORS
# =============================================================================

def generate_smote(X_train, Y_train, prop, k_neighbors=5):
    from sklearn.neighbors import NearestNeighbors
    X = X_train.values
    y = Y_train[prop].values
    p10, p90 = np.percentile(y, [10, 90])
    tail_mask = (y < p10) | (y > p90)
    X_tail, y_tail = X[tail_mask], y[tail_mask]
    n_tail = len(X_tail)
    k = min(k_neighbors, max(1, n_tail - 1))

    nn = NearestNeighbors(n_neighbors=k + 1)
    nn.fit(X_tail)
    _, indices = nn.kneighbors(X_tail)

    n_gen = max(n_tail, len(X) - 2 * n_tail)
    np.random.seed(RANDOM_STATE)
    synth_X, synth_y = [], []
    for _ in range(n_gen):
        idx = np.random.randint(0, n_tail)
        nn_idx = np.random.randint(1, k + 1)
        lam = np.random.uniform(0, 1)
        synth_X.append(X_tail[idx] + lam * (X_tail[indices[idx, nn_idx]] - X_tail[idx]))
        synth_y.append(y_tail[idx] + lam * (y_tail[indices[idx, nn_idx]] - y_tail[idx]))

    X_out = np.vstack([X, np.array(synth_X)])
    y_out = np.concatenate([y, np.array(synth_y)])
    print(f"    SMOTE: {n_tail} tail -> {n_gen} synthetic (total {len(X_out)})")
    return X_out, y_out


def generate_emsa(X_train, Y_train, prop, n_aug=200):
    X = X_train.values
    y = Y_train[prop].values
    mean_spec = X.mean(axis=0)

    a_vals = np.array([sp_stats.linregress(mean_spec, X[i])[0] for i in range(len(X))])
    b_vals = np.array([sp_stats.linregress(mean_spec, X[i])[1] for i in range(len(X))])
    sigma_a, sigma_b = a_vals.std(), b_vals.std()

    p10, p90 = np.percentile(y, [10, 90])
    tail_idx = np.where((y < p10) | (y > p90))[0]
    if len(tail_idx) == 0: tail_idx = np.arange(len(X))

    np.random.seed(RANDOM_STATE + 1)
    synth_X, synth_y = [], []
    for _ in range(n_aug):
        idx = np.random.choice(tail_idx)
        a = np.random.normal(1.0, sigma_a * 0.5)
        b = np.random.normal(0.0, sigma_b * 0.5)
        synth_X.append(a * X[idx] + b)
        synth_y.append(y[idx])

    X_out = np.vstack([X, np.array(synth_X)])
    y_out = np.concatenate([y, np.array(synth_y)])
    print(f"    EMSA: {len(tail_idx)} tail -> {n_aug} synthetic (total {len(X_out)})")
    return X_out, y_out


# =============================================================================
# MODEL TRAINING (FAST)
# =============================================================================

def train_all_models(X_train, y_train, X_test, y_test, strategy_name):
    results = {}
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # PLSR
    t0 = time.time()
    n_max = min(PLSR_MAX_COMPONENTS, X_train.shape[1], X_train.shape[0] - 1)
    best_rmse, best_n = np.inf, 1
    for n in range(1, n_max + 1):
        pls = PLSRegression(n_components=n, scale=False)
        y_cv = cross_val_predict(pls, X_train, y_train, cv=kf)
        rmse = np.sqrt(mean_squared_error(y_train, y_cv))
        if rmse < best_rmse: best_rmse, best_n = rmse, n

    pls = PLSRegression(n_components=best_n, scale=False)
    pls.fit(X_train, y_train)
    y_pred = pls.predict(X_test).ravel()
    metrics = compute_metrics(y_test, y_pred)
    results["PLSR"] = {"y_pred": y_pred, "metrics": metrics}
    print(f"      PLSR (n={best_n}): R2={metrics['R2']:.4f}  "
          f"RMSE={metrics['RMSE']:.4f}  RPD={metrics['RPD']:.2f}  "
          f"({time.time()-t0:.1f}s)")

    # RF
    t0 = time.time()
    rf = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    search = RandomizedSearchCV(rf, RF_PARAMS, n_iter=RF_N_ITER, cv=CV_FOLDS,
                                scoring="neg_root_mean_squared_error",
                                random_state=RANDOM_STATE, n_jobs=-1, verbose=0)
    search.fit(X_train, y_train)
    y_pred = search.best_estimator_.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    results["RF"] = {"y_pred": y_pred, "metrics": metrics}
    print(f"      RF:           R2={metrics['R2']:.4f}  "
          f"RMSE={metrics['RMSE']:.4f}  RPD={metrics['RPD']:.2f}  "
          f"({time.time()-t0:.1f}s)")

    # SVR (minimal search)
    t0 = time.time()
    pipe = Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf"))])
    search = GridSearchCV(pipe, {"svr__C": SVR_C_RANGE, "svr__gamma": SVR_GAMMA_RANGE},
                          cv=CV_FOLDS, scoring="neg_root_mean_squared_error",
                          n_jobs=-1, verbose=0)
    search.fit(X_train, y_train)
    y_pred = search.best_estimator_.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    results["SVR"] = {"y_pred": y_pred, "metrics": metrics}
    print(f"      SVR:          R2={metrics['R2']:.4f}  "
          f"RMSE={metrics['RMSE']:.4f}  RPD={metrics['RPD']:.2f}  "
          f"({time.time()-t0:.1f}s)")

    return results


# =============================================================================
# STATISTICAL TESTS
# =============================================================================

def paired_test(y_true, y_pred_A, y_pred_B, name_A, name_B, n_boot=500):
    errors_A = np.abs(y_true - y_pred_A)
    errors_B = np.abs(y_true - y_pred_B)
    try:    w_stat, w_p = sp_stats.wilcoxon(errors_A, errors_B)
    except: w_stat, w_p = np.nan, np.nan

    np.random.seed(RANDOM_STATE)
    r2_diffs, rmse_diffs = [], []
    n = len(y_true)
    for _ in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        r2_diffs.append(r2_score(y_true[idx], y_pred_B[idx]) -
                        r2_score(y_true[idx], y_pred_A[idx]))
        rmse_diffs.append(np.sqrt(mean_squared_error(y_true[idx], y_pred_A[idx])) -
                          np.sqrt(mean_squared_error(y_true[idx], y_pred_B[idx])))
    r2_diffs = np.array(r2_diffs)

    return {
        "comparison": f"{name_B} vs {name_A}",
        "wilcoxon_p": w_p,
        "significant": w_p < ALPHA if not np.isnan(w_p) else False,
        "R2_diff_mean": np.mean(r2_diffs),
        "R2_diff_ci_low": np.percentile(r2_diffs, 2.5),
        "R2_diff_ci_high": np.percentile(r2_diffs, 97.5),
        "B_significantly_better": np.percentile(r2_diffs, 2.5) > 0,
    }


# =============================================================================
# PLOTS
# =============================================================================

def plot_comparison_bars(all_metrics, out_dir):
    strategies = list(all_metrics.keys())
    models = list(next(iter(next(iter(all_metrics.values())).values())).keys())
    props = list(next(iter(all_metrics.values())).keys())
    strategy_colors = {"Real-only": "#6D4C41", "GAN-augmented": "#2E7D32",
                       "SMOTE-augmented": "#AD1457", "EMSA-augmented": "#1565C0"}

    for metric_name in ["R2", "RPD"]:
        fig, axes = plt.subplots(1, len(props), figsize=(5.5 * len(props), 5.5), sharey=True)
        if len(props) == 1: axes = [axes]
        bar_width = 0.18
        n_strat = len(strategies)

        for p_idx, prop in enumerate(props):
            ax = axes[p_idx]
            x = np.arange(len(models))
            for s_idx, strategy in enumerate(strategies):
                vals = [all_metrics[strategy].get(prop, {}).get(m, {}).get("metrics", {}).get(metric_name, 0) for m in models]
                offset = (s_idx - n_strat / 2 + 0.5) * bar_width
                color = strategy_colors.get(strategy, "#455A64")
                bars = ax.bar(x + offset, vals, bar_width, label=strategy,
                              color=color, alpha=0.85, edgecolor="white", linewidth=0.5)
                for bar, val in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                            f"{val:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels(models, fontsize=10)
            ax.set_title(prop, fontsize=12, fontweight="bold")
            if p_idx == 0: ax.set_ylabel(f"Test {metric_name}", fontsize=11)
            if metric_name == "RPD":
                ax.axhline(2.0, color="#BDBDBD", linestyle="--", linewidth=0.8, alpha=0.5)
                ax.axhline(1.4, color="#BDBDBD", linestyle=":", linewidth=0.8, alpha=0.5)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=n_strat, fontsize=10,
                   bbox_to_anchor=(0.5, 1.02))
        plt.suptitle(f"Model comparison — Test {metric_name}", fontsize=14,
                     fontweight="bold", y=1.06)
        plt.tight_layout()
        fig.savefig(out_dir / f"comparison_bars_{metric_name}.png", dpi=DPI, bbox_inches="tight")
        plt.show()
        print(f"  Saved: comparison_bars_{metric_name}.png")


def plot_pred_vs_meas(all_metrics, Y_test, props, out_dir):
    strategies = list(all_metrics.keys())
    strategy_colors = {"Real-only": "#6D4C41", "GAN-augmented": "#2E7D32",
                       "SMOTE-augmented": "#AD1457", "EMSA-augmented": "#1565C0"}
    n_s, n_p = len(strategies), len(props)

    fig, axes = plt.subplots(n_p, n_s, figsize=(4.5 * n_s, 4.5 * n_p))
    if n_p == 1: axes = axes.reshape(1, -1)

    for p_idx, prop in enumerate(props):
        y_test = Y_test[prop].values
        for s_idx, strategy in enumerate(strategies):
            ax = axes[p_idx, s_idx]
            color = strategy_colors.get(strategy, "#455A64")
            # Find best model
            best_m, best_r2 = None, -np.inf
            for mn, res in all_metrics[strategy].get(prop, {}).items():
                if res["metrics"]["R2"] > best_r2:
                    best_r2 = res["metrics"]["R2"]; best_m = mn
            if best_m is None: ax.set_visible(False); continue

            y_pred = all_metrics[strategy][prop][best_m]["y_pred"]
            m = all_metrics[strategy][prop][best_m]["metrics"]
            ax.scatter(y_test, y_pred, s=18, alpha=0.5, color=color, edgecolors="none")
            lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
            mg = (lims[1]-lims[0])*0.05; lims = [lims[0]-mg, lims[1]+mg]
            ax.plot(lims, lims, "--", color="#BDBDBD", linewidth=1)
            sl, ic, _, _, _ = sp_stats.linregress(y_test, y_pred)
            ax.plot(np.linspace(*lims, 100), sl*np.linspace(*lims, 100)+ic,
                    color=color, linewidth=1.2, alpha=0.7)
            ax.text(0.04, 0.96, f"{best_m}\nR2={m['R2']:.3f}\nRMSE={m['RMSE']:.3f}\nRPD={m['RPD']:.2f}",
                    transform=ax.transAxes, fontsize=8, va="top", fontfamily="monospace",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.9))
            ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
            ax.tick_params(labelsize=8)
            if p_idx == 0: ax.set_title(strategy, fontsize=10, fontweight="bold")
            if s_idx == 0: ax.set_ylabel(f"{prop}\nPredicted", fontsize=10)
            if p_idx == n_p - 1: ax.set_xlabel("Measured", fontsize=10)

    plt.suptitle("Best model per strategy (test set)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / "pred_vs_meas_comparison.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: pred_vs_meas_comparison.png")


def plot_improvement_heatmap(improvement_df, out_dir):
    if len(improvement_df) == 0: return
    improvement_df["label"] = improvement_df["Property"] + " / " + improvement_df["Model"]
    strategies = [s for s in improvement_df["Strategy"].unique() if s != "Real-only"]
    pivot = improvement_df.pivot_table(index="label", columns="Strategy",
                                        values="R2_improvement", aggfunc="first")[strategies]
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto", vmin=-0.1, vmax=0.1)
    ax.set_xticks(range(len(strategies))); ax.set_xticklabels(strategies, fontsize=10, rotation=20, ha="right")
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index, fontsize=9)
    for i in range(len(pivot.index)):
        for j in range(len(strategies)):
            v = pivot.values[i, j]
            if not np.isnan(v):
                c = "white" if abs(v) > 0.06 else "black"
                ax.text(j, i, f"{'+' if v>0 else ''}{v:.3f}", ha="center", va="center",
                        fontsize=9, fontweight="bold", color=c)
    plt.colorbar(im, ax=ax, label="R2 improvement", shrink=0.8)
    ax.set_title("R2 improvement over real-only baseline", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "improvement_heatmap.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: improvement_heatmap.png")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  STEP 6 v2 -- Augmented Comparison (Colab-Optimised)")
    print("=" * 70)
    np.random.seed(RANDOM_STATE)

    (X_train, X_test, Y_train, Y_test, wavelengths,
     X_aug, Y_aug, target_props) = load_data()

    X_test_np = X_test.values
    X_train_np = X_train.values
    all_metrics = {}

    for prop in target_props:
        print(f"\n{'='*60}")
        print(f"  PROPERTY: {prop}")
        print(f"{'='*60}")
        y_train = Y_train[prop].values
        y_test = Y_test[prop].values

        # 1. Real-only
        print(f"\n  [1/4] Real-only:")
        all_metrics.setdefault("Real-only", {})[prop] = train_all_models(
            X_train_np, y_train, X_test_np, y_test, "Real-only")

        # 2. GAN-augmented (with filtered synthetics)
        print(f"\n  [2/4] GAN-augmented:")
        if prop == CONDITION_PROP:
            y_aug = Y_aug[prop].values
            valid = ~np.isnan(y_aug)
            X_aug_np, y_aug_valid = X_aug.values[valid], y_aug[valid]
        else:
            y_aug_all = Y_aug[prop].values
            valid = ~np.isnan(y_aug_all)
            X_aug_np, y_aug_valid = X_aug.values[valid], y_aug_all[valid]

        if len(X_aug_np) > len(X_train_np):
            all_metrics.setdefault("GAN-augmented", {})[prop] = train_all_models(
                X_aug_np, y_aug_valid, X_test_np, y_test, "GAN-augmented")
        else:
            print(f"      No extra synthetics for {prop}, using real-only")
            all_metrics.setdefault("GAN-augmented", {})[prop] = all_metrics["Real-only"][prop]

        # 3. SMOTE
        print(f"\n  [3/4] SMOTE:")
        X_smote, y_smote = generate_smote(X_train, Y_train, prop, SMOTE_K_NEIGHBORS)
        all_metrics.setdefault("SMOTE-augmented", {})[prop] = train_all_models(
            X_smote, y_smote, X_test_np, y_test, "SMOTE-augmented")

        # 4. EMSA
        print(f"\n  [4/4] EMSA:")
        X_emsa, y_emsa = generate_emsa(X_train, Y_train, prop, EMSA_N_AUGMENTED)
        all_metrics.setdefault("EMSA-augmented", {})[prop] = train_all_models(
            X_emsa, y_emsa, X_test_np, y_test, "EMSA-augmented")

    # Statistical tests
    print(f"\n{'='*60}")
    print(f"STATISTICAL TESTS")
    print(f"{'='*60}")
    stat_results = []
    for prop in target_props:
        y_test = Y_test[prop].values
        for model in ["PLSR", "RF", "SVR"]:
            base_pred = all_metrics["Real-only"][prop][model]["y_pred"]
            for strategy in ["GAN-augmented", "SMOTE-augmented", "EMSA-augmented"]:
                if model not in all_metrics[strategy].get(prop, {}): continue
                aug_pred = all_metrics[strategy][prop][model]["y_pred"]
                res = paired_test(y_test, base_pred, aug_pred, "Real-only", strategy, N_BOOTSTRAP)
                res.update({"Property": prop, "Model": model, "Strategy": strategy})
                stat_results.append(res)
                sig = "*" if res["significant"] else ""
                print(f"  {prop}/{model}: {strategy} dR2={res['R2_diff_mean']:+.4f} "
                      f"[{res['R2_diff_ci_low']:+.4f},{res['R2_diff_ci_high']:+.4f}] "
                      f"p={res['wilcoxon_p']:.4f}{sig}")
    stat_df = pd.DataFrame(stat_results)

    # Build results tables
    full_rows, improvement_rows = [], []
    for strategy in all_metrics:
        for prop in all_metrics[strategy]:
            for model in all_metrics[strategy][prop]:
                m = all_metrics[strategy][prop][model]["metrics"]
                full_rows.append({"Strategy": strategy, "Property": prop, "Model": model, **m})
                if strategy != "Real-only":
                    base_r2 = all_metrics["Real-only"][prop][model]["metrics"]["R2"]
                    improvement_rows.append({"Strategy": strategy, "Property": prop,
                                              "Model": model, "R2_baseline": base_r2,
                                              "R2_augmented": m["R2"],
                                              "R2_improvement": m["R2"] - base_r2})

    results_df = pd.DataFrame(full_rows)
    improvement_df = pd.DataFrame(improvement_rows)

    # Plots
    print(f"\n{'='*60}")
    print(f"GENERATING FIGURES")
    print(f"{'='*60}")
    plot_comparison_bars(all_metrics, OUT_DIR)
    plot_pred_vs_meas(all_metrics, Y_test, target_props, OUT_DIR)
    plot_improvement_heatmap(improvement_df, OUT_DIR)

    # Save
    results_df.to_csv(RESULTS_DIR / "comparison_full.csv", index=False)
    improvement_df.to_csv(RESULTS_DIR / "improvement_over_baseline.csv", index=False)
    stat_df.to_csv(RESULTS_DIR / "statistical_tests.csv", index=False)
    for prop in target_props:
        pred_df = pd.DataFrame({"measured": Y_test[prop].values})
        for s in all_metrics:
            for mn in all_metrics[s].get(prop, {}):
                pred_df[f"{s}_{mn}"] = all_metrics[s][prop][mn]["y_pred"]
        pred_df.to_csv(RESULTS_DIR / f"predictions_{prop}.csv", index=False)

    # Summary
    print(f"\n{'='*70}")
    print(f"  STEP 6 COMPLETE — COMPARISON SUMMARY (Test Set)")
    print(f"{'='*70}")
    for _, row in results_df.sort_values(["Property","Model","Strategy"]).iterrows():
        print(f"  {row['Strategy']:<20s} {row['Property']:>4s}/{row['Model']:>4s}  "
              f"R2={row['R2']:.4f}  RMSE={row['RMSE']:.4f}  RPD={row['RPD']:.2f}")
    print(f"\n  Results: {RESULTS_DIR}/  |  Figures: {OUT_DIR}/")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
