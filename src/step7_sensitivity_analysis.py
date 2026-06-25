"""
=============================================================================
STEP 7 v2 — Sensitivity Analysis (Colab-Optimised)
=============================================================================
Changes from v1:
  - Repeats: 10 -> 5
  - CV folds: 5 -> 3
  - RF: off by default (PLSR only for speed)
  - Augmentation ratios: 7 -> 5 values
  - Real fractions: 5 -> 3 values
  - PLSR max components: 15 -> 10
  - Post-generation filtering applied
  - Estimated Colab runtime: ~5-10 min (was ~20-40 min)
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score, mean_squared_error
from scipy import stats as sp_stats
import torch
import torch.nn as nn
import time
import warnings
warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG (COLAB-OPTIMISED)
# =============================================================================

DATA_DIR = Path("data/preprocessed")
MODEL_PATH = Path("models/wgan_gp/checkpoint_final.pt")

CONDITION_PROP = "OC"
TARGET_PROPS = ["OC", "P", "K"]

# Experiment A
AUG_RATIOS = [0, 0.5, 1.0, 2.0, 5.0]    # Was 7 values

# Experiment B
REAL_FRACTIONS = [0.2, 0.5, 1.0]          # Was 5 values
FIXED_AUG_RATIO = 1.0

# Speed settings
N_REPEATS = 5             # Was 10
CV_FOLDS = 3              # Was 5
PLSR_MAX_COMP = 10        # Was 15
USE_RF = False            # Set True for complete analysis (slower)
RF_N_EST = 200
RF_MAX_DEPTH = 15

# Post-generation filtering
FILTER_MAX_STD_RATIO = 3.0
FILTER_MIN_CORR = 0.5

OUT_DIR = Path("figures/step7")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("results/step7")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DPI = 300
BASE_SEED = 42


# =============================================================================
# GENERATOR (must match Step 4)
# =============================================================================

class Generator(nn.Module):
    def __init__(self, latent_dim, cond_embed_dim, n_wavelengths, channels):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_wavelengths = n_wavelengths
        self.cond_embed = nn.Sequential(
            nn.Linear(1, cond_embed_dim), nn.LeakyReLU(0.2),
            nn.Linear(cond_embed_dim, cond_embed_dim), nn.LeakyReLU(0.2))
        combined_dim = latent_dim + cond_embed_dim
        self.init_size = max(4, n_wavelengths // 16)
        self.project = nn.Sequential(
            nn.Linear(combined_dim, channels[0] * self.init_size), nn.LeakyReLU(0.2))
        layers = []
        in_ch = channels[0]
        for out_ch in channels[1:-1]:
            layers.extend([nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
                           nn.Conv1d(in_ch, out_ch, kernel_size=7, padding=3),
                           nn.BatchNorm1d(out_ch), nn.LeakyReLU(0.2)])
            in_ch = out_ch
        self.upsample = nn.Sequential(*layers)
        self.final = nn.Sequential(nn.Conv1d(in_ch, channels[-1], kernel_size=7, padding=3))

    def forward(self, z, condition):
        x = torch.cat([self.cond_embed(condition), z], dim=1)
        # Fix: z comes first in cat for latent_dim alignment
        cond_emb = self.cond_embed(condition)
        x = torch.cat([z, cond_emb], dim=1)
        x = self.project(x)
        x = x.view(x.size(0), -1, self.init_size)
        x = self.upsample(x)
        x = self.final(x)
        if x.size(2) != self.n_wavelengths:
            x = nn.functional.interpolate(x, size=self.n_wavelengths,
                                           mode="linear", align_corners=False)
        return x


def load_generator(model_path):
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    config = checkpoint["config"]
    n_wl = checkpoint["n_wavelengths"]
    gen = Generator(config["latent_dim"], config["cond_embed_dim"],
                    n_wl, config["gen_channels"]).to(DEVICE)
    gen.load_state_dict(checkpoint["generator_state"])
    gen.eval()
    return gen, {
        "latent_dim": config["latent_dim"],
        "cond_min": checkpoint["cond_min"],
        "cond_max": checkpoint["cond_max"],
        "cond_range": checkpoint["cond_range"],
    }


# =============================================================================
# GENERATION + FILTERING
# =============================================================================

def generate_synthetic(gen, meta, condition_values, n_per_cond, seed=42):
    torch.manual_seed(seed)
    all_spectra, all_conds = [], []
    with torch.no_grad():
        for cval in condition_values:
            cn = np.clip((cval - meta["cond_min"]) / meta["cond_range"], 0, 1)
            ct = torch.FloatTensor([[cn]] * n_per_cond).to(DEVICE)
            z = torch.randn(n_per_cond, meta["latent_dim"], device=DEVICE)
            fake = gen(z, ct).cpu().numpy().squeeze(1)
            all_spectra.append(fake)
            all_conds.extend([cval] * n_per_cond)
    return np.vstack(all_spectra), np.array(all_conds)


def generate_augmentation(gen, meta, y_train, ratio, real_spectra, seed=42):
    """Generate + filter synthetic spectra."""
    n_synth = int(ratio * len(y_train))
    if n_synth == 0:
        return np.empty((0, 0)), np.empty(0)

    p10, p90 = np.percentile(y_train, [10, 90])
    n_low, n_high = n_synth // 2, n_synth - n_synth // 2
    low_conds = np.linspace(y_train.min(), p10, max(1, n_low))
    high_conds = np.linspace(p90, y_train.max(), max(1, n_high))
    all_conds = np.concatenate([low_conds, high_conds])

    spectra, conditions = generate_synthetic(gen, meta, all_conds, 1, seed)
    if len(spectra) > n_synth:
        spectra, conditions = spectra[:n_synth], conditions[:n_synth]

    # Filter
    real = real_spectra.values if hasattr(real_spectra, "values") else real_spectra
    real_min = real.min(axis=0); real_max = real.max(axis=0)
    margin = (real_max - real_min) * 0.1
    spectra = np.clip(spectra, real_min - margin, real_max + margin)

    real_mean = real.mean(axis=0)
    real_med_std = np.median(real.std(axis=1))
    keep = np.ones(len(spectra), dtype=bool)
    for i in range(len(spectra)):
        corr = np.corrcoef(real_mean, spectra[i])[0, 1]
        if np.isnan(corr) or corr < FILTER_MIN_CORR:
            keep[i] = False
        elif spectra[i].std() > real_med_std * FILTER_MAX_STD_RATIO:
            keep[i] = False

    return spectra[keep], conditions[keep]


# =============================================================================
# FAST MODEL FITTING
# =============================================================================

def evaluate(X_train, y_train, X_synth, y_synth, X_test, y_test, seed):
    if len(X_synth) > 0 and X_synth.shape[1] > 0:
        X_comb = np.vstack([X_train, X_synth])
        y_comb = np.concatenate([y_train, y_synth])
    else:
        X_comb, y_comb = X_train, y_train

    results = {}

    # PLSR
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    n_max = min(PLSR_MAX_COMP, X_comb.shape[1], X_comb.shape[0] - 1)
    best_rmse, best_n = np.inf, 1
    for n in range(1, n_max + 1):
        pls = PLSRegression(n_components=n, scale=False)
        y_cv = cross_val_predict(pls, X_comb, y_comb, cv=kf)
        rmse = np.sqrt(mean_squared_error(y_comb, y_cv))
        if rmse < best_rmse: best_rmse, best_n = rmse, n
    pls = PLSRegression(n_components=best_n, scale=False)
    pls.fit(X_comb, y_comb)
    y_pred = pls.predict(X_test).ravel()
    results["PLSR"] = {
        "R2": r2_score(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "RPD": np.std(y_test) / max(np.sqrt(mean_squared_error(y_test, y_pred)), 1e-8)
    }

    # RF (optional)
    if USE_RF:
        rf = RandomForestRegressor(n_estimators=RF_N_EST, max_depth=RF_MAX_DEPTH,
                                    min_samples_leaf=5, max_features="sqrt",
                                    random_state=seed, n_jobs=-1)
        rf.fit(X_comb, y_comb)
        y_pred = rf.predict(X_test)
        results["RF"] = {
            "R2": r2_score(y_test, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "RPD": np.std(y_test) / max(np.sqrt(mean_squared_error(y_test, y_pred)), 1e-8)
        }

    return results


# =============================================================================
# EXPERIMENTS
# =============================================================================

def experiment_a(X_train, y_train, X_test, y_test, X_train_df, gen, meta, prop):
    print(f"\n  EXP A: Augmentation ratio ({prop})")
    results = []
    for ratio in AUG_RATIOS:
        for rep in range(N_REPEATS):
            seed = BASE_SEED + rep
            if ratio == 0:
                X_s, y_s = np.empty((0, X_train.shape[1])), np.empty(0)
            else:
                X_s, y_s = generate_augmentation(gen, meta, y_train, ratio, X_train_df, seed)
            metrics = evaluate(X_train, y_train, X_s, y_s, X_test, y_test, seed)
            for mn, m in metrics.items():
                results.append({"experiment": "A", "property": prop, "ratio": ratio,
                                "repeat": rep, "model": mn, "n_real": len(y_train),
                                "n_synth": len(y_s), "R2": m["R2"], "RMSE": m["RMSE"], "RPD": m["RPD"]})
        print(f"    ratio={ratio:.2f}x: done")
    return pd.DataFrame(results)


def experiment_b(X_train, y_train, X_test, y_test, X_train_df, gen, meta, prop):
    print(f"\n  EXP B: Real size ({prop})")
    results = []
    n_full = len(y_train)
    for frac in REAL_FRACTIONS:
        n_sub = max(10, int(frac * n_full))
        for rep in range(N_REPEATS):
            seed = BASE_SEED + rep
            np.random.seed(seed)
            idx = np.random.choice(n_full, n_sub, replace=False)
            X_sub, y_sub = X_train[idx], y_train[idx]

            # Real-only
            m_real = evaluate(X_sub, y_sub, np.empty((0, X_train.shape[1])),
                               np.empty(0), X_test, y_test, seed)
            for mn, m in m_real.items():
                results.append({"experiment": "B", "property": prop, "real_fraction": frac,
                                "augmented": False, "repeat": rep, "model": mn,
                                "n_real": n_sub, "R2": m["R2"], "RMSE": m["RMSE"], "RPD": m["RPD"]})

            # Augmented
            X_s, y_s = generate_augmentation(gen, meta, y_sub, FIXED_AUG_RATIO,
                                              X_train_df, seed)
            m_aug = evaluate(X_sub, y_sub, X_s, y_s, X_test, y_test, seed)
            for mn, m in m_aug.items():
                results.append({"experiment": "B", "property": prop, "real_fraction": frac,
                                "augmented": True, "repeat": rep, "model": mn,
                                "n_real": n_sub, "R2": m["R2"], "RMSE": m["RMSE"], "RPD": m["RPD"]})
        print(f"    frac={frac:.0%}: done")
    return pd.DataFrame(results)


def experiment_c(X_train_np, Y_train, X_test_np, Y_test, X_train_df, gen, meta, props):
    print(f"\n  EXP C: Property comparison")
    results = []
    for prop in props:
        y_tr, y_te = Y_train[prop].values, Y_test[prop].values
        for rep in range(N_REPEATS):
            seed = BASE_SEED + rep
            m_real = evaluate(X_train_np, y_tr, np.empty((0, X_train_np.shape[1])),
                               np.empty(0), X_test_np, y_te, seed)
            for mn, m in m_real.items():
                results.append({"experiment": "C", "property": prop, "augmented": False,
                                "repeat": rep, "model": mn, "R2": m["R2"], "RMSE": m["RMSE"], "RPD": m["RPD"]})

            if prop == CONDITION_PROP:
                X_s, y_s = generate_augmentation(gen, meta, y_tr, 1.0, X_train_df, seed)
                m_aug = evaluate(X_train_np, y_tr, X_s, y_s, X_test_np, y_te, seed)
                for mn, m in m_aug.items():
                    results.append({"experiment": "C", "property": prop, "augmented": True,
                                    "repeat": rep, "model": mn, "R2": m["R2"], "RMSE": m["RMSE"], "RPD": m["RPD"]})
        print(f"    {prop}: done")
    return pd.DataFrame(results)


# =============================================================================
# PLOTS
# =============================================================================

def plot_exp_a(df, out_dir):
    models = df["model"].unique()
    props = df["property"].unique()
    for prop in props:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        for mi, (metric, ax) in enumerate(zip(["R2", "RPD"], axes)):
            for model in models:
                sub = df[(df["property"] == prop) & (df["model"] == model)]
                g = sub.groupby("ratio")[metric]
                ax.plot(g.mean().index, g.mean().values, "o-",
                        color="#3E2723" if model == "PLSR" else "#C62828",
                        linewidth=2, markersize=6, label=model)
                ax.fill_between(g.mean().index, g.mean().values - g.std().values,
                                g.mean().values + g.std().values,
                                color="#3E2723" if model == "PLSR" else "#C62828", alpha=0.12)
            baseline = df[(df["property"]==prop)&(df["ratio"]==0)][metric].mean()
            ax.axhline(baseline, color="#BDBDBD", linestyle="--", linewidth=1, label="Baseline")
            ax.set_xlabel("Augmentation ratio"); ax.set_ylabel(f"Test {metric}")
            ax.set_title(metric, fontweight="bold"); ax.legend(fontsize=9)
            if metric == "RPD":
                ax.axhline(2.0, color="#2E7D32", linestyle=":", linewidth=0.8, alpha=0.5)
        plt.suptitle(f"Exp A: ratio sensitivity ({prop})", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(out_dir / f"exp_a_{prop}.png", dpi=DPI, bbox_inches="tight")
        plt.show()
        print(f"  Saved: exp_a_{prop}.png")


def plot_exp_b(df, out_dir):
    models = df["model"].unique()
    props = df["property"].unique()
    for prop in props:
        fig, ax = plt.subplots(figsize=(10, 6))
        for model in models:
            improvements, fractions = [], []
            for frac in sorted(df["real_fraction"].unique()):
                r_only = df[(df["property"]==prop)&(df["model"]==model)&(~df["augmented"])&(df["real_fraction"]==frac)]["R2"]
                r_aug = df[(df["property"]==prop)&(df["model"]==model)&(df["augmented"])&(df["real_fraction"]==frac)]["R2"]
                if len(r_only) > 0 and len(r_aug) > 0:
                    improvements.append(r_aug.mean() - r_only.mean())
                    fractions.append(frac * 100)
            if improvements:
                ax.plot(fractions, improvements, "o-",
                        color="#3E2723" if model == "PLSR" else "#C62828",
                        linewidth=2, markersize=8, label=model)
        ax.axhline(0, color="#BDBDBD", linewidth=1)
        ax.fill_between([0, 110], 0, 0.5, color="#2E7D32", alpha=0.05)
        ax.fill_between([0, 110], -0.5, 0, color="#C62828", alpha=0.05)
        ax.set_xlabel("Real training data used (%)", fontsize=12)
        ax.set_ylabel("R2 improvement from augmentation", fontsize=12)
        ax.set_title(f"RQ3: When does augmentation help? ({prop})", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10); ax.set_xlim(15, 105)
        ax.text(0.02, 0.98, "Helps", transform=ax.transAxes, fontsize=9, color="#2E7D32", va="top", alpha=0.7)
        ax.text(0.02, 0.02, "Hurts", transform=ax.transAxes, fontsize=9, color="#C62828", va="bottom", alpha=0.7)
        plt.tight_layout()
        fig.savefig(out_dir / f"exp_b_{prop}.png", dpi=DPI, bbox_inches="tight")
        plt.show()
        print(f"  Saved: exp_b_{prop}.png")


def plot_exp_c(df, out_dir):
    models = df["model"].unique()
    props = df["property"].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5.5))
    if len(models) == 1: axes = [axes]
    for mi, model in enumerate(models):
        ax = axes[mi]
        x = np.arange(len(props)); w = 0.35
        rm, rs, am, aes = [], [], [], []
        for prop in props:
            rv = df[(df["property"]==prop)&(df["model"]==model)&(~df["augmented"])]["R2"]
            av = df[(df["property"]==prop)&(df["model"]==model)&(df["augmented"])]["R2"]
            rm.append(rv.mean() if len(rv) else 0); rs.append(rv.std() if len(rv) else 0)
            am.append(av.mean() if len(av) else 0); aes.append(av.std() if len(av) else 0)
        ax.bar(x - w/2, rm, w, yerr=rs, color="#6D4C41", alpha=0.8, label="Real-only", capsize=3)
        if any(v > 0 for v in am):
            ax.bar(x + w/2, am, w, yerr=aes, color="#2E7D32", alpha=0.8, label="GAN-augmented", capsize=3)
        ax.set_xticks(x); ax.set_xticklabels(props, fontsize=11)
        ax.set_ylabel("Test R2"); ax.set_title(model, fontweight="bold"); ax.legend(fontsize=9)
    plt.suptitle("Exp C: property comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "exp_c.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: exp_c.png")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  STEP 7 v2 -- Sensitivity Analysis (Colab-Optimised)")
    print("=" * 70)

    X_train = pd.read_csv(DATA_DIR / "X_train.csv", index_col=0)
    X_test = pd.read_csv(DATA_DIR / "X_test.csv", index_col=0)
    Y_train = pd.read_csv(DATA_DIR / "Y_train.csv", index_col=0)
    Y_test = pd.read_csv(DATA_DIR / "Y_test.csv", index_col=0)
    X_train_np, X_test_np = X_train.values, X_test.values
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    print(f"\nLoading generator...")
    gen, meta = load_generator(MODEL_PATH)
    available = [p for p in TARGET_PROPS if p in Y_train.columns]

    # Experiments
    t0 = time.time()
    res_a = experiment_a(X_train_np, Y_train[CONDITION_PROP].values,
                          X_test_np, Y_test[CONDITION_PROP].values,
                          X_train, gen, meta, CONDITION_PROP)
    print(f"  Exp A: {time.time()-t0:.0f}s")

    t0 = time.time()
    res_b = experiment_b(X_train_np, Y_train[CONDITION_PROP].values,
                          X_test_np, Y_test[CONDITION_PROP].values,
                          X_train, gen, meta, CONDITION_PROP)
    print(f"  Exp B: {time.time()-t0:.0f}s")

    t0 = time.time()
    res_c = experiment_c(X_train_np, Y_train, X_test_np, Y_test,
                          X_train, gen, meta, available)
    print(f"  Exp C: {time.time()-t0:.0f}s")

    # Plots
    print(f"\nGenerating figures...")
    plot_exp_a(res_a, OUT_DIR)
    plot_exp_b(res_b, OUT_DIR)
    plot_exp_c(res_c, OUT_DIR)

    # Save
    res_a.to_csv(RESULTS_DIR / "exp_a_ratio.csv", index=False)
    res_b.to_csv(RESULTS_DIR / "exp_b_realsize.csv", index=False)
    res_c.to_csv(RESULTS_DIR / "exp_c_property.csv", index=False)

    # Summary
    print(f"\n{'='*70}")
    print(f"  STEP 7 COMPLETE")
    print(f"{'='*70}")
    print(f"\n  Exp A — Optimal ratio:")
    for model in res_a["model"].unique():
        g = res_a[res_a["model"]==model].groupby("ratio")["R2"].mean()
        print(f"    {model}: best={g.idxmax():.2f}x (R2={g.max():.4f}, baseline={g.get(0,0):.4f})")
    print(f"\n  Exp B — Data scarcity:")
    for model in res_b["model"].unique():
        for frac in sorted(res_b["real_fraction"].unique()):
            r = res_b[(res_b["model"]==model)&(res_b["real_fraction"]==frac)&(~res_b["augmented"])]["R2"].mean()
            a = res_b[(res_b["model"]==model)&(res_b["real_fraction"]==frac)&(res_b["augmented"])]["R2"].mean()
            print(f"    {model} @{frac:.0%}: real={r:.4f} aug={a:.4f} diff={a-r:+.4f}")
    print(f"\n  Results: {RESULTS_DIR}/  |  Figures: {OUT_DIR}/")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
