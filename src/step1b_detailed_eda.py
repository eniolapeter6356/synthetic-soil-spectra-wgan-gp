"""
=============================================================================
STEP 1b — Detailed Exploratory Data Analysis (EDA)
=============================================================================
Thesis: Generative AI for Synthetic Soil Spectral Library Expansion
         in Contamination Monitoring

Builds on Step 1 (load and explore). This script:
  1. Property distributions with skewness, kurtosis, and normality tests
  2. Sparse tail identification and quantification (GAN augmentation targets)
  3. PCA on raw spectra with outlier detection (Mahalanobis + Hotelling T2)
  4. Flagged outlier report with sample IDs
  5. Inter-property scatter matrix coloured by OC
  6. Spectral variability analysis per farm code / site
  7. Exports an outlier report CSV for manual review

Expected input: soil_data.csv (same format as Step 1)
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from pathlib import Path
from scipy import stats as sp_stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import EllipticEnvelope
import warnings
warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG
# =============================================================================

CSV_PATH = "soil_data.csv"

META_COLS = ["idx", "Fcode", "CODE"]
PROPERTY_COLS = ["PH", "OC", "P", "K", "Mg", "Ca", "Na", "MC", "CEC"]
PRIMARY_PROP = "OC"
SPEC_PREFIX = "spc."

# Outlier detection
OUTLIER_CONTAMINATION = 0.05   # Expected proportion of outliers (5%)
HOTELLING_ALPHA = 0.05         # Significance level for Hotelling T2

# Sparse tail thresholds
SPARSE_LOWER_PCT = 10  # Below this percentile = sparse
SPARSE_UPPER_PCT = 90  # Above this percentile = sparse

OUT_DIR = Path("figures/step1b_eda")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300


# =============================================================================
# DATA LOADING (reused from Step 1)
# =============================================================================

def load_and_separate(csv_path, meta_cols, property_cols, spec_prefix):
    """Load CSV, separate into spectra (X), properties (Y), metadata."""
    df = pd.read_csv(csv_path)
    print(f"Loaded: {df.shape[0]} samples x {df.shape[1]} columns")

    spec_cols = sorted(
        [c for c in df.columns if c.startswith(spec_prefix)],
        key=lambda c: float(c.replace(spec_prefix, ""))
    )
    wavelengths = np.array([float(c.replace(spec_prefix, "")) for c in spec_cols])

    found_props = [p for p in property_cols if p in df.columns]
    found_meta = [m for m in meta_cols if m in df.columns]

    X = df[spec_cols].copy()
    Y = df[found_props].copy()
    meta = df[found_meta].copy() if found_meta else pd.DataFrame(index=df.index)

    print(f"  Spectra: {len(spec_cols)} bands "
          f"({wavelengths[0]:.0f}-{wavelengths[-1]:.0f} nm)")
    print(f"  Properties: {found_props}")
    print(f"  Metadata: {found_meta}")

    return X, Y, wavelengths, meta


# =============================================================================
# 1. PROPERTY DISTRIBUTIONS WITH STATISTICAL TESTS
# =============================================================================

def analyse_property_distributions(Y, out_dir):
    """
    For each soil property:
      - Histogram + KDE overlay
      - Shapiro-Wilk normality test
      - Skewness and kurtosis
      - Box plot alongside
    """
    props = Y.columns.tolist()
    n_props = len(props)

    fig = plt.figure(figsize=(18, 4.5 * ((n_props + 2) // 3)))
    outer = gridspec.GridSpec(
        (n_props + 2) // 3, 3, figure=fig, hspace=0.45, wspace=0.35
    )

    dist_stats = []

    for i, prop in enumerate(props):
        data = Y[prop].dropna()
        if len(data) < 8:
            continue

        row, col = divmod(i, 3)
        inner = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer[row, col], width_ratios=[3, 1], wspace=0.05
        )

        # --- Histogram + KDE ---
        ax_hist = fig.add_subplot(inner[0])
        n_bins = min(40, max(12, len(data) // 8))
        ax_hist.hist(data, bins=n_bins, color="#8D6E63", edgecolor="white",
                     alpha=0.7, linewidth=0.4, density=True)

        # KDE overlay
        try:
            kde_x = np.linspace(data.min(), data.max(), 200)
            kde = sp_stats.gaussian_kde(data)
            ax_hist.plot(kde_x, kde(kde_x), color="#C62828", linewidth=1.8)
        except Exception:
            pass

        # Sparse tail shading
        p_lo = np.percentile(data, SPARSE_LOWER_PCT)
        p_hi = np.percentile(data, SPARSE_UPPER_PCT)
        ax_hist.axvspan(data.min(), p_lo, color="#C62828", alpha=0.08)
        ax_hist.axvspan(p_hi, data.max(), color="#C62828", alpha=0.08)

        # Normality test
        if len(data) <= 5000:
            w_stat, w_p = sp_stats.shapiro(data)
        else:
            # Use subsample for large datasets
            w_stat, w_p = sp_stats.shapiro(
                data.sample(5000, random_state=42)
            )

        skew = sp_stats.skew(data)
        kurt = sp_stats.kurtosis(data)
        normal_str = "Yes" if w_p > 0.05 else "No"

        stats_text = (
            f"n={len(data)}\n"
            f"mean={data.mean():.2f}\n"
            f"std={data.std():.2f}\n"
            f"skew={skew:.2f}\n"
            f"kurt={kurt:.2f}\n"
            f"normal: {normal_str}\n"
            f"(p={w_p:.3f})"
        )
        ax_hist.text(
            0.97, 0.95, stats_text, transform=ax_hist.transAxes,
            fontsize=7, va="top", ha="right", fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.9)
        )

        ax_hist.set_xlabel(prop, fontsize=10)
        ax_hist.set_ylabel("Density", fontsize=9)
        ax_hist.set_title(prop, fontsize=11, fontweight="bold")
        ax_hist.tick_params(labelsize=8)

        # --- Box plot ---
        ax_box = fig.add_subplot(inner[1])
        bp = ax_box.boxplot(
            data, vert=True, widths=0.6, patch_artist=True,
            boxprops=dict(facecolor="#D7CCC8", edgecolor="#6D4C41"),
            medianprops=dict(color="#C62828", linewidth=2),
            whiskerprops=dict(color="#6D4C41"),
            capprops=dict(color="#6D4C41"),
            flierprops=dict(marker="o", markerfacecolor="#C62828",
                            markersize=3, alpha=0.5)
        )
        ax_box.set_xticks([])
        ax_box.set_ylabel("")
        ax_box.tick_params(labelsize=8)

        # Store stats
        dist_stats.append({
            "Property": prop,
            "n": len(data),
            "mean": data.mean(),
            "std": data.std(),
            "min": data.min(),
            "Q1": np.percentile(data, 25),
            "median": data.median(),
            "Q3": np.percentile(data, 75),
            "max": data.max(),
            "skewness": skew,
            "kurtosis": kurt,
            "shapiro_W": w_stat,
            "shapiro_p": w_p,
            "normal_0.05": normal_str,
        })

    plt.suptitle(
        "Soil property distributions with normality diagnostics",
        fontsize=14, fontweight="bold", y=1.01
    )
    fig.savefig(out_dir / "property_distributions_detailed.png",
                dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'property_distributions_detailed.png'}")

    # Print summary table
    stats_df = pd.DataFrame(dist_stats)
    print(f"\n  DISTRIBUTION SUMMARY:")
    print(f"  {'-'*80}")
    print(stats_df.to_string(index=False))

    return stats_df


# =============================================================================
# 2. SPARSE TAIL IDENTIFICATION AND QUANTIFICATION
# =============================================================================

def identify_sparse_tails(Y, out_dir):
    """
    For each property, identify samples in the sparse tails (<P10, >P90).
    These are the primary targets for GAN augmentation.
    Produces a summary table and a visual gap map.
    """
    props = Y.columns.tolist()
    tail_report = []

    fig, axes = plt.subplots(
        len(props), 1, figsize=(14, 2.2 * len(props)),
        sharex=False
    )
    if len(props) == 1:
        axes = [axes]

    for i, prop in enumerate(props):
        ax = axes[i]
        data = Y[prop].dropna()
        if len(data) < 10:
            ax.set_visible(False)
            continue

        p_lo = np.percentile(data, SPARSE_LOWER_PCT)
        p_hi = np.percentile(data, SPARSE_UPPER_PCT)

        n_low = (data < p_lo).sum()
        n_mid = ((data >= p_lo) & (data <= p_hi)).sum()
        n_high = (data > p_hi).sum()

        # Strip plot with colour coding
        colors = np.where(
            data < p_lo, "#C62828",
            np.where(data > p_hi, "#C62828", "#8D6E63")
        )
        alphas = np.where(
            (data < p_lo) | (data > p_hi), 0.8, 0.3
        )

        ax.scatter(
            data.values, np.random.uniform(0.2, 0.8, len(data)),
            c=colors, alpha=alphas, s=12, edgecolors="none"
        )

        # Threshold lines
        ax.axvline(p_lo, color="#C62828", linestyle="--", linewidth=1.2, alpha=0.7)
        ax.axvline(p_hi, color="#C62828", linestyle="--", linewidth=1.2, alpha=0.7)

        # Shade sparse regions
        ax.axvspan(data.min() - 0.5, p_lo, color="#C62828", alpha=0.06)
        ax.axvspan(p_hi, data.max() + 0.5, color="#C62828", alpha=0.06)

        # Annotations
        ax.text(
            p_lo, 0.95, f"  P{SPARSE_LOWER_PCT}\n  ({p_lo:.1f})",
            fontsize=7, color="#C62828", va="top", ha="left"
        )
        ax.text(
            p_hi, 0.95, f"P{SPARSE_UPPER_PCT}  \n({p_hi:.1f})  ",
            fontsize=7, color="#C62828", va="top", ha="right"
        )

        ax.set_ylabel(prop, fontsize=10, fontweight="bold")
        ax.set_yticks([])
        ax.set_xlim(data.min() - (data.max() - data.min()) * 0.05,
                    data.max() + (data.max() - data.min()) * 0.05)
        ax.tick_params(labelsize=8)

        # Right-side count annotation
        count_text = f"Low tail: {n_low}  |  Core: {n_mid}  |  High tail: {n_high}"
        ax.text(
            0.99, 0.15, count_text, transform=ax.transAxes,
            fontsize=8, ha="right", va="bottom", color="#555555",
            fontfamily="monospace"
        )

        tail_report.append({
            "Property": prop,
            "P10_threshold": round(p_lo, 2),
            "P90_threshold": round(p_hi, 2),
            "n_below_P10": n_low,
            "n_above_P90": n_high,
            "n_core": n_mid,
            "pct_sparse": round(100 * (n_low + n_high) / len(data), 1),
            "recommended_GAN_targets": (
                f"Generate {prop} < {p_lo:.1f} and > {p_hi:.1f}"
            )
        })

    axes[-1].set_xlabel("Property value", fontsize=11)

    # Legend
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#C62828",
               markersize=8, label=f"Sparse tail (<P{SPARSE_LOWER_PCT}, >P{SPARSE_UPPER_PCT})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#8D6E63",
               markersize=8, label="Core range"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=2,
               fontsize=10, bbox_to_anchor=(0.5, -0.02))

    plt.suptitle(
        "Sparse tail identification -- GAN augmentation targets",
        fontsize=14, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    fig.savefig(out_dir / "sparse_tail_map.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'sparse_tail_map.png'}")

    # Print report
    tail_df = pd.DataFrame(tail_report)
    print(f"\n  SPARSE TAIL REPORT:")
    print(f"  {'-'*90}")
    for _, row in tail_df.iterrows():
        print(f"    {row['Property']:>4s}: "
              f"{row['n_below_P10']:>3d} samples below {row['P10_threshold']:.1f}  |  "
              f"{row['n_above_P90']:>3d} samples above {row['P90_threshold']:.1f}  |  "
              f"{row['pct_sparse']:.0f}% sparse")

    return tail_df


# =============================================================================
# 3. PCA WITH OUTLIER DETECTION
# =============================================================================

def pca_outlier_analysis(X, Y, wavelengths, meta, out_dir):
    """
    PCA on raw spectra with two outlier detection methods:
      1. Hotelling T2 — distance in PC space
      2. Q-residual (SPE) — reconstruction error
    Flags outliers and produces diagnostic plots.
    """
    # Complete cases for spectra
    mask = X.notnull().all(axis=1)
    X_clean = X.loc[mask].values
    indices = X.loc[mask].index

    print(f"\n  Running PCA on {X_clean.shape[0]} complete samples, "
          f"{X_clean.shape[1]} wavelengths...")

    # Standardise
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)

    # Fit PCA — keep enough components for 95% variance
    pca_full = PCA(n_components=0.95)
    scores = pca_full.fit_transform(X_scaled)
    n_comp = pca_full.n_components_
    var_explained = pca_full.explained_variance_ratio_

    print(f"  Components for 95% variance: {n_comp}")
    for j in range(min(5, n_comp)):
        print(f"    PC{j+1}: {var_explained[j]*100:.1f}%")
    print(f"    Cumulative (PC1-{n_comp}): {var_explained[:n_comp].sum()*100:.1f}%")

    # --- Hotelling T2 ---
    # T2 = sum of (score_i / eigenvalue_i)^2
    eigenvalues = pca_full.explained_variance_[:n_comp]
    t2 = np.sum((scores[:, :n_comp] ** 2) / eigenvalues, axis=1)

    # F-distribution threshold
    n = X_clean.shape[0]
    p = n_comp
    f_crit = sp_stats.f.ppf(1 - HOTELLING_ALPHA, p, n - p)
    t2_threshold = (p * (n - 1) * (n + 1)) / (n * (n - p)) * f_crit

    t2_outliers = t2 > t2_threshold

    # --- Q-residual (SPE) ---
    X_reconstructed = scores[:, :n_comp] @ pca_full.components_[:n_comp, :]
    residuals = X_scaled - X_reconstructed
    q_residual = np.sum(residuals ** 2, axis=1)

    # Q threshold: chi-squared approximation
    q_mean = np.mean(q_residual)
    q_var = np.var(q_residual)
    if q_var > 0:
        h = 2 * q_mean ** 2 / q_var
        q_threshold = q_var / (2 * q_mean) * sp_stats.chi2.ppf(
            1 - HOTELLING_ALPHA, h
        )
    else:
        q_threshold = np.inf

    q_outliers = q_residual > q_threshold

    # Combined outlier flag
    outlier_flag = t2_outliers | q_outliers
    n_outliers = outlier_flag.sum()

    print(f"\n  OUTLIER DETECTION (alpha={HOTELLING_ALPHA}):")
    print(f"    Hotelling T2 outliers:  {t2_outliers.sum()}")
    print(f"    Q-residual outliers:    {q_outliers.sum()}")
    print(f"    Combined (either):      {n_outliers}  "
          f"({100*n_outliers/n:.1f}%)")

    # --- Plot 1: T2 vs Q diagnostic ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # Panel A: T2 vs Q-residual
    ax = axes[0]
    ax.scatter(
        t2[~outlier_flag], q_residual[~outlier_flag],
        s=14, alpha=0.4, color="#8D6E63", edgecolors="none", label="Normal"
    )
    ax.scatter(
        t2[outlier_flag], q_residual[outlier_flag],
        s=30, alpha=0.8, color="#C62828", edgecolors="white",
        linewidth=0.5, label="Outlier", zorder=5
    )
    ax.axvline(t2_threshold, color="#1565C0", linestyle="--",
               linewidth=1, label=f"T2 limit ({t2_threshold:.1f})")
    ax.axhline(q_threshold, color="#2E7D32", linestyle="--",
               linewidth=1, label=f"Q limit ({q_threshold:.1f})")
    ax.set_xlabel("Hotelling T2", fontsize=11)
    ax.set_ylabel("Q-residual (SPE)", fontsize=11)
    ax.set_title("T2 vs Q-residual diagnostic", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    ax.tick_params(labelsize=9)

    # Panel B: PC1 vs PC2 with outliers
    ax = axes[1]
    if PRIMARY_PROP in Y.columns:
        prop_vals = Y.loc[mask, PRIMARY_PROP].values
        prop_valid = ~np.isnan(prop_vals)

        sc = ax.scatter(
            scores[prop_valid & ~outlier_flag, 0],
            scores[prop_valid & ~outlier_flag, 1],
            c=prop_vals[prop_valid & ~outlier_flag],
            cmap="YlOrBr_r", s=14, alpha=0.5, edgecolors="none"
        )
        plt.colorbar(sc, ax=ax, label=PRIMARY_PROP, shrink=0.8)
    else:
        ax.scatter(
            scores[~outlier_flag, 0], scores[~outlier_flag, 1],
            s=14, alpha=0.4, color="#8D6E63", edgecolors="none"
        )

    ax.scatter(
        scores[outlier_flag, 0], scores[outlier_flag, 1],
        s=40, facecolors="none", edgecolors="#C62828", linewidth=1.5,
        label=f"Outliers (n={n_outliers})", zorder=5
    )

    # Label outliers with their index or CODE
    outlier_indices = np.where(outlier_flag)[0]
    for oi in outlier_indices[:15]:  # Label up to 15 outliers
        label_text = str(indices[oi])
        if "CODE" in meta.columns:
            code_val = meta.loc[indices[oi], "CODE"]
            if pd.notna(code_val):
                label_text = str(code_val)
        ax.annotate(
            label_text, (scores[oi, 0], scores[oi, 1]),
            fontsize=6, color="#C62828", alpha=0.8,
            xytext=(4, 4), textcoords="offset points"
        )

    ax.set_xlabel(f"PC1 ({var_explained[0]*100:.1f}%)", fontsize=11)
    ax.set_ylabel(f"PC2 ({var_explained[1]*100:.1f}%)", fontsize=11)
    ax.set_title("PCA score plot with flagged outliers", fontsize=12,
                 fontweight="bold")
    ax.legend(fontsize=9)
    ax.tick_params(labelsize=9)

    # Panel C: Scree plot
    ax = axes[2]
    n_show = min(15, len(var_explained))
    pcs = np.arange(1, n_show + 1)
    ax.bar(pcs, var_explained[:n_show] * 100, color="#8D6E63",
           edgecolor="white", alpha=0.75)
    ax.plot(pcs, np.cumsum(var_explained[:n_show]) * 100,
            "o-", color="#C62828", markersize=5, linewidth=1.5)
    ax.axhline(95, color="#1565C0", linestyle=":", linewidth=1, alpha=0.6)
    ax.text(n_show * 0.85, 96, "95%", fontsize=8, color="#1565C0")

    ax.set_xlabel("Principal Component", fontsize=11)
    ax.set_ylabel("Variance explained (%)", fontsize=11)
    ax.set_title("Scree plot", fontsize=12, fontweight="bold")
    ax.set_xticks(pcs)
    ax.tick_params(labelsize=9)

    # Add cumulative axis label
    ax2 = ax.twinx()
    ax2.set_ylabel("Cumulative (%)", fontsize=10, color="#C62828")
    ax2.set_ylim(ax.get_ylim())
    ax2.tick_params(labelsize=8, colors="#C62828")

    plt.suptitle(
        "PCA-based outlier detection on raw vis-NIR spectra",
        fontsize=14, fontweight="bold"
    )
    plt.tight_layout()
    fig.savefig(out_dir / "pca_outlier_diagnostic.png",
                dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'pca_outlier_diagnostic.png'}")

    # --- Plot 2: Outlier spectra vs normal ---
    if n_outliers > 0 and n_outliers < len(X_clean):
        fig2, ax = plt.subplots(figsize=(14, 5))

        # Normal spectra: mean +/- std band
        normal_specs = X_clean[~outlier_flag]
        mean_normal = normal_specs.mean(axis=0)
        std_normal = normal_specs.std(axis=0)

        ax.fill_between(
            wavelengths, mean_normal - 2 * std_normal,
            mean_normal + 2 * std_normal,
            color="#8D6E63", alpha=0.12, label="Normal range (mean +/- 2 std)"
        )
        ax.plot(wavelengths, mean_normal, color="#8D6E63", linewidth=2,
                label=f"Normal mean (n={(~outlier_flag).sum()})")

        # Plot each outlier spectrum
        outlier_specs = X_clean[outlier_flag]
        for j, oi in enumerate(outlier_indices[:20]):
            label_text = ""
            if "CODE" in meta.columns:
                code_val = meta.loc[indices[oi], "CODE"]
                if pd.notna(code_val):
                    label_text = str(code_val)
            else:
                label_text = str(indices[oi])

            lbl = label_text if j < 8 else None
            ax.plot(
                wavelengths, outlier_specs[j], color="#C62828",
                alpha=0.6, linewidth=0.8, label=lbl
            )

        ax.set_xlabel("Wavelength (nm)", fontsize=12)
        ax.set_ylabel("Spectral value", fontsize=12)
        ax.set_title(
            f"Outlier spectra vs normal population  "
            f"({n_outliers} flagged)",
            fontsize=13, fontweight="bold"
        )
        ax.legend(fontsize=8, loc="best", ncol=2)
        ax.set_xlim(wavelengths[0], wavelengths[-1])
        ax.tick_params(labelsize=10)

        plt.tight_layout()
        fig2.savefig(out_dir / "outlier_spectra.png",
                     dpi=DPI, bbox_inches="tight")
        plt.show()
        print(f"  Saved: {out_dir / 'outlier_spectra.png'}")

    # Build outlier report
    outlier_report = pd.DataFrame({
        "row_index": indices,
        "T2": t2,
        "T2_limit": t2_threshold,
        "T2_outlier": t2_outliers,
        "Q_residual": q_residual,
        "Q_limit": q_threshold,
        "Q_outlier": q_outliers,
        "flagged": outlier_flag,
    })

    # Add metadata if available
    for mc in ["CODE", "Fcode"]:
        if mc in meta.columns:
            outlier_report[mc] = meta.loc[mask, mc].values

    # Add primary property
    if PRIMARY_PROP in Y.columns:
        outlier_report[PRIMARY_PROP] = Y.loc[mask, PRIMARY_PROP].values

    return outlier_report, pca_full, scores, outlier_flag, mask


# =============================================================================
# 4. PCA LOADINGS — WHICH WAVELENGTHS DRIVE EACH PC
# =============================================================================

def plot_pca_loadings(pca_model, wavelengths, out_dir, n_pcs=3):
    """Plot PCA loadings to show which wavelengths contribute most."""
    fig, axes = plt.subplots(n_pcs, 1, figsize=(14, 3.5 * n_pcs), sharex=True)
    if n_pcs == 1:
        axes = [axes]

    for i in range(n_pcs):
        ax = axes[i]
        loadings = pca_model.components_[i]
        var_pct = pca_model.explained_variance_ratio_[i] * 100

        # Colour by sign
        pos_mask = loadings >= 0
        ax.fill_between(
            wavelengths, 0, loadings,
            where=pos_mask, color="#2E7D32", alpha=0.3
        )
        ax.fill_between(
            wavelengths, 0, loadings,
            where=~pos_mask, color="#C62828", alpha=0.3
        )
        ax.plot(wavelengths, loadings, color="#3E2723", linewidth=1)
        ax.axhline(0, color="#BDBDBD", linewidth=0.5)

        # Mark strongest loading wavelengths
        top_idx = np.argsort(np.abs(loadings))[-5:]
        for ti in top_idx:
            ax.annotate(
                f"{wavelengths[ti]:.0f}",
                (wavelengths[ti], loadings[ti]),
                fontsize=7, color="#C62828",
                xytext=(0, 8 if loadings[ti] > 0 else -12),
                textcoords="offset points",
                ha="center"
            )

        ax.set_ylabel(f"PC{i+1} loading", fontsize=10)
        ax.set_title(
            f"PC{i+1} loadings ({var_pct:.1f}% variance)",
            fontsize=11, fontweight="bold"
        )
        ax.tick_params(labelsize=9)

    axes[-1].set_xlabel("Wavelength (nm)", fontsize=11)
    axes[-1].set_xlim(wavelengths[0], wavelengths[-1])

    plt.suptitle(
        "PCA loadings -- wavelengths driving each component",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    fig.savefig(out_dir / "pca_loadings.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'pca_loadings.png'}")


# =============================================================================
# 5. INTER-PROPERTY SCATTER MATRIX
# =============================================================================

def plot_property_scatter_matrix(Y, out_dir, max_props=6):
    """
    Pairwise scatter plots for soil properties, coloured by OC.
    Limited to the first max_props to keep the figure readable.
    """
    props = Y.columns.tolist()[:max_props]
    n = len(props)
    data = Y[props].dropna()

    if len(data) < 10:
        print("  Too few complete samples for scatter matrix")
        return

    fig, axes = plt.subplots(n, n, figsize=(2.8 * n, 2.8 * n))

    # Colour by OC if available
    if PRIMARY_PROP in data.columns:
        c = data[PRIMARY_PROP].values
        cmap = "YlOrBr_r"
    else:
        c = "#8D6E63"
        cmap = None

    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if i == j:
                # Diagonal: histogram
                ax.hist(data[props[i]], bins=20, color="#8D6E63",
                        edgecolor="white", alpha=0.7, linewidth=0.3)
                ax.set_ylabel("")
            elif i > j:
                # Lower triangle: scatter
                if cmap:
                    ax.scatter(data[props[j]], data[props[i]],
                               c=c, cmap=cmap, s=6, alpha=0.4,
                               edgecolors="none")
                else:
                    ax.scatter(data[props[j]], data[props[i]],
                               color=c, s=6, alpha=0.4, edgecolors="none")

                # Pearson r annotation
                r, p = sp_stats.pearsonr(data[props[j]], data[props[i]])
                color = "#C62828" if abs(r) > 0.5 else "#757575"
                ax.text(
                    0.05, 0.92, f"r={r:.2f}", transform=ax.transAxes,
                    fontsize=7, color=color, fontweight="bold" if abs(r) > 0.5 else "normal"
                )
            else:
                # Upper triangle: hide
                ax.set_visible(False)

            # Labels only on edges
            if i == n - 1:
                ax.set_xlabel(props[j], fontsize=9)
            else:
                ax.set_xticklabels([])
            if j == 0 and i != 0:
                ax.set_ylabel(props[i], fontsize=9)
            else:
                ax.set_ylabel("")
                if j != 0:
                    ax.set_yticklabels([])

            ax.tick_params(labelsize=6)

    plt.suptitle(
        "Inter-property scatter matrix",
        fontsize=14, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    fig.savefig(out_dir / "property_scatter_matrix.png",
                dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'property_scatter_matrix.png'}")


# =============================================================================
# 6. SPECTRAL VARIABILITY PER SITE/FARM
# =============================================================================

def plot_spectral_variability_by_group(X, meta, wavelengths, out_dir,
                                       group_col="Fcode"):
    """
    If a grouping column exists (e.g. Fcode = farm code),
    plot mean spectra per group to see inter-site variability.
    """
    if group_col not in meta.columns:
        print(f"  '{group_col}' not in metadata, skipping group variability plot")
        return

    mask = X.notnull().all(axis=1) & meta[group_col].notnull()
    X_plot = X.loc[mask]
    groups = meta.loc[mask, group_col]

    unique_groups = groups.unique()
    n_groups = len(unique_groups)

    if n_groups < 2:
        print(f"  Only {n_groups} group(s) found, skipping")
        return

    if n_groups > 20:
        print(f"  {n_groups} groups found, showing top 20 by sample count")
        top_groups = groups.value_counts().head(20).index
        mask2 = groups.isin(top_groups)
        X_plot = X_plot.loc[mask2]
        groups = groups.loc[mask2]
        unique_groups = top_groups

    # Colour palette
    cmap = plt.cm.get_cmap("tab20", len(unique_groups))

    fig, ax = plt.subplots(figsize=(14, 6))

    for k, grp in enumerate(unique_groups):
        idx = groups == grp
        grp_mean = X_plot.loc[idx].mean(axis=0).values
        grp_std = X_plot.loc[idx].std(axis=0).values
        n_samples = idx.sum()

        ax.plot(wavelengths, grp_mean, color=cmap(k), linewidth=1.8,
                label=f"{grp} (n={n_samples})")
        ax.fill_between(wavelengths, grp_mean - grp_std,
                        grp_mean + grp_std, color=cmap(k), alpha=0.08)

    ax.set_xlabel("Wavelength (nm)", fontsize=12)
    ax.set_ylabel("Spectral value", fontsize=12)
    ax.set_title(
        f"Mean spectra per {group_col} (+/- 1 std)",
        fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=8, loc="best", ncol=max(1, n_groups // 5))
    ax.set_xlim(wavelengths[0], wavelengths[-1])
    ax.tick_params(labelsize=10)

    plt.tight_layout()
    fig.savefig(out_dir / f"spectral_variability_by_{group_col}.png",
                dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / f'spectral_variability_by_{group_col}.png'}")


# =============================================================================
# 7. EXPORT OUTLIER REPORT
# =============================================================================

def export_outlier_report(outlier_report, out_dir):
    """Save the full outlier report as CSV for manual review."""
    flagged = outlier_report[outlier_report["flagged"]].copy()
    flagged = flagged.sort_values("T2", ascending=False)

    report_path = out_dir / "outlier_report.csv"
    outlier_report.to_csv(report_path, index=False)
    print(f"  Saved full report: {report_path}")

    flagged_path = out_dir / "flagged_outliers.csv"
    flagged.to_csv(flagged_path, index=False)
    print(f"  Saved flagged only: {flagged_path} ({len(flagged)} samples)")

    if len(flagged) > 0:
        print(f"\n  TOP 10 FLAGGED OUTLIERS (by T2):")
        print(f"  {'-'*70}")
        display_cols = ["row_index"]
        if "CODE" in flagged.columns:
            display_cols.append("CODE")
        display_cols += ["T2", "Q_residual"]
        if PRIMARY_PROP in flagged.columns:
            display_cols.append(PRIMARY_PROP)
        print(flagged[display_cols].head(10).to_string(index=False))


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  STEP 1b -- Detailed Exploratory Data Analysis (EDA)")
    print("=" * 70)

    # Load
    X, Y, wavelengths, meta = load_and_separate(
        CSV_PATH, META_COLS, PROPERTY_COLS, SPEC_PREFIX
    )

    # 1. Property distributions
    print(f"\n{'='*60}")
    print(f"1. PROPERTY DISTRIBUTIONS")
    print(f"{'='*60}")
    dist_stats = analyse_property_distributions(Y, OUT_DIR)

    # 2. Sparse tail identification
    print(f"\n{'='*60}")
    print(f"2. SPARSE TAIL IDENTIFICATION")
    print(f"{'='*60}")
    tail_df = identify_sparse_tails(Y, OUT_DIR)

    # 3. PCA + outlier detection
    print(f"\n{'='*60}")
    print(f"3. PCA AND OUTLIER DETECTION")
    print(f"{'='*60}")
    outlier_report, pca_model, scores, outlier_flag, mask = \
        pca_outlier_analysis(X, Y, wavelengths, meta, OUT_DIR)

    # 4. PCA loadings
    print(f"\n{'='*60}")
    print(f"4. PCA LOADINGS")
    print(f"{'='*60}")
    plot_pca_loadings(pca_model, wavelengths, OUT_DIR, n_pcs=3)

    # 5. Property scatter matrix
    print(f"\n{'='*60}")
    print(f"5. INTER-PROPERTY RELATIONSHIPS")
    print(f"{'='*60}")
    plot_property_scatter_matrix(Y, OUT_DIR, max_props=6)

    # 6. Spectral variability by farm/site
    print(f"\n{'='*60}")
    print(f"6. SPECTRAL VARIABILITY BY SITE")
    print(f"{'='*60}")
    plot_spectral_variability_by_group(X, meta, wavelengths, OUT_DIR, "Fcode")

    # 7. Export outlier report
    print(f"\n{'='*60}")
    print(f"7. OUTLIER REPORT EXPORT")
    print(f"{'='*60}")
    export_outlier_report(outlier_report, OUT_DIR)

    # Save sparse tail targets for GAN (Step 4)
    tail_df.to_csv(OUT_DIR / "gan_augmentation_targets.csv", index=False)
    print(f"  Saved GAN targets: {OUT_DIR / 'gan_augmentation_targets.csv'}")

    # Summary
    n_outliers = outlier_flag.sum()
    print(f"\n{'='*70}")
    print(f"  STEP 1b COMPLETE -- EDA SUMMARY")
    print(f"{'='*70}")
    print(f"  Samples:             {len(X)}")
    print(f"  Flagged outliers:    {n_outliers}  ({100*n_outliers/len(X):.1f}%)")
    print(f"  Properties analysed: {Y.columns.tolist()}")
    print(f"  Non-normal props:    "
          f"{dist_stats[dist_stats['normal_0.05']=='No']['Property'].tolist()}")
    print(f"  Figures saved to:    {OUT_DIR}/")
    print(f"")
    print(f"  DECISIONS FOR NEXT STEPS:")
    print(f"    - Review flagged_outliers.csv and decide: remove or keep?")
    print(f"    - Check sparse_tail_map.png for GAN augmentation targets")
    print(f"    - Non-normal properties may benefit from log-transform")
    print(f"      before PLSR modelling (Step 3)")
    print(f"    - Spectral variability by Fcode shows inter-site differences")
    print(f"      that the GAN must learn to preserve")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
