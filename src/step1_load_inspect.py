"""
=============================================================================
STEP 1 — Load, Inspect, and Explore Own Vis-NIR Spectral Data
=============================================================================
Thesis: Generative AI for Synthetic Soil Spectral Library Expansion
         in Contamination Monitoring

Data format (soil_data.csv):
  - Metadata:   idx, Fcode, CODE
  - Properties:  PH, OC, P, K, Mg, Ca, Na, MC, CEC
  - Spectra:     spc.305, spc.306, ..., spc.XXXX  (wavelength in nm after 'spc.')

This script:
  1. Loads the CSV and auto-detects spc.* wavelength columns
  2. Separates spectral matrix from soil properties
  3. Checks for missing values and flags problematic samples
  4. Plots raw spectra coloured by OC quartile
  5. Produces gap analysis showing property distributions and sparse tails
  6. Runs PCA for outlier/cluster overview
  7. Computes wavelength-wise correlation with soil properties
  8. Saves clean data for Step 2
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG — EDIT THESE TO MATCH YOUR SETUP
# =============================================================================

# Path to your CSV
# Default points to the synthetic sample dataset that ships with this repo.
# To use your own data, replace with the path to your CSV (see docs/data_format.md).
CSV_PATH = "data/sample/synthetic_soil_data.csv"

# Metadata columns to exclude (not properties, not spectra)
META_COLS = ["idx", "Fcode", "CODE"]

# Soil property columns (these are your target variables)
PROPERTY_COLS = ["PH", "OC", "P", "K", "Mg", "Ca", "Na", "MC", "CEC"]

# Primary property for colouring spectra (OC = organic carbon = your SOC)
PRIMARY_PROP = "OC"

# Spectral column prefix (your wavelengths are named spc.305, spc.306, ...)
SPEC_PREFIX = "spc."

# Output directory for figures
OUT_DIR = Path("figures/step1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Figure settings
DPI = 300
FIGSIZE_WIDE = (14, 6)


# =============================================================================
# 1. LOAD DATA
# =============================================================================

def load_data(csv_path):
    """Load CSV and return raw DataFrame."""
    print(f"Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  Shape: {df.shape[0]} samples x {df.shape[1]} columns")
    print(f"  First 5 column names: {df.columns[:5].tolist()}")
    print(f"  Last 5 column names:  {df.columns[-5:].tolist()}")
    return df


# =============================================================================
# 2. SEPARATE SPECTRAL vs PROPERTY vs METADATA COLUMNS
# =============================================================================

def separate_columns(df, meta_cols, property_cols, spec_prefix):
    """
    Detect spc.* columns as spectral data.
    Extract wavelength values from column names (spc.305 -> 305 nm).

    Returns:
        X: DataFrame of spectral data (samples x wavelengths)
        Y: DataFrame of soil properties
        wavelengths: numpy array of wavelength values in nm
        meta: DataFrame of metadata columns
    """
    # Find all spectral columns
    spec_cols = [c for c in df.columns if c.startswith(spec_prefix)]
    spec_cols = sorted(spec_cols, key=lambda c: float(c.replace(spec_prefix, "")))

    # Extract wavelength values from column names
    wavelengths = np.array([float(c.replace(spec_prefix, "")) for c in spec_cols])

    # Find property columns that exist
    found_props = [p for p in property_cols if p in df.columns]
    missing_props = [p for p in property_cols if p not in df.columns]

    # Find metadata columns that exist
    found_meta = [m for m in meta_cols if m in df.columns]

    # Check for unclassified columns
    all_known = set(spec_cols + found_props + found_meta)
    unknown = [c for c in df.columns if c not in all_known]

    print(f"\n{'='*60}")
    print(f"COLUMN DETECTION SUMMARY")
    print(f"{'='*60}")
    print(f"  Spectral columns:   {len(spec_cols)}")
    if len(spec_cols) > 0:
        print(f"    Range: {wavelengths[0]:.0f} - {wavelengths[-1]:.0f} nm")
        diffs = np.diff(wavelengths)
        print(f"    Resolution: {np.median(diffs):.1f} nm (median step)")
        print(f"    Min step: {diffs.min():.1f} nm, Max step: {diffs.max():.1f} nm")
        if diffs.max() > 2 * np.median(diffs):
            gaps = np.where(diffs > 2 * np.median(diffs))[0]
            print(f"    Warning: {len(gaps)} spectral gap(s) detected:")
            for g in gaps[:5]:
                print(f"      Gap at {wavelengths[g]:.0f}-{wavelengths[g+1]:.0f} nm "
                      f"({diffs[g]:.0f} nm)")
    print(f"  Property columns:   {found_props}")
    if missing_props:
        print(f"    Warning - Not found: {missing_props}")
    print(f"  Metadata columns:   {found_meta}")
    if unknown:
        print(f"  Unclassified:       {unknown}")

    X = df[spec_cols].copy()
    Y = df[found_props].copy()
    meta = df[found_meta].copy() if found_meta else pd.DataFrame(index=df.index)

    return X, Y, wavelengths, meta, spec_cols


# =============================================================================
# 3. MISSING VALUE CHECK
# =============================================================================

def check_missing_values(X, Y, wavelengths):
    """
    Check for missing values in spectral and property data.
    Returns a boolean mask where True = sample is fully complete.
    """
    print(f"\n{'='*60}")
    print(f"MISSING VALUE ANALYSIS")
    print(f"{'='*60}")

    # Spectral data
    spec_missing_per_sample = X.isnull().sum(axis=1)
    n_spec_incomplete = (spec_missing_per_sample > 0).sum()
    print(f"  Spectra:")
    print(f"    Complete samples: {len(X) - n_spec_incomplete}/{len(X)}")
    if n_spec_incomplete > 0:
        print(f"    Warning: {n_spec_incomplete} samples have missing wavelengths")
        worst = spec_missing_per_sample.nlargest(3)
        for idx, count in worst.items():
            print(f"      Row {idx}: {count}/{len(wavelengths)} wavelengths missing")

    # Check for entire missing wavelength columns
    wl_missing = X.isnull().sum(axis=0)
    fully_missing_wl = (wl_missing == len(X)).sum()
    if fully_missing_wl > 0:
        print(f"    Warning: {fully_missing_wl} wavelength columns are entirely empty")

    # Property data
    print(f"  Properties:")
    for col in Y.columns:
        n_miss = Y[col].isnull().sum()
        pct = 100 * n_miss / len(Y)
        symbol = "OK" if n_miss == 0 else "!!"
        print(f"    [{symbol}] {col:>4s}: {n_miss:>4d} missing ({pct:>5.1f}%)")

    # Build clean mask (all spectra + all properties present)
    clean_mask = (spec_missing_per_sample == 0)
    for col in Y.columns:
        clean_mask &= Y[col].notnull()

    n_clean = clean_mask.sum()
    n_dropped = len(clean_mask) - n_clean
    print(f"\n  COMPLETE SAMPLES (all spectra + all properties):")
    print(f"    {n_clean}/{len(clean_mask)} samples ready")
    if n_dropped > 0:
        print(f"    {n_dropped} samples have at least one missing value")

    return clean_mask


# =============================================================================
# 4. ANOMALY CHECK
# =============================================================================

def check_anomalies(X, Y, wavelengths):
    """Check for negative reflectance, extreme values, constant spectra."""
    print(f"\n{'='*60}")
    print(f"ANOMALY CHECK")
    print(f"{'='*60}")

    # Reflectance range
    x_vals = X.values[~np.isnan(X.values)]
    print(f"  Spectral value range: [{x_vals.min():.4f}, {x_vals.max():.4f}]")
    if x_vals.min() < 0:
        n_neg = (X < 0).any(axis=1).sum()
        print(f"    Warning: {n_neg} samples contain negative values")
    if x_vals.max() > 100:
        print(f"    -> Values likely in absorbance units (not 0-1 reflectance)")
    elif x_vals.max() > 1:
        print(f"    -> Values likely in % reflectance or absorbance")
    else:
        print(f"    -> Values appear to be in 0-1 reflectance scale")

    # Near-constant spectra
    spec_std = X.std(axis=1)
    n_flat = (spec_std < 1e-6).sum()
    if n_flat > 0:
        print(f"  Warning: {n_flat} near-constant spectra (possible dead readings)")
    else:
        print(f"  OK: No constant spectra detected")

    # Property summary
    print(f"\n  PROPERTY SUMMARY STATISTICS:")
    print(f"  {'-'*56}")
    desc = Y.describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    desc.columns = ["n", "mean", "std", "min", "Q1", "median", "Q3", "max"]
    print(desc.round(2).to_string())


# =============================================================================
# 5. PLOT RAW SPECTRA COLOURED BY OC QUARTILE
# =============================================================================

def plot_spectra_by_property_quartile(X, Y, wavelengths, prop, out_dir):
    """
    Plot all raw spectra coloured by quartile of a target property.
    Shows whether spectral signatures differ across property ranges.
    """
    if prop not in Y.columns:
        print(f"  Warning: '{prop}' not found in properties, skipping")
        return

    mask = Y[prop].notnull() & X.notnull().all(axis=1)
    X_plot = X.loc[mask]
    prop_vals = Y.loc[mask, prop]

    # Quartiles
    try:
        q_labels = pd.qcut(prop_vals, q=4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    except ValueError:
        q_labels = pd.qcut(prop_vals.rank(method="first"), q=4,
                           labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])

    # Brown palette: lighter = low OC, darker = high OC (soil convention)
    colors = {
        "Q1 (low)":  "#D7CCC8",
        "Q2":        "#A1887F",
        "Q3":        "#6D4C41",
        "Q4 (high)": "#3E2723",
    }

    fig, axes = plt.subplots(1, 2, figsize=(16, 6),
                             gridspec_kw={"width_ratios": [3, 1]})

    # --- Left panel: individual spectra ---
    ax = axes[0]
    for label in ["Q1 (low)", "Q2", "Q3", "Q4 (high)"]:
        idx = q_labels == label
        subset = X_plot.loc[idx]
        for _, row in subset.iterrows():
            ax.plot(wavelengths, row.values, color=colors[label],
                    alpha=0.12, linewidth=0.3)

    # Quartile means on top
    for label in ["Q1 (low)", "Q2", "Q3", "Q4 (high)"]:
        idx = q_labels == label
        mean_spec = X_plot.loc[idx].mean(axis=0)
        q_range = f"{prop_vals[idx].min():.1f}-{prop_vals[idx].max():.1f}"
        ax.plot(wavelengths, mean_spec.values, color=colors[label],
                linewidth=2.5, label=f"{label}: {prop} = {q_range}")

    # Mark key absorption bands
    absorption_bands = {
        1400: "O-H\nstretching",
        1900: "H2O\ncombination",
        2200: "Al-OH\n/ clay",
    }
    ymin, ymax = ax.get_ylim()
    for wl, txt in absorption_bands.items():
        if wavelengths[0] <= wl <= wavelengths[-1]:
            ax.axvline(x=wl, color="#BDBDBD", linestyle=":", linewidth=1, alpha=0.7)
            ax.text(wl + 15, ymax * 0.92, txt, fontsize=7, color="#757575", va="top")

    ax.set_xlabel("Wavelength (nm)", fontsize=12)
    ax.set_ylabel("Spectral value", fontsize=12)
    ax.set_title(f"Raw vis-NIR spectra coloured by {prop} quartile  "
                 f"(n={mask.sum()})", fontsize=13, fontweight="bold")
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    ax.set_xlim(wavelengths[0], wavelengths[-1])
    ax.tick_params(labelsize=10)

    # --- Right panel: mean spectra with +/-1 std bands ---
    ax2 = axes[1]
    for label in ["Q1 (low)", "Q4 (high)"]:
        idx = q_labels == label
        mean_s = X_plot.loc[idx].mean(axis=0).values
        std_s = X_plot.loc[idx].std(axis=0).values
        ax2.plot(wavelengths, mean_s, color=colors[label], linewidth=2, label=label)
        ax2.fill_between(wavelengths, mean_s - std_s, mean_s + std_s,
                         color=colors[label], alpha=0.15)

    ax2.set_xlabel("Wavelength (nm)", fontsize=11)
    ax2.set_title(f"Q1 vs Q4 mean +/- std", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.set_xlim(wavelengths[0], wavelengths[-1])
    ax2.tick_params(labelsize=9)

    plt.tight_layout()
    fname = out_dir / f"raw_spectra_by_{prop}_quartile.png"
    fig.savefig(fname, dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {fname}")


# =============================================================================
# 6. PROPERTY DISTRIBUTIONS AND GAP ANALYSIS
# =============================================================================

def plot_property_distributions(Y, out_dir):
    """
    Histograms for each soil property. Sparse tails (<10th and >90th pctl)
    are highlighted in red -- these are the GAN augmentation targets.
    """
    props = Y.columns.tolist()
    n_props = len(props)
    n_cols = 3
    n_rows = (n_props + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4.5 * n_rows))
    axes = axes.flatten()

    for i, prop in enumerate(props):
        ax = axes[i]
        data = Y[prop].dropna()

        if len(data) == 0:
            ax.set_visible(False)
            continue

        # Histogram
        n_bins = min(40, max(10, len(data) // 10))
        n, bins, patches = ax.hist(data, bins=n_bins, color="#8D6E63",
                                   edgecolor="white", alpha=0.75, linewidth=0.5)

        # Colour sparse tails
        p10, p90 = np.percentile(data, [10, 90])
        for patch, left_edge in zip(patches, bins[:-1]):
            if left_edge < p10 or left_edge >= p90:
                patch.set_facecolor("#C62828")
                patch.set_alpha(0.85)

        # Quartile lines
        for q in np.percentile(data, [25, 50, 75]):
            ax.axvline(q, color="#1565C0", linestyle="--", linewidth=0.9, alpha=0.6)

        ax.set_xlabel(prop, fontsize=11)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title(f"{prop}  (n={len(data)})", fontsize=11, fontweight="bold")

        # Stats box
        stats = (f"mean={data.mean():.2f}\n"
                 f"std ={data.std():.2f}\n"
                 f"[{data.min():.1f}, {data.max():.1f}]")
        ax.text(0.96, 0.94, stats, transform=ax.transAxes, fontsize=7.5,
                va="top", ha="right", fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85))

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    # Legend
    legend_elements = [
        Line2D([0], [0], color="#8D6E63", lw=8, alpha=0.75,
               label="Well-represented range"),
        Line2D([0], [0], color="#C62828", lw=8, alpha=0.85,
               label="Sparse tails -- GAN targets (<P10, >P90)"),
        Line2D([0], [0], color="#1565C0", lw=1, linestyle="--",
               label="Quartile boundaries"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3,
               fontsize=10, bbox_to_anchor=(0.5, -0.01))

    plt.suptitle("Soil property distributions -- gap analysis for GAN augmentation",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / "property_distributions.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'property_distributions.png'}")


# =============================================================================
# 7. PCA OVERVIEW
# =============================================================================

def plot_pca_overview(X, Y, wavelengths, primary_prop, out_dir):
    """PCA on raw spectra, coloured by primary property."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    mask = X.notnull().all(axis=1)
    if primary_prop in Y.columns:
        mask &= Y[primary_prop].notnull()

    X_clean = X.loc[mask].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)

    pca = PCA(n_components=3)
    scores = pca.fit_transform(X_scaled)
    var = pca.explained_variance_ratio_ * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    if primary_prop in Y.columns:
        c = Y.loc[mask, primary_prop].values
        cmap = "YlOrBr_r"

        sc0 = axes[0].scatter(scores[:, 0], scores[:, 1], c=c, cmap=cmap,
                              s=18, alpha=0.6, edgecolors="none")
        plt.colorbar(sc0, ax=axes[0], label=primary_prop, shrink=0.8)

        axes[1].scatter(scores[:, 0], scores[:, 2], c=c, cmap=cmap,
                        s=18, alpha=0.6, edgecolors="none")
    else:
        axes[0].scatter(scores[:, 0], scores[:, 1], s=18, alpha=0.6,
                        color="#6D4C41", edgecolors="none")
        axes[1].scatter(scores[:, 0], scores[:, 2], s=18, alpha=0.6,
                        color="#6D4C41", edgecolors="none")

    axes[0].set_xlabel(f"PC1 ({var[0]:.1f}%)", fontsize=11)
    axes[0].set_ylabel(f"PC2 ({var[1]:.1f}%)", fontsize=11)
    axes[0].set_title("PC1 vs PC2", fontsize=12, fontweight="bold")

    axes[1].set_xlabel(f"PC1 ({var[0]:.1f}%)", fontsize=11)
    axes[1].set_ylabel(f"PC3 ({var[2]:.1f}%)", fontsize=11)
    axes[1].set_title("PC1 vs PC3", fontsize=12, fontweight="bold")

    plt.suptitle(f"PCA of raw spectra -- coloured by {primary_prop}",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "pca_overview.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'pca_overview.png'}")

    print(f"\n  PCA variance explained:")
    for i in range(3):
        print(f"    PC{i+1}: {var[i]:.1f}%")
    print(f"    Cumulative: {var[:3].sum():.1f}%")


# =============================================================================
# 8. SPECTRAL CORRELATION WITH PROPERTIES
# =============================================================================

def plot_spectral_correlation(X, Y, wavelengths, out_dir):
    """Pearson r between each wavelength and each soil property."""

    prop_colors = {
        "OC":  "#3E2723",
        "P":   "#1565C0",
        "K":   "#2E7D32",
        "PH":  "#6A1B9A",
        "Mg":  "#00838F",
        "Ca":  "#EF6C00",
        "Na":  "#C62828",
        "MC":  "#4E342E",
        "CEC": "#AD1457",
    }
    fallback = ["#455A64", "#827717", "#00695C", "#37474F"]

    fig, ax = plt.subplots(figsize=(14, 5))

    for i, prop in enumerate(Y.columns):
        mask = Y[prop].notnull() & X.notnull().all(axis=1)
        if mask.sum() < 10:
            print(f"  Warning: Skipping {prop}: only {mask.sum()} complete samples")
            continue

        corr = X.loc[mask].corrwith(Y.loc[mask, prop])
        color = prop_colors.get(prop, fallback[i % len(fallback)])
        ax.plot(wavelengths, corr.values, label=prop, color=color, linewidth=1.3)

    ax.axhline(0, color="#BDBDBD", linewidth=0.5)
    ax.set_xlabel("Wavelength (nm)", fontsize=12)
    ax.set_ylabel("Pearson r", fontsize=12)
    ax.set_title("Wavelength-wise correlation with soil properties",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, ncol=3, loc="lower right")
    ax.set_xlim(wavelengths[0], wavelengths[-1])
    ax.set_ylim(-1, 1)
    ax.tick_params(labelsize=10)

    plt.tight_layout()
    fig.savefig(out_dir / "spectral_correlation.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'spectral_correlation.png'}")


# =============================================================================
# 9. INTER-PROPERTY CORRELATION MATRIX
# =============================================================================

def plot_property_correlation(Y, out_dir):
    """Heatmap of correlations between soil properties."""
    corr = Y.corr()

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

    props = corr.columns.tolist()
    ax.set_xticks(range(len(props)))
    ax.set_yticks(range(len(props)))
    ax.set_xticklabels(props, fontsize=10, rotation=45, ha="right")
    ax.set_yticklabels(props, fontsize=10)

    for i in range(len(props)):
        for j in range(len(props)):
            val = corr.values[i, j]
            color = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color=color)

    plt.colorbar(im, ax=ax, label="Pearson r", shrink=0.8)
    ax.set_title("Inter-property correlation matrix", fontsize=13, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_dir / "property_correlation_matrix.png",
                dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'property_correlation_matrix.png'}")


# =============================================================================
# 10. SAVE CLEAN DATA FOR STEP 2
# =============================================================================

def save_clean_data(X, Y, wavelengths, meta, clean_mask):
    """Save separated and cleaned data for Step 2."""
    data_dir = Path("data/processed")
    data_dir.mkdir(parents=True, exist_ok=True)

    X_clean = X.loc[clean_mask]
    Y_clean = Y.loc[clean_mask]
    meta_clean = meta.loc[clean_mask] if len(meta.columns) > 0 else None

    np.save(data_dir / "wavelengths.npy", wavelengths)
    X_clean.to_csv(data_dir / "spectra_clean.csv", index=True)
    Y_clean.to_csv(data_dir / "properties_clean.csv", index=True)
    if meta_clean is not None:
        meta_clean.to_csv(data_dir / "metadata_clean.csv", index=True)

    print(f"\n{'='*60}")
    print(f"SAVED CLEAN DATA FOR STEP 2")
    print(f"{'='*60}")
    print(f"  data/processed/spectra_clean.csv     -> {X_clean.shape}")
    print(f"  data/processed/properties_clean.csv  -> {Y_clean.shape}")
    print(f"  data/processed/wavelengths.npy       -> {len(wavelengths)} bands")
    if meta_clean is not None:
        print(f"  data/processed/metadata_clean.csv    -> {meta_clean.shape}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  STEP 1 -- Load, Inspect, and Explore Vis-NIR Spectral Data")
    print("=" * 70)

    # 1. Load
    df = load_data(CSV_PATH)

    # 2. Separate columns
    X, Y, wavelengths, meta, spec_cols = separate_columns(
        df, META_COLS, PROPERTY_COLS, SPEC_PREFIX
    )

    if len(wavelengths) == 0:
        print("\nERROR: No spectral columns detected!")
        print(f"  Looking for columns starting with '{SPEC_PREFIX}'")
        print(f"  Your columns: {df.columns[:15].tolist()} ...")
        return

    # 3. Missing values
    clean_mask = check_missing_values(X, Y, wavelengths)

    # 4. Anomalies
    check_anomalies(X, Y, wavelengths)

    # --- FIGURES ---
    print(f"\n{'='*60}")
    print(f"GENERATING FIGURES")
    print(f"{'='*60}")

    # 5. Spectra by OC quartile
    plot_spectra_by_property_quartile(X, Y, wavelengths, PRIMARY_PROP, OUT_DIR)

    # 6. Property distributions
    plot_property_distributions(Y, OUT_DIR)

    # 7. PCA
    plot_pca_overview(X, Y, wavelengths, PRIMARY_PROP, OUT_DIR)

    # 8. Spectral correlation
    plot_spectral_correlation(X, Y, wavelengths, OUT_DIR)

    # 9. Property inter-correlation
    plot_property_correlation(Y, OUT_DIR)

    # 10. Save clean data
    save_clean_data(X, Y, wavelengths, meta, clean_mask)

    # Summary
    print(f"\n{'='*70}")
    print(f"  STEP 1 COMPLETE")
    print(f"{'='*70}")
    print(f"  Total samples:   {len(df)}")
    print(f"  Clean samples:   {clean_mask.sum()}  (ready for Step 2)")
    print(f"  Spectral bands:  {len(wavelengths)}  "
          f"({wavelengths[0]:.0f}-{wavelengths[-1]:.0f} nm)")
    print(f"  Properties:      {Y.columns.tolist()}")
    print(f"  Figures saved:   {OUT_DIR}/")
    print(f"")
    print(f"  NEXT STEPS:")
    print(f"    1. Check the gap analysis plot -> identify sparse property tails")
    print(f"    2. Check PCA plot -> flag any outlier clusters")
    print(f"    3. Check spectral correlation -> confirm spectral sensitivity")
    print(f"    4. Run Step 2: preprocessing (SNV, SG, derivatives)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
