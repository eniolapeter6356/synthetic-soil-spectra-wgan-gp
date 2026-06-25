"""
=============================================================================
STEP 2 — Spectral Preprocessing Pipeline
=============================================================================
Thesis: Generative AI for Synthetic Soil Spectral Library Expansion
         in Contamination Monitoring

Input:  soil_data.csv (raw) OR data/processed/ from Step 1
Output: Preprocessed spectra + train/test splits ready for Step 3

Pipeline (configurable — toggle each stage on/off):
  1. Remove flagged outliers (from Step 1b, optional)
  2. Trim spectral edges (noisy detector boundaries)
  3. Savitzky-Golay smoothing
  4. Standard Normal Variate (SNV) scatter correction
  5. First or second derivative (optional)
  6. Mean-centering
  7. Stratified train/test split by binned OC

Each stage produces before/after comparison plots for thesis figures.
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from scipy.signal import savgol_filter
from scipy import stats as sp_stats
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG
# =============================================================================

# --- Input ---
CSV_PATH = "soil_data.csv"          # Raw data (used if Step 1 output not found)
STEP1_DIR = Path("data/processed")  # Step 1 output directory

META_COLS = ["idx", "Fcode", "CODE"]
PROPERTY_COLS = ["PH", "OC", "P", "K", "Mg", "Ca", "Na", "MC", "CEC"]
PRIMARY_PROP = "OC"
SPEC_PREFIX = "spc."

# --- Outlier removal (optional) ---
REMOVE_OUTLIERS = True
OUTLIER_FILE = Path("figures/step1b_eda/flagged_outliers.csv")  # From Step 1b

# --- Spectral trimming ---
TRIM_SPECTRA = True
TRIM_LOW_NM = 400    # Remove noisy UV edge (305-400 hurts OC prediction)
TRIM_HIGH_NM = 1700  # Keep full range (data ends at 1700 nm)

# --- Detrend (NEW — removes linear baseline per spectrum) ---
APPLY_DETREND = True  # Best single improvement: OC R2 0.53 -> 0.68

# --- Savitzky-Golay smoothing ---
APPLY_SG = False       # SG adds no value on top of detrend+SNV for this data
SG_WINDOW = 11       # Must be odd
SG_POLYORDER = 2     # Polynomial order (2 is standard for soil spectra)

# --- Scatter correction ---
APPLY_SNV = True     # Standard Normal Variate

# --- Derivatives ---
APPLY_DERIVATIVE = False   # Derivatives HURT this data (tested in Step 2b)
DERIVATIVE_ORDER = 1       # 1 = first derivative, 2 = second
DERIV_SG_WINDOW = 15       # SG window for derivative (wider to reduce noise)
DERIV_SG_POLY = 2

# --- Mean centering ---
APPLY_MEAN_CENTER = False  # No effect on top of SNV (tested in Step 2b)

# --- Train/test split ---
TEST_SIZE = 0.2           # 20% test
STRATIFY_BINS = 5         # Number of OC bins for stratification
RANDOM_STATE = 42

# --- Output ---
OUT_DIR = Path("figures/step2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_OUT = Path("data/preprocessed")
DATA_OUT.mkdir(parents=True, exist_ok=True)

DPI = 300


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data(csv_path, step1_dir, meta_cols, property_cols, spec_prefix):
    """Load from Step 1 output if available, otherwise from raw CSV."""
    if (step1_dir / "spectra_clean.csv").exists():
        print(f"Loading from Step 1 output: {step1_dir}/")
        X = pd.read_csv(step1_dir / "spectra_clean.csv", index_col=0)
        Y = pd.read_csv(step1_dir / "properties_clean.csv", index_col=0)
        wavelengths = np.load(step1_dir / "wavelengths.npy")
        meta = None
        if (step1_dir / "metadata_clean.csv").exists():
            meta = pd.read_csv(step1_dir / "metadata_clean.csv", index_col=0)
    else:
        print(f"Step 1 output not found. Loading raw CSV: {csv_path}")
        df = pd.read_csv(csv_path)

        spec_cols = sorted(
            [c for c in df.columns if c.startswith(spec_prefix)],
            key=lambda c: float(c.replace(spec_prefix, ""))
        )
        wavelengths = np.array([float(c.replace(spec_prefix, "")) for c in spec_cols])
        found_props = [p for p in property_cols if p in df.columns]
        found_meta = [m for m in meta_cols if m in df.columns]

        X = df[spec_cols].copy()
        Y = df[found_props].copy()
        meta = df[found_meta].copy() if found_meta else None

        # Drop rows with any missing spectra or properties
        complete = X.notnull().all(axis=1)
        for col in Y.columns:
            complete &= Y[col].notnull()
        X = X.loc[complete]
        Y = Y.loc[complete]
        if meta is not None:
            meta = meta.loc[complete]

    print(f"  Samples: {len(X)}")
    print(f"  Spectral bands: {len(wavelengths)} "
          f"({wavelengths[0]:.0f}-{wavelengths[-1]:.0f} nm)")
    print(f"  Properties: {Y.columns.tolist()}")

    return X, Y, wavelengths, meta


# =============================================================================
# PREPROCESSING FUNCTIONS
# =============================================================================

def remove_outliers(X, Y, meta, outlier_file):
    """Remove outliers flagged in Step 1b."""
    if not outlier_file.exists():
        print("  Outlier file not found, skipping removal")
        return X, Y, meta, 0

    flagged = pd.read_csv(outlier_file)
    if "row_index" not in flagged.columns:
        print("  Outlier file missing 'row_index' column, skipping")
        return X, Y, meta, 0

    outlier_indices = flagged["row_index"].values
    # Match by position index
    mask = ~X.index.isin(outlier_indices)
    n_removed = (~mask).sum()

    X = X.loc[mask]
    Y = Y.loc[mask]
    if meta is not None:
        meta = meta.loc[mask]

    print(f"  Removed {n_removed} flagged outliers")
    return X, Y, meta, n_removed


def trim_spectral_edges(X, wavelengths, low_nm, high_nm):
    """Remove noisy wavelengths at detector boundaries."""
    mask = (wavelengths >= low_nm) & (wavelengths <= high_nm)
    n_removed = (~mask).sum()

    wavelengths_trimmed = wavelengths[mask]
    col_mask = [c for c, m in zip(X.columns, mask) if m]
    X_trimmed = X[col_mask].copy()

    print(f"  Trimmed to {low_nm}-{high_nm} nm: "
          f"{len(wavelengths_trimmed)} bands (removed {n_removed})")

    return X_trimmed, wavelengths_trimmed


def apply_snv(X):
    """
    Standard Normal Variate (SNV) scatter correction.
    Each spectrum is centred and scaled by its own mean and std.
    Removes multiplicative scatter effects from particle size variation.
    """
    X_vals = X.values.astype(float)
    means = X_vals.mean(axis=1, keepdims=True)
    stds = X_vals.std(axis=1, keepdims=True)

    # Prevent division by zero
    stds[stds < 1e-10] = 1.0

    X_snv = (X_vals - means) / stds

    print(f"  SNV applied: each spectrum centred and scaled by its own stats")
    return pd.DataFrame(X_snv, index=X.index, columns=X.columns)


def apply_detrend(X, wavelengths):
    """
    Remove linear baseline trend per spectrum.
    Fits a 1st-order polynomial (line) to each spectrum and subtracts it.
    This removes the overall slope caused by scatter variation and UV noise,
    while preserving absorption features.

    Step 2b testing showed this is the single most impactful preprocessing
    step for this dataset: OC R2 improved from 0.53 to 0.68.
    """
    X_vals = X.values.astype(float)
    X_detrended = np.zeros_like(X_vals)

    for i in range(len(X_vals)):
        coef = np.polyfit(wavelengths, X_vals[i], 1)
        baseline = np.polyval(coef, wavelengths)
        X_detrended[i] = X_vals[i] - baseline

    print(f"  Detrend applied: linear baseline removed per spectrum")
    return pd.DataFrame(X_detrended, index=X.index, columns=X.columns)


def apply_savgol(X, window, polyorder):
    """
    Savitzky-Golay smoothing applied row-wise (per spectrum).
    Reduces high-frequency noise while preserving spectral shape.
    """
    X_vals = X.values.astype(float)
    X_smooth = savgol_filter(X_vals, window_length=window,
                             polyorder=polyorder, axis=1)

    print(f"  Savitzky-Golay smoothing: window={window}, polyorder={polyorder}")
    return pd.DataFrame(X_smooth, index=X.index, columns=X.columns)


def apply_derivative(X, wavelengths, order, window, polyorder):
    """
    Savitzky-Golay derivative (1st or 2nd order).
    Enhances subtle spectral features, removes baseline offset (1st)
    or slope (2nd). Uses wider SG window to control noise amplification.
    """
    X_vals = X.values.astype(float)

    # Compute wavelength spacing for proper derivative scaling
    delta = np.median(np.diff(wavelengths))

    X_deriv = savgol_filter(
        X_vals, window_length=window, polyorder=polyorder,
        deriv=order, delta=delta, axis=1
    )

    ordinal = {1: "1st", 2: "2nd"}.get(order, f"{order}th")
    print(f"  {ordinal} derivative: SG window={window}, polyorder={polyorder}, "
          f"delta={delta:.1f} nm")

    return pd.DataFrame(X_deriv, index=X.index, columns=X.columns)


def apply_mean_centering(X):
    """
    Subtract the global mean spectrum.
    After this, each wavelength has zero mean across all samples.
    """
    mean_spectrum = X.mean(axis=0)
    X_centered = X - mean_spectrum

    print(f"  Mean-centred: global mean spectrum subtracted")
    return X_centered, mean_spectrum


# =============================================================================
# STRATIFIED TRAIN/TEST SPLIT
# =============================================================================

def stratified_split(X, Y, meta, primary_prop, n_bins, test_size, random_state):
    """
    Stratified split based on binned primary property (OC).
    Ensures sparse tails are represented in both train and test sets.
    """
    if primary_prop not in Y.columns:
        print(f"  Warning: '{primary_prop}' not found, using random split")
        idx_train, idx_test = train_test_split(
            X.index, test_size=test_size, random_state=random_state
        )
    else:
        prop_vals = Y[primary_prop].values

        # Create bins, handling edge cases with duplicates
        try:
            bins = pd.qcut(prop_vals, q=n_bins, labels=False, duplicates="drop")
        except ValueError:
            bins = pd.cut(prop_vals, bins=n_bins, labels=False)

        # If bins still fail, fall back to percentile-based
        if bins is None or np.isnan(bins).all():
            bins = np.digitize(
                prop_vals,
                np.percentile(prop_vals, np.linspace(0, 100, n_bins + 1)[1:-1])
            )

        idx_train, idx_test = train_test_split(
            X.index, test_size=test_size, random_state=random_state,
            stratify=bins
        )

    X_train = X.loc[idx_train]
    X_test = X.loc[idx_test]
    Y_train = Y.loc[idx_train]
    Y_test = Y.loc[idx_test]
    meta_train = meta.loc[idx_train] if meta is not None else None
    meta_test = meta.loc[idx_test] if meta is not None else None

    print(f"\n  TRAIN/TEST SPLIT (stratified by binned {primary_prop}):")
    print(f"    Train: {len(X_train)} samples ({100*(1-test_size):.0f}%)")
    print(f"    Test:  {len(X_test)} samples ({100*test_size:.0f}%)")

    # Verify stratification
    if primary_prop in Y.columns:
        print(f"\n    Stratification check ({primary_prop}):")
        print(f"      {'':>12s}  {'Train':>8s}  {'Test':>8s}  {'All':>8s}")
        for stat_name, fn in [("mean", np.mean), ("std", np.std),
                               ("min", np.min), ("max", np.max)]:
            v_train = fn(Y_train[primary_prop])
            v_test = fn(Y_test[primary_prop])
            v_all = fn(Y[primary_prop])
            print(f"      {stat_name:>12s}  {v_train:>8.2f}  {v_test:>8.2f}  {v_all:>8.2f}")

        # KS test: train vs test should not differ significantly
        ks_stat, ks_p = sp_stats.ks_2samp(
            Y_train[primary_prop], Y_test[primary_prop]
        )
        status = "PASS" if ks_p > 0.05 else "WARNING"
        print(f"\n    KS test (train vs test): stat={ks_stat:.4f}, "
              f"p={ks_p:.4f} [{status}]")

    return (X_train, X_test, Y_train, Y_test, meta_train, meta_test)


# =============================================================================
# DIAGNOSTIC PLOTS
# =============================================================================

def plot_preprocessing_comparison(X_raw, X_processed, wavelengths_raw,
                                  wavelengths_proc, Y, primary_prop,
                                  stage_name, out_dir, n_spectra=100):
    """
    Side-by-side comparison: raw vs processed spectra.
    Shows a random subset coloured by primary property.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # Sample indices
    n_show = min(n_spectra, len(X_raw))
    np.random.seed(42)
    show_idx = np.random.choice(X_raw.index, n_show, replace=False)

    # Colour by property
    if primary_prop in Y.columns:
        prop_vals = Y.loc[show_idx, primary_prop].values
        norm = plt.Normalize(prop_vals.min(), prop_vals.max())
        cmap = plt.cm.YlOrBr_r
    else:
        prop_vals = None

    for panel, (ax, X_plot, wl, title) in enumerate(zip(
        axes,
        [X_raw, X_processed],
        [wavelengths_raw, wavelengths_proc],
        ["Before", f"After {stage_name}"]
    )):
        for j, idx in enumerate(show_idx):
            if idx in X_plot.index:
                vals = X_plot.loc[idx].values
                if prop_vals is not None:
                    color = cmap(norm(prop_vals[j]))
                else:
                    color = "#8D6E63"
                ax.plot(wl[:len(vals)], vals, color=color, alpha=0.25,
                        linewidth=0.4)

        ax.set_xlabel("Wavelength (nm)", fontsize=11)
        ax.set_ylabel("Spectral value", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlim(wl[0], wl[-1])
        ax.tick_params(labelsize=9)

    if prop_vals is not None:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        plt.colorbar(sm, ax=axes, label=primary_prop, shrink=0.8,
                     aspect=30, pad=0.02)

    plt.suptitle(
        f"Preprocessing: {stage_name}  (n={n_show} spectra shown)",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()

    fname = out_dir / f"comparison_{stage_name.lower().replace(' ', '_')}.png"
    fig.savefig(fname, dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {fname}")


def plot_mean_spectrum_stages(stage_data, out_dir):
    """
    Overlay mean spectra from each preprocessing stage.
    Shows cumulative effect of the pipeline.
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    colors = ["#BDBDBD", "#A1887F", "#6D4C41", "#3E2723", "#C62828", "#1565C0"]
    for i, (name, X_stage, wl) in enumerate(stage_data):
        mean_spec = X_stage.mean(axis=0).values
        color = colors[i % len(colors)]
        ax.plot(wl, mean_spec, color=color, linewidth=1.8, label=name, alpha=0.85)

    ax.set_xlabel("Wavelength (nm)", fontsize=12)
    ax.set_ylabel("Spectral value", fontsize=12)
    ax.set_title("Mean spectrum at each preprocessing stage",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="best")
    ax.tick_params(labelsize=10)

    plt.tight_layout()
    fig.savefig(out_dir / "mean_spectrum_stages.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'mean_spectrum_stages.png'}")


def plot_split_distributions(Y_train, Y_test, primary_prop, out_dir):
    """
    Overlaid histograms of train vs test for the primary property.
    Visual confirmation that stratification worked.
    """
    if primary_prop not in Y_train.columns:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram overlay
    ax = axes[0]
    bins = np.linspace(
        min(Y_train[primary_prop].min(), Y_test[primary_prop].min()),
        max(Y_train[primary_prop].max(), Y_test[primary_prop].max()),
        35
    )
    ax.hist(Y_train[primary_prop], bins=bins, alpha=0.6, color="#6D4C41",
            edgecolor="white", linewidth=0.4, label=f"Train (n={len(Y_train)})",
            density=True)
    ax.hist(Y_test[primary_prop], bins=bins, alpha=0.6, color="#C62828",
            edgecolor="white", linewidth=0.4, label=f"Test (n={len(Y_test)})",
            density=True)
    ax.set_xlabel(primary_prop, fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(f"{primary_prop} distribution: train vs test",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.tick_params(labelsize=9)

    # QQ plot: train vs test quantiles
    ax = axes[1]
    n_quantiles = min(len(Y_train), len(Y_test), 100)
    quantiles = np.linspace(0, 100, n_quantiles)
    q_train = np.percentile(Y_train[primary_prop], quantiles)
    q_test = np.percentile(Y_test[primary_prop], quantiles)

    ax.scatter(q_train, q_test, s=20, color="#6D4C41", alpha=0.6, edgecolors="none")
    lims = [min(q_train.min(), q_test.min()), max(q_train.max(), q_test.max())]
    ax.plot(lims, lims, "--", color="#C62828", linewidth=1, alpha=0.7)

    ax.set_xlabel(f"Train {primary_prop} quantiles", fontsize=11)
    ax.set_ylabel(f"Test {primary_prop} quantiles", fontsize=11)
    ax.set_title("QQ plot: train vs test", fontsize=12, fontweight="bold")
    ax.set_aspect("equal")
    ax.tick_params(labelsize=9)

    plt.tight_layout()
    fig.savefig(out_dir / "split_distribution_check.png",
                dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'split_distribution_check.png'}")


def plot_pca_before_after(X_raw, X_proc, Y, wavelengths_raw, wavelengths_proc,
                           primary_prop, out_dir):
    """
    PCA on raw vs preprocessed spectra side-by-side.
    Shows whether preprocessing improves spectral structure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, X_plot, wl, title in zip(
        axes,
        [X_raw, X_proc],
        [wavelengths_raw, wavelengths_proc],
        ["PCA on raw spectra", "PCA on preprocessed spectra"]
    ):
        mask = X_plot.notnull().all(axis=1)
        if primary_prop in Y.columns:
            mask &= Y[primary_prop].notnull()

        X_pca = X_plot.loc[mask].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_pca)

        pca = PCA(n_components=2)
        scores = pca.fit_transform(X_scaled)
        var = pca.explained_variance_ratio_ * 100

        if primary_prop in Y.columns:
            c = Y.loc[mask, primary_prop].values
            sc = ax.scatter(scores[:, 0], scores[:, 1], c=c, cmap="YlOrBr_r",
                            s=14, alpha=0.5, edgecolors="none")
            plt.colorbar(sc, ax=ax, label=primary_prop, shrink=0.8)
        else:
            ax.scatter(scores[:, 0], scores[:, 1], s=14, alpha=0.5,
                       color="#6D4C41", edgecolors="none")

        ax.set_xlabel(f"PC1 ({var[0]:.1f}%)", fontsize=11)
        ax.set_ylabel(f"PC2 ({var[1]:.1f}%)", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.tick_params(labelsize=9)

    plt.suptitle(
        "Effect of preprocessing on spectral PCA structure",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    fig.savefig(out_dir / "pca_before_after.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'pca_before_after.png'}")


# =============================================================================
# SAVE OUTPUTS
# =============================================================================

def save_outputs(X_train, X_test, Y_train, Y_test, wavelengths,
                 meta_train, meta_test, mean_spectrum, pipeline_config,
                 data_out):
    """Save all preprocessed data and pipeline configuration."""

    np.save(data_out / "wavelengths_preprocessed.npy", wavelengths)
    X_train.to_csv(data_out / "X_train.csv")
    X_test.to_csv(data_out / "X_test.csv")
    Y_train.to_csv(data_out / "Y_train.csv")
    Y_test.to_csv(data_out / "Y_test.csv")

    if meta_train is not None:
        meta_train.to_csv(data_out / "meta_train.csv")
    if meta_test is not None:
        meta_test.to_csv(data_out / "meta_test.csv")

    if mean_spectrum is not None:
        np.save(data_out / "mean_spectrum.npy", mean_spectrum.values)

    # Save pipeline config for reproducibility
    config_df = pd.DataFrame([pipeline_config])
    config_df.to_csv(data_out / "preprocessing_config.csv", index=False)

    print(f"\n{'='*60}")
    print(f"SAVED PREPROCESSED DATA")
    print(f"{'='*60}")
    print(f"  {data_out}/X_train.csv          -> {X_train.shape}")
    print(f"  {data_out}/X_test.csv           -> {X_test.shape}")
    print(f"  {data_out}/Y_train.csv          -> {Y_train.shape}")
    print(f"  {data_out}/Y_test.csv           -> {Y_test.shape}")
    print(f"  {data_out}/wavelengths_preprocessed.npy -> {len(wavelengths)} bands")
    print(f"  {data_out}/preprocessing_config.csv")


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main():
    print("=" * 70)
    print("  STEP 2 -- Spectral Preprocessing Pipeline")
    print("=" * 70)

    # --- Load data ---
    X, Y, wavelengths, meta = load_data(
        CSV_PATH, STEP1_DIR, META_COLS, PROPERTY_COLS, SPEC_PREFIX
    )

    # Store raw copies for comparison plots
    X_raw = X.copy()
    wl_raw = wavelengths.copy()

    # Track preprocessing stages for the overview plot
    stage_data = [("0. Raw", X.copy(), wavelengths.copy())]

    # --- Pipeline ---
    pipeline_config = {
        "n_samples_input": len(X),
        "n_bands_input": len(wavelengths),
        "wl_range_input": f"{wavelengths[0]:.0f}-{wavelengths[-1]:.0f}",
    }

    # STAGE 0: Remove outliers
    if REMOVE_OUTLIERS:
        print(f"\n--- Stage 0: Outlier Removal ---")
        X, Y, meta, n_removed = remove_outliers(X, Y, meta, OUTLIER_FILE)
        pipeline_config["outliers_removed"] = n_removed
        # Update raw reference to match
        X_raw = X_raw.loc[X.index]

    # STAGE 1: Trim spectral edges
    if TRIM_SPECTRA:
        print(f"\n--- Stage 1: Spectral Trimming ---")
        X, wavelengths = trim_spectral_edges(X, wavelengths, TRIM_LOW_NM, TRIM_HIGH_NM)
        stage_data.append(("1. Trimmed", X.copy(), wavelengths.copy()))
        pipeline_config["trim_low_nm"] = TRIM_LOW_NM
        pipeline_config["trim_high_nm"] = TRIM_HIGH_NM

    # STAGE 2: Savitzky-Golay smoothing
    if APPLY_SG:
        print(f"\n--- Stage 2: Savitzky-Golay Smoothing ---")
        X_before_sg = X.copy()
        X = apply_savgol(X, SG_WINDOW, SG_POLYORDER)
        stage_data.append(("2. SG smoothed", X.copy(), wavelengths.copy()))
        pipeline_config["sg_window"] = SG_WINDOW
        pipeline_config["sg_polyorder"] = SG_POLYORDER

        # Comparison plot
        plot_preprocessing_comparison(
            X_before_sg, X, wavelengths, wavelengths, Y,
            PRIMARY_PROP, "SG smoothing", OUT_DIR
        )

    # STAGE 2b: Detrend (linear baseline removal)
    if APPLY_DETREND:
        print(f"\n--- Stage 2b: Linear Detrend ---")
        X_before_detrend = X.copy()
        X = apply_detrend(X, wavelengths)
        stage_data.append(("2b. Detrended", X.copy(), wavelengths.copy()))
        pipeline_config["detrend"] = True

        plot_preprocessing_comparison(
            X_before_detrend, X, wavelengths, wavelengths, Y,
            PRIMARY_PROP, "Detrend", OUT_DIR
        )

    # STAGE 3: SNV scatter correction
    if APPLY_SNV:
        print(f"\n--- Stage 3: Standard Normal Variate (SNV) ---")
        X_before_snv = X.copy()
        X = apply_snv(X)
        stage_data.append(("3. SNV", X.copy(), wavelengths.copy()))
        pipeline_config["snv"] = True

        plot_preprocessing_comparison(
            X_before_snv, X, wavelengths, wavelengths, Y,
            PRIMARY_PROP, "SNV correction", OUT_DIR
        )

    # STAGE 4: Derivative (optional)
    if APPLY_DERIVATIVE:
        print(f"\n--- Stage 4: Derivative (order={DERIVATIVE_ORDER}) ---")
        X_before_deriv = X.copy()
        X = apply_derivative(X, wavelengths, DERIVATIVE_ORDER,
                             DERIV_SG_WINDOW, DERIV_SG_POLY)
        ordinal = {1: "1st", 2: "2nd"}.get(DERIVATIVE_ORDER, f"{DERIVATIVE_ORDER}th")
        stage_data.append((f"4. {ordinal} deriv", X.copy(), wavelengths.copy()))
        pipeline_config["derivative_order"] = DERIVATIVE_ORDER
        pipeline_config["deriv_sg_window"] = DERIV_SG_WINDOW

        plot_preprocessing_comparison(
            X_before_deriv, X, wavelengths, wavelengths, Y,
            PRIMARY_PROP, f"{ordinal} derivative", OUT_DIR
        )

    # STAGE 5: Mean centering
    mean_spectrum = None
    if APPLY_MEAN_CENTER:
        print(f"\n--- Stage 5: Mean Centering ---")
        X, mean_spectrum = apply_mean_centering(X)
        stage_data.append(("5. Mean-centred", X.copy(), wavelengths.copy()))
        pipeline_config["mean_centered"] = True

    # --- Summary of preprocessed data ---
    X_processed = X.copy()
    wl_processed = wavelengths.copy()

    print(f"\n{'='*60}")
    print(f"PREPROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"  Samples:  {len(X_processed)}")
    print(f"  Bands:    {len(wl_processed)} "
          f"({wl_processed[0]:.0f}-{wl_processed[-1]:.0f} nm)")
    print(f"  Pipeline: ", end="")
    steps_applied = []
    if REMOVE_OUTLIERS:
        steps_applied.append("outlier removal")
    if TRIM_SPECTRA:
        steps_applied.append("trim")
    if APPLY_SG:
        steps_applied.append("SG smoothing")
    if APPLY_DETREND:
        steps_applied.append("detrend")
    if APPLY_SNV:
        steps_applied.append("SNV")
    if APPLY_DERIVATIVE:
        steps_applied.append(f"{DERIVATIVE_ORDER}st/nd derivative")
    if APPLY_MEAN_CENTER:
        steps_applied.append("mean-centre")
    print(" -> ".join(steps_applied))

    # --- Overview plot: mean spectrum at each stage ---
    print(f"\n--- Generating overview plots ---")
    plot_mean_spectrum_stages(stage_data, OUT_DIR)

    # --- PCA before vs after ---
    # Trim raw to same samples for fair comparison
    X_raw_matched = X_raw.loc[X_processed.index]
    plot_pca_before_after(
        X_raw_matched, X_processed, Y, wl_raw, wl_processed,
        PRIMARY_PROP, OUT_DIR
    )

    # --- Train/test split ---
    print(f"\n--- Stage 6: Train/Test Split ---")
    X_train, X_test, Y_train, Y_test, meta_train, meta_test = stratified_split(
        X_processed, Y, meta, PRIMARY_PROP, STRATIFY_BINS,
        TEST_SIZE, RANDOM_STATE
    )

    pipeline_config["n_train"] = len(X_train)
    pipeline_config["n_test"] = len(X_test)
    pipeline_config["test_size"] = TEST_SIZE
    pipeline_config["stratify_bins"] = STRATIFY_BINS
    pipeline_config["random_state"] = RANDOM_STATE
    pipeline_config["n_bands_output"] = len(wl_processed)
    pipeline_config["wl_range_output"] = (
        f"{wl_processed[0]:.0f}-{wl_processed[-1]:.0f}"
    )

    # Split distribution check
    plot_split_distributions(Y_train, Y_test, PRIMARY_PROP, OUT_DIR)

    # --- Save everything ---
    save_outputs(
        X_train, X_test, Y_train, Y_test, wl_processed,
        meta_train, meta_test, mean_spectrum, pipeline_config,
        DATA_OUT
    )

    # Final summary
    print(f"\n{'='*70}")
    print(f"  STEP 2 COMPLETE")
    print(f"{'='*70}")
    print(f"  Train set: {X_train.shape}  ({DATA_OUT}/X_train.csv)")
    print(f"  Test set:  {X_test.shape}  ({DATA_OUT}/X_test.csv)")
    print(f"  Config:    {DATA_OUT}/preprocessing_config.csv")
    print(f"  Figures:   {OUT_DIR}/")
    print(f"")
    print(f"  NEXT STEPS:")
    print(f"    Step 3: Train baseline PLSR + RF on X_train/Y_train")
    print(f"    Step 4: Build and train conditional WGAN-GP on X_train")
    print(f"")
    print(f"  NOTE: The test set (X_test, Y_test) is HELD OUT and must")
    print(f"  NEVER be used for GAN training or augmentation. It is only")
    print(f"  for final model evaluation in Step 6.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
