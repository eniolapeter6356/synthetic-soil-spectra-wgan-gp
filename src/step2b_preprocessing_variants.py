"""
=============================================================================
STEP 2b — Preprocessing Variant Comparison
=============================================================================
Your baseline results show:
  OC: R2=0.61 (fair)    — limited by 305-1700nm range (missing 1900-2200nm)
  P:  R2=0.07-0.27 (poor) — P has weak direct spectral signal
  K:  R2=0.16-0.38 (poor) — K has weak direct spectral signal

This script tests multiple preprocessing pipelines to find the best one.
It also tests whether keeping the full 305-1700 nm range (vs trimming)
and whether first derivatives help for your specific data.

Runs a quick PLSR evaluation (5-fold CV) for each variant.
Pick the best variant, then re-run Step 2 with those settings.
=============================================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG
# =============================================================================

CSV_PATH = "soil_data.csv"
META_COLS = ["idx", "Fcode", "CODE"]
PROPERTY_COLS = ["PH", "OC", "P", "K", "Mg", "Ca", "Na", "MC", "CEC"]
SPEC_PREFIX = "spc."

EVAL_PROPS = ["OC", "P", "K"]  # Properties to evaluate
CV_FOLDS = 5
PLSR_MAX_COMP = 15
RANDOM_STATE = 42

OUT_DIR = Path("figures/step2b")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# PREPROCESSING FUNCTIONS
# =============================================================================

def snv(X):
    m = X.mean(axis=1, keepdims=True)
    s = X.std(axis=1, keepdims=True)
    s[s < 1e-10] = 1.0
    return (X - m) / s

def sg_smooth(X, window=11, poly=2):
    return savgol_filter(X, window_length=window, polyorder=poly, axis=1)

def sg_derivative(X, window=15, poly=2, order=1, delta=1.0):
    return savgol_filter(X, window_length=window, polyorder=poly,
                         deriv=order, delta=delta, axis=1)

def mean_center(X):
    return X - X.mean(axis=0)

def msc(X):
    """Multiplicative Scatter Correction."""
    mean_spec = X.mean(axis=0)
    X_msc = np.zeros_like(X)
    for i in range(len(X)):
        coef = np.polyfit(mean_spec, X[i], 1)
        X_msc[i] = (X[i] - coef[1]) / coef[0]
    return X_msc

def detrend(X, wavelengths):
    """Remove linear baseline trend per spectrum."""
    X_dt = np.zeros_like(X)
    for i in range(len(X)):
        coef = np.polyfit(wavelengths, X[i], 1)
        baseline = np.polyval(coef, wavelengths)
        X_dt[i] = X[i] - baseline
    return X_dt


# =============================================================================
# QUICK PLSR EVALUATION
# =============================================================================

def quick_plsr_eval(X, y, max_comp=15, cv_folds=5):
    """Run PLSR with CV, return best R2 and RMSE."""
    n_max = min(max_comp, X.shape[1], X.shape[0] - 1)
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    best_r2 = -np.inf
    best_rmse = np.inf
    best_n = 1

    for n in range(1, n_max + 1):
        pls = PLSRegression(n_components=n, scale=False)
        y_cv = cross_val_predict(pls, X, y, cv=kf)
        r2 = r2_score(y, y_cv)
        rmse = np.sqrt(mean_squared_error(y, y_cv))
        if r2 > best_r2:
            best_r2 = r2
            best_rmse = rmse
            best_n = n

    rpd = np.std(y) / best_rmse if best_rmse > 0 else 0
    return {"R2": round(best_r2, 4), "RMSE": round(best_rmse, 4),
            "RPD": round(rpd, 2), "n_comp": best_n}


# =============================================================================
# DEFINE PREPROCESSING VARIANTS
# =============================================================================

def get_variants(X_raw, wavelengths):
    """Define and compute all preprocessing variants."""

    delta = np.median(np.diff(wavelengths))

    variants = {}

    # 0. Raw (no preprocessing)
    variants["Raw"] = X_raw.copy()

    # 1. SG smoothing only
    variants["SG only"] = sg_smooth(X_raw)

    # 2. SNV only
    variants["SNV only"] = snv(X_raw)

    # 3. SNV + SG (current default)
    variants["SG + SNV"] = snv(sg_smooth(X_raw))

    # 4. SNV + SG + mean-center (current Step 2 pipeline)
    variants["SG + SNV + MC"] = mean_center(snv(sg_smooth(X_raw)))

    # 5. MSC instead of SNV
    variants["SG + MSC"] = msc(sg_smooth(X_raw))

    # 6. MSC + mean-center
    variants["SG + MSC + MC"] = mean_center(msc(sg_smooth(X_raw)))

    # 7. SNV + 1st derivative
    variants["SG + SNV + 1D"] = sg_derivative(
        snv(sg_smooth(X_raw)), window=15, poly=2, order=1, delta=delta
    )

    # 8. 1st derivative only (SG-derivative combines smoothing + deriv)
    variants["SG 1st deriv"] = sg_derivative(
        X_raw, window=15, poly=2, order=1, delta=delta
    )

    # 9. SNV + 2nd derivative
    variants["SG + SNV + 2D"] = sg_derivative(
        snv(sg_smooth(X_raw)), window=21, poly=3, order=2, delta=delta
    )

    # 10. Detrend + SNV
    variants["Detrend + SNV"] = snv(detrend(X_raw, wavelengths))

    # 11. SG + SNV + detrend
    variants["SG + SNV + detrend"] = detrend(snv(sg_smooth(X_raw)), wavelengths)

    # 12. Log(1/R) transform (if data is reflectance-like)
    if X_raw.min() > 0:
        variants["Log(1/R)"] = np.log(1.0 / (X_raw + 1e-8))

    # 13. Continuum removal approximation
    # (normalise each spectrum by its convex hull upper envelope)
    try:
        from scipy.spatial import ConvexHull
        X_cr = X_raw.copy()
        for i in range(len(X_cr)):
            # Simple approach: divide by running max
            running_max = np.maximum.accumulate(X_cr[i])
            running_max[running_max < 1e-8] = 1.0
            X_cr[i] = X_cr[i] / running_max
        variants["Continuum removal"] = snv(X_cr)
    except Exception:
        pass

    return variants


# =============================================================================
# TRIMMING VARIANTS
# =============================================================================

def get_trim_variants(X_raw, wavelengths):
    """Test different spectral trimming ranges."""
    trims = {
        "Full (305-1700)": (305, 1700),
        "350-1700": (350, 1700),
        "400-1700": (400, 1700),
        "350-1650": (350, 1650),
        "400-1400": (400, 1400),
        "450-1350": (450, 1350),
    }
    results = {}
    for name, (lo, hi) in trims.items():
        mask = (wavelengths >= lo) & (wavelengths <= hi)
        results[name] = (X_raw[:, mask], wavelengths[mask])
    return results


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  STEP 2b — Preprocessing Variant Comparison")
    print("=" * 70)

    # Load data
    print("\nLoading data...")
    df = pd.read_csv(CSV_PATH)
    spec_cols = sorted(
        [c for c in df.columns if c.startswith(SPEC_PREFIX)],
        key=lambda c: float(c.replace(SPEC_PREFIX, ""))
    )
    wavelengths = np.array([float(c.replace(SPEC_PREFIX, "")) for c in spec_cols])
    X_raw = df[spec_cols].values
    Y = df[EVAL_PROPS].values
    Y_df = df[EVAL_PROPS]

    # Drop any rows with missing values
    complete = ~np.isnan(X_raw).any(axis=1)
    for j in range(Y.shape[1]):
        complete &= ~np.isnan(Y[:, j])
    X_raw = X_raw[complete]
    Y = Y[complete]
    Y_df = Y_df.loc[complete]

    print(f"  Samples: {len(X_raw)}, Wavelengths: {len(wavelengths)}")
    print(f"  Properties: {EVAL_PROPS}")

    # ==========================================
    # TEST 1: Preprocessing variants (fixed trim)
    # ==========================================
    print(f"\n{'='*60}")
    print(f"TEST 1: PREPROCESSING METHODS")
    print(f"  (using 350-1700 nm trim)")
    print(f"{'='*60}")

    # Trim to 350-1700 first
    trim_mask = (wavelengths >= 350) & (wavelengths <= 1700)
    X_trimmed = X_raw[:, trim_mask]
    wl_trimmed = wavelengths[trim_mask]

    variants = get_variants(X_trimmed, wl_trimmed)

    all_results = []
    for var_name, X_var in variants.items():
        print(f"\n  {var_name}:")
        for j, prop in enumerate(EVAL_PROPS):
            y = Y[:, j]
            metrics = quick_plsr_eval(X_var, y, PLSR_MAX_COMP, CV_FOLDS)
            all_results.append({
                "Test": "Preprocessing",
                "Variant": var_name,
                "Property": prop,
                **metrics,
            })
            print(f"    {prop}: R2={metrics['R2']:.4f}  "
                  f"RMSE={metrics['RMSE']:.4f}  "
                  f"RPD={metrics['RPD']:.2f}  (n_comp={metrics['n_comp']})")

    # ==========================================
    # TEST 2: Trimming variants (fixed preprocessing: SG + SNV)
    # ==========================================
    print(f"\n{'='*60}")
    print(f"TEST 2: SPECTRAL RANGE")
    print(f"  (using SG + SNV preprocessing)")
    print(f"{'='*60}")

    trim_results = get_trim_variants(X_raw, wavelengths)

    for trim_name, (X_trim, wl_trim) in trim_results.items():
        X_proc = snv(sg_smooth(X_trim))
        print(f"\n  {trim_name} ({len(wl_trim)} bands):")
        for j, prop in enumerate(EVAL_PROPS):
            y = Y[:, j]
            metrics = quick_plsr_eval(X_proc, y, PLSR_MAX_COMP, CV_FOLDS)
            all_results.append({
                "Test": "Trimming",
                "Variant": trim_name,
                "Property": prop,
                **metrics,
            })
            print(f"    {prop}: R2={metrics['R2']:.4f}  "
                  f"RMSE={metrics['RMSE']:.4f}  "
                  f"RPD={metrics['RPD']:.2f}")

    # ==========================================
    # RESULTS SUMMARY
    # ==========================================
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(OUT_DIR / "preprocessing_comparison.csv", index=False)

    print(f"\n{'='*70}")
    print(f"  BEST PREPROCESSING PER PROPERTY")
    print(f"{'='*70}")

    for prop in EVAL_PROPS:
        prop_results = results_df[results_df["Property"] == prop]
        best = prop_results.loc[prop_results["R2"].idxmax()]
        print(f"\n  {prop}:")
        print(f"    Best: {best['Variant']} ({best['Test']})")
        print(f"    R2={best['R2']:.4f}  RMSE={best['RMSE']:.4f}  RPD={best['RPD']:.2f}")
        print(f"    n_components={best['n_comp']}")

        # Show top 3
        top3 = prop_results.nlargest(3, "R2")
        print(f"    Top 3:")
        for _, row in top3.iterrows():
            print(f"      {row['Variant']:25s}  R2={row['R2']:.4f}  RPD={row['RPD']:.2f}")

    # Context for thesis
    print(f"\n{'='*70}")
    print(f"  INTERPRETATION FOR THESIS")
    print(f"{'='*70}")
    print(f"""
  Your spectral range (305-1700 nm) is the main limiting factor:
    - OC R2 ~0.60 is typical for this range (missing 1900-2200nm bands)
    - P R2 ~0.10-0.20 is normal — P has almost no direct spectral signal
    - K R2 ~0.15-0.30 is normal — K is a secondary property

  These are not "poor" results — they are expected results for
  vis-NIR without SWIR coverage. Your thesis should:
    1. Report these as honest baselines
    2. Focus GAN augmentation on OC (strongest signal)
    3. Discuss P and K as secondary properties with inherent
       prediction limits in the 305-1700nm range
    4. Note that LUCAS (400-2500nm) would improve P/K prediction

  Re-run Step 2 with the best preprocessing variant above,
  then proceed with the GAN pipeline.
    """)

    print(f"  Results saved: {OUT_DIR / 'preprocessing_comparison.csv'}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
