"""
=============================================================================
STEP 8 — Thesis-Ready Export
=============================================================================
Thesis: Generative AI for Synthetic Soil Spectral Library Expansion
         in Contamination Monitoring

This script:
  1. Collects results from all previous steps
  2. Produces publication-quality figures (unified style, 300 DPI)
  3. Generates LaTeX-ready tables (copy-paste into thesis)
  4. Creates a reproducibility manifest (all configs, seeds, versions)
  5. Exports a structured results summary document

Output structure:
  thesis_outputs/
    figures/           <- All thesis figures, numbered by chapter
    tables/            <- LaTeX table files (.tex)
    data/              <- Key datasets for supplementary material
    reproducibility/   <- Config files, package versions, seeds
    RESULTS_SUMMARY.txt <- Plain-text overview of all results
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from pathlib import Path
from datetime import datetime
import platform
import json
import sys
import warnings
warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG
# =============================================================================

# Input directories from previous steps
STEP1B_DIR = Path("figures/step1b_eda")
STEP2_DIR = Path("figures/step2")
STEP3_DIR = Path("figures/step3")
STEP3_RESULTS = Path("results/step3")
STEP4_DIR = Path("figures/step4")
STEP5_DIR = Path("figures/step5")
STEP5_RESULTS = Path("results/step5") if Path("results/step5").exists() else STEP5_DIR
STEP6_DIR = Path("figures/step6")
STEP6_RESULTS = Path("results/step6")
STEP7_DIR = Path("figures/step7")
STEP7_RESULTS = Path("results/step7")

DATA_DIR = Path("data/preprocessed")
MODEL_DIR = Path("models/wgan_gp")

# Output
EXPORT_DIR = Path("thesis_outputs")
FIG_DIR = EXPORT_DIR / "figures"
TABLE_DIR = EXPORT_DIR / "tables"
DATA_EXPORT = EXPORT_DIR / "data"
REPRO_DIR = EXPORT_DIR / "reproducibility"

for d in [FIG_DIR, TABLE_DIR, DATA_EXPORT, REPRO_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DPI = 300

# Thesis figure style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# =============================================================================
# 1. COLLECT AND VERIFY ALL RESULTS
# =============================================================================

def collect_results():
    """Load all result files and verify they exist."""
    print("Collecting results from all steps...")

    results = {}

    # Step 3: baseline
    f = STEP3_RESULTS / "baseline_results_test.csv"
    if f.exists():
        results["baseline"] = pd.read_csv(f)
        print(f"  Step 3 baseline:    {len(results['baseline'])} rows")
    else:
        print(f"  Step 3 baseline:    NOT FOUND ({f})")

    # Step 5: validation metrics
    f = STEP5_DIR / "validation_metrics.csv"
    if f.exists():
        results["validation"] = pd.read_csv(f)
        print(f"  Step 5 validation:  loaded")
    else:
        print(f"  Step 5 validation:  NOT FOUND")

    # Step 5: absorption bands
    f = STEP5_DIR / "absorption_band_results.csv"
    if f.exists():
        results["absorption"] = pd.read_csv(f)
        print(f"  Step 5 absorption:  {len(results['absorption'])} bands")

    # Step 6: comparison
    f = STEP6_RESULTS / "comparison_full.csv"
    if f.exists():
        results["comparison"] = pd.read_csv(f)
        print(f"  Step 6 comparison:  {len(results['comparison'])} rows")
    else:
        print(f"  Step 6 comparison:  NOT FOUND")

    # Step 6: statistical tests
    f = STEP6_RESULTS / "statistical_tests.csv"
    if f.exists():
        results["stat_tests"] = pd.read_csv(f)
        print(f"  Step 6 stat tests:  {len(results['stat_tests'])} comparisons")

    # Step 6: improvement
    f = STEP6_RESULTS / "improvement_over_baseline.csv"
    if f.exists():
        results["improvement"] = pd.read_csv(f)
        print(f"  Step 6 improvement: {len(results['improvement'])} rows")

    # Step 7: sensitivity experiments
    for exp in ["a_ratio", "b_realsize", "c_property"]:
        f = STEP7_RESULTS / f"exp_{exp}.csv"
        if f.exists():
            results[f"exp_{exp}"] = pd.read_csv(f)
            print(f"  Step 7 exp_{exp}: {len(results[f'exp_{exp}'])} rows")

    # Step 4: training config
    f = MODEL_DIR / "training_config.json"
    if f.exists():
        with open(f) as fh:
            results["gan_config"] = json.load(fh)
        print(f"  Step 4 GAN config:  loaded")

    # Step 2: preprocessing config
    f = DATA_DIR / "preprocessing_config.csv"
    if f.exists():
        results["preproc_config"] = pd.read_csv(f)
        print(f"  Step 2 preproc config: loaded")

    return results


# =============================================================================
# 2. LATEX TABLE GENERATION
# =============================================================================

def df_to_latex(df, caption, label, column_format=None, bold_best=None,
                escape=True):
    """Convert DataFrame to a LaTeX table string."""
    n_cols = len(df.columns)
    if column_format is None:
        column_format = "l" + "r" * (n_cols - 1)

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append(f"\\begin{{tabular}}{{{column_format}}}")
    lines.append(r"\toprule")

    # Header
    header = " & ".join([str(c) for c in df.columns])
    lines.append(header + r" \\")
    lines.append(r"\midrule")

    # Rows
    for _, row in df.iterrows():
        cells = []
        for col_idx, val in enumerate(row):
            if isinstance(val, float):
                cell = f"{val:.4f}" if abs(val) < 10 else f"{val:.2f}"
            else:
                cell = str(val)

            # Bold the best value in specified columns
            if bold_best and df.columns[col_idx] in bold_best:
                col_name = df.columns[col_idx]
                col_vals = pd.to_numeric(df[col_name], errors="coerce")
                if not col_vals.isna().all():
                    if bold_best[col_name] == "max":
                        is_best = (val == col_vals.max())
                    else:
                        is_best = (val == col_vals.min())
                    if is_best:
                        cell = r"\textbf{" + cell + "}"

            cells.append(cell)
        lines.append(" & ".join(cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def generate_latex_tables(results, table_dir):
    """Generate all LaTeX tables for the thesis."""
    print(f"\nGenerating LaTeX tables...")

    # --- Table 1: Dataset description ---
    if (DATA_DIR / "preprocessing_config.csv").exists():
        config = pd.read_csv(DATA_DIR / "preprocessing_config.csv")
        dataset_info = pd.DataFrame({
            "Parameter": [
                "Total samples", "Training samples", "Test samples",
                "Spectral bands", "Wavelength range",
                "Preprocessing", "Test fraction", "Stratification"
            ],
            "Value": [
                str(config.get("n_samples_input", ["--"]).values[0]),
                str(config.get("n_train", ["--"]).values[0]),
                str(config.get("n_test", ["--"]).values[0]),
                str(config.get("n_bands_output", ["--"]).values[0]),
                str(config.get("wl_range_output", ["--"]).values[0]) + " nm",
                "SNV + SG smoothing",
                str(config.get("test_size", ["0.2"]).values[0]),
                "Binned OC (5 bins)",
            ]
        })

        tex = df_to_latex(
            dataset_info,
            "Dataset description and preprocessing summary",
            "tab:dataset",
            column_format="lp{8cm}"
        )
        with open(table_dir / "table_dataset.tex", "w") as f:
            f.write(tex)
        print(f"  Saved: table_dataset.tex")

    # --- Table 2: Baseline model performance ---
    if "baseline" in results:
        baseline = results["baseline"].copy()
        baseline = baseline[baseline["set"] == "Test"] if "set" in baseline.columns else baseline

        # Select key columns
        cols_to_show = ["Property", "Model", "R2", "RMSE", "RPD", "RPIQ"]
        available_cols = [c for c in cols_to_show if c in baseline.columns]
        baseline_display = baseline[available_cols].copy()
        baseline_display = baseline_display.sort_values(["Property", "Model"])

        tex = df_to_latex(
            baseline_display,
            "Baseline model performance on test set (real training data only)",
            "tab:baseline",
            bold_best={"R2": "max", "RMSE": "min", "RPD": "max"}
        )
        with open(table_dir / "table_baseline.tex", "w") as f:
            f.write(tex)
        print(f"  Saved: table_baseline.tex")

    # --- Table 3: Augmentation comparison ---
    if "comparison" in results:
        comp = results["comparison"].copy()
        cols = ["Strategy", "Property", "Model", "R2", "RMSE", "RPD"]
        available = [c for c in cols if c in comp.columns]
        comp_display = comp[available].sort_values(
            ["Property", "Model", "Strategy"]
        )

        tex = df_to_latex(
            comp_display,
            "Model performance by augmentation strategy (test set)",
            "tab:comparison",
            bold_best={"R2": "max", "RPD": "max"}
        )
        with open(table_dir / "table_comparison.tex", "w") as f:
            f.write(tex)
        print(f"  Saved: table_comparison.tex")

    # --- Table 4: Statistical tests ---
    if "stat_tests" in results:
        stats = results["stat_tests"].copy()
        stats_display = pd.DataFrame({
            "Property": stats["Property"],
            "Model": stats["Model"],
            "Comparison": stats["Strategy"] + " vs Real",
            "$\\Delta R^2$": stats["R2_diff_mean"].apply(lambda x: f"{x:+.4f}"),
            "95\\% CI": stats.apply(
                lambda r: f"[{r['R2_diff_ci_low']:+.4f}, {r['R2_diff_ci_high']:+.4f}]",
                axis=1
            ),
            "Wilcoxon $p$": stats["wilcoxon_p"].apply(lambda x: f"{x:.4f}"),
            "Significant": stats["significant"].apply(
                lambda x: "Yes*" if x else "No"
            ),
        })

        tex = df_to_latex(
            stats_display,
            "Statistical significance of augmentation improvement "
            "(paired Wilcoxon test, $\\alpha=0.05$)",
            "tab:statistical_tests",
            column_format="llllllc"
        )
        with open(table_dir / "table_statistical_tests.tex", "w") as f:
            f.write(tex)
        print(f"  Saved: table_statistical_tests.tex")

    # --- Table 5: GAN validation metrics ---
    if "validation" in results:
        val = results["validation"].iloc[0]
        val_display = pd.DataFrame({
            "Metric": [
                "MMD (real vs synthetic)",
                "MMD 95\\% CI",
                "MMD $p$-value",
                "KS rejected wavelengths",
                "Condition fidelity (real $r$)",
                "Condition fidelity (synth $r$)",
                "Trend preserved",
            ],
            "Value": [
                f"{val.get('mmd', '--'):.6f}" if isinstance(val.get('mmd'), float) else "--",
                f"[{val.get('mmd_ci_low', 0):.6f}, {val.get('mmd_ci_high', 0):.6f}]",
                f"{val.get('mmd_p_value', '--'):.4f}" if isinstance(val.get('mmd_p_value'), float) else "--",
                f"{val.get('ks_rejected_n', '--')}/{val.get('ks_rejected_pct', '--'):.1f}\\%" if isinstance(val.get('ks_rejected_pct'), float) else "--",
                f"{val.get('cond_fidelity_real_r', '--'):.4f}" if isinstance(val.get('cond_fidelity_real_r'), float) else "--",
                f"{val.get('cond_fidelity_synth_r', '--'):.4f}" if isinstance(val.get('cond_fidelity_synth_r'), float) else "--",
                str(val.get("cond_trend_preserved", "--")),
            ]
        })

        tex = df_to_latex(
            val_display,
            "Synthetic spectra validation metrics (RQ2)",
            "tab:validation",
            column_format="lp{6cm}"
        )
        with open(table_dir / "table_validation.tex", "w") as f:
            f.write(tex)
        print(f"  Saved: table_validation.tex")

    # --- Table 6: Sensitivity — optimal ratio ---
    if "exp_a_ratio" in results:
        exp_a = results["exp_a_ratio"]
        summary_rows = []
        for model in exp_a["model"].unique():
            subset = exp_a[exp_a["model"] == model]
            grouped = subset.groupby("ratio")["R2"]
            means = grouped.mean()
            stds = grouped.std()
            best_ratio = means.idxmax()
            baseline_r2 = means.get(0, 0)
            summary_rows.append({
                "Model": model,
                "Optimal ratio": f"{best_ratio:.2f}x",
                "R2 at optimal": f"{means[best_ratio]:.4f}",
                "R2 baseline": f"{baseline_r2:.4f}",
                "Improvement": f"{means[best_ratio] - baseline_r2:+.4f}",
            })

        ratio_df = pd.DataFrame(summary_rows)
        tex = df_to_latex(
            ratio_df,
            "Optimal augmentation ratio (Experiment A, RQ3)",
            "tab:optimal_ratio"
        )
        with open(table_dir / "table_optimal_ratio.tex", "w") as f:
            f.write(tex)
        print(f"  Saved: table_optimal_ratio.tex")

    # --- Table 7: Absorption band fidelity ---
    if "absorption" in results:
        abs_df = results["absorption"].copy()
        tex = df_to_latex(
            abs_df,
            "Absorption band fidelity: real vs synthetic spectra",
            "tab:absorption_bands"
        )
        with open(table_dir / "table_absorption_bands.tex", "w") as f:
            f.write(tex)
        print(f"  Saved: table_absorption_bands.tex")


# =============================================================================
# 3. COMPOSITE THESIS FIGURES
# =============================================================================

def create_composite_figure_rq2(results, fig_dir):
    """
    RQ2 composite: validation evidence that GAN preserves spectral quality.
    Combines spectral overlay + PCA + KS test in one figure.
    """
    # Check which source figures exist
    overlay_path = STEP5_DIR / "spectral_overlay.png"
    pca_path = STEP5_DIR / "pca_real_vs_synthetic.png"
    ks_path = STEP5_DIR / "ks_tests.png"

    available = []
    for p in [overlay_path, pca_path, ks_path]:
        if p.exists():
            available.append(p)

    if len(available) == 0:
        print("  No Step 5 figures found, skipping RQ2 composite")
        return

    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    labels = ["(a)", "(b)", "(c)"]
    for i, img_path in enumerate(available):
        img = plt.imread(str(img_path))
        axes[i].imshow(img)
        axes[i].axis("off")
        axes[i].set_title(f"{labels[i]} {img_path.stem.replace('_', ' ').title()}",
                          fontsize=10, fontweight="bold", pad=8)

    plt.suptitle("Figure X: Synthetic spectra quality validation (RQ2)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "composite_rq2_validation.png", dpi=DPI,
                bbox_inches="tight")
    plt.close()
    print(f"  Saved: composite_rq2_validation.png")


def create_composite_figure_rq4(results, fig_dir):
    """
    RQ4 composite: comparison of augmentation strategies.
    """
    bars_r2 = STEP6_DIR / "comparison_bars_R2.png"
    bars_rpd = STEP6_DIR / "comparison_bars_RPD.png"
    heatmap = STEP6_DIR / "improvement_heatmap.png"

    available = [p for p in [bars_r2, bars_rpd, heatmap] if p.exists()]

    if len(available) == 0:
        print("  No Step 6 figures found, skipping RQ4 composite")
        return

    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    labels = ["(a)", "(b)", "(c)"]
    for i, img_path in enumerate(available):
        img = plt.imread(str(img_path))
        axes[i].imshow(img)
        axes[i].axis("off")
        axes[i].set_title(f"{labels[i]}", fontsize=10, fontweight="bold", pad=8)

    plt.suptitle("Figure X: Augmentation strategy comparison (RQ4)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "composite_rq4_comparison.png", dpi=DPI,
                bbox_inches="tight")
    plt.close()
    print(f"  Saved: composite_rq4_comparison.png")


def copy_key_figures(fig_dir):
    """
    Copy and rename key figures from each step into the thesis
    figures directory with systematic naming.
    """
    import shutil

    figure_map = {
        # Chapter 4: Data and Methodology
        "fig_4_1_raw_spectra.png": STEP1B_DIR / "sparse_tail_map.png",
        "fig_4_2_property_distributions.png": STEP1B_DIR / "property_distributions_detailed.png",
        "fig_4_3_pca_outliers.png": STEP1B_DIR / "pca_outlier_diagnostic.png",
        "fig_4_4_preprocessing.png": STEP2_DIR / "mean_spectrum_stages.png",
        "fig_4_5_pca_before_after.png": STEP2_DIR / "pca_before_after.png",
        "fig_4_6_split_check.png": STEP2_DIR / "split_distribution_check.png",

        # Chapter 5: Results — Baseline
        "fig_5_1_plsr_components.png": STEP3_DIR / "plsr_component_selection.png",
        "fig_5_2_rf_importance.png": STEP3_DIR / "rf_feature_importance.png",
        "fig_5_3_baseline_summary.png": STEP3_DIR / "summary_heatmap.png",

        # Chapter 5: Results — GAN training
        "fig_5_4_training_curves.png": STEP4_DIR / "training_curves.png",
        "fig_5_5_generated_samples.png": STEP4_DIR / "samples_final.png",

        # Chapter 5: Results — Validation (RQ2)
        "fig_5_6_spectral_overlay.png": STEP5_DIR / "spectral_overlay.png",
        "fig_5_7_spectral_by_quartile.png": STEP5_DIR / "spectral_overlay_by_condition.png",
        "fig_5_8_pca_real_vs_synth.png": STEP5_DIR / "pca_real_vs_synthetic.png",
        "fig_5_9_ks_tests.png": STEP5_DIR / "ks_tests.png",
        "fig_5_10_absorption_bands.png": STEP5_DIR / "absorption_band_fidelity.png",
        "fig_5_11_condition_fidelity.png": STEP5_DIR / "condition_fidelity.png",

        # Chapter 5: Results — Comparison (RQ4)
        "fig_5_12_comparison_R2.png": STEP6_DIR / "comparison_bars_R2.png",
        "fig_5_13_comparison_RPD.png": STEP6_DIR / "comparison_bars_RPD.png",
        "fig_5_14_pred_vs_meas.png": STEP6_DIR / "pred_vs_meas_comparison.png",
        "fig_5_15_improvement_heatmap.png": STEP6_DIR / "improvement_heatmap.png",

        # Chapter 5: Results — Sensitivity (RQ3)
        "fig_5_16_ratio_sensitivity.png": STEP7_DIR / "exp_a_ratio_OC.png",
        "fig_5_17_data_scarcity.png": STEP7_DIR / "exp_b_realsize_OC.png",
        "fig_5_18_improvement_curve.png": STEP7_DIR / "exp_b_improvement_OC.png",
        "fig_5_19_property_comparison.png": STEP7_DIR / "exp_c_property.png",
    }

    n_copied = 0
    n_missing = 0
    for dest_name, src_path in figure_map.items():
        dest_path = fig_dir / dest_name
        if src_path.exists():
            shutil.copy2(src_path, dest_path)
            n_copied += 1
        else:
            n_missing += 1

    print(f"\n  Figures: {n_copied} copied, {n_missing} not found")
    if n_missing > 0:
        missing = [name for name, src in figure_map.items() if not src.exists()]
        for m in missing[:10]:
            print(f"    Missing: {m}")

    return figure_map


# =============================================================================
# 4. REPRODUCIBILITY MANIFEST
# =============================================================================

def create_reproducibility_manifest(results, repro_dir):
    """
    Save everything needed to reproduce the results:
    package versions, configs, random seeds.
    """
    print(f"\nCreating reproducibility manifest...")

    # Python and package versions
    versions = {
        "timestamp": datetime.now().isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
    }

    try:
        import numpy; versions["numpy"] = numpy.__version__
    except: pass
    try:
        import pandas; versions["pandas"] = pandas.__version__
    except: pass
    try:
        import sklearn; versions["scikit-learn"] = sklearn.__version__
    except: pass
    try:
        import torch; versions["pytorch"] = torch.__version__
        versions["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            versions["cuda_version"] = torch.version.cuda
            versions["gpu"] = torch.cuda.get_device_name(0)
    except: pass
    try:
        import scipy; versions["scipy"] = scipy.__version__
    except: pass
    try:
        import matplotlib; versions["matplotlib"] = matplotlib.__version__
    except: pass

    with open(repro_dir / "package_versions.json", "w") as f:
        json.dump(versions, f, indent=2)
    print(f"  Saved: package_versions.json")

    # GAN config
    if "gan_config" in results:
        with open(repro_dir / "gan_config.json", "w") as f:
            json.dump(results["gan_config"], f, indent=2)
        print(f"  Saved: gan_config.json")

    # Preprocessing config
    if "preproc_config" in results:
        results["preproc_config"].to_csv(
            repro_dir / "preprocessing_config.csv", index=False
        )
        print(f"  Saved: preprocessing_config.csv")

    # All random seeds used
    seeds = {
        "base_seed": 42,
        "train_test_split": 42,
        "gan_training": 42,
        "sensitivity_seeds": list(range(42, 52)),
        "bootstrap_seed": 42,
    }
    with open(repro_dir / "random_seeds.json", "w") as f:
        json.dump(seeds, f, indent=2)
    print(f"  Saved: random_seeds.json")


# =============================================================================
# 5. RESULTS SUMMARY DOCUMENT
# =============================================================================

def write_results_summary(results, export_dir):
    """
    Write a structured plain-text summary of all results.
    Useful as a quick reference while writing the thesis.
    """
    lines = []
    lines.append("=" * 75)
    lines.append("RESULTS SUMMARY")
    lines.append("Generative AI for Synthetic Soil Spectral Library Expansion")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("=" * 75)

    # Dataset
    lines.append("\n1. DATASET")
    lines.append("-" * 40)
    if "preproc_config" in results:
        c = results["preproc_config"].iloc[0]
        lines.append(f"  Total samples:    {c.get('n_samples_input', '--')}")
        lines.append(f"  Training:         {c.get('n_train', '--')}")
        lines.append(f"  Test:             {c.get('n_test', '--')}")
        lines.append(f"  Spectral bands:   {c.get('n_bands_output', '--')}")
        lines.append(f"  Wavelength range: {c.get('wl_range_output', '--')} nm")

    # Baseline (RQ1 context)
    if "baseline" in results:
        lines.append("\n2. BASELINE MODEL PERFORMANCE (Step 3)")
        lines.append("-" * 40)
        baseline = results["baseline"]
        if "set" in baseline.columns:
            baseline = baseline[baseline["set"] == "Test"]

        for _, row in baseline.sort_values(["Property", "Model"]).iterrows():
            lines.append(
                f"  {row.get('Property','--'):>4s} / {row.get('Model','--'):>4s}: "
                f"R2={row.get('R2',0):.4f}  RMSE={row.get('RMSE',0):.4f}  "
                f"RPD={row.get('RPD',0):.2f}"
            )

    # Synthetic validation (RQ2)
    if "validation" in results:
        lines.append("\n3. SYNTHETIC SPECTRA VALIDATION — RQ2")
        lines.append("-" * 40)
        v = results["validation"].iloc[0]
        lines.append(f"  MMD:                   {v.get('mmd', '--')}")
        lines.append(f"  MMD p-value:           {v.get('mmd_p_value', '--')}")
        lines.append(f"  KS rejected:           {v.get('ks_rejected_pct', '--')}%")
        lines.append(f"  Condition fidelity r:  real={v.get('cond_fidelity_real_r', '--')}, "
                     f"synth={v.get('cond_fidelity_synth_r', '--')}")
        lines.append(f"  Trend preserved:       {v.get('cond_trend_preserved', '--')}")

    # Augmentation comparison (RQ2 + RQ4)
    if "comparison" in results:
        lines.append("\n4. AUGMENTATION COMPARISON — RQ2 + RQ4 (Step 6)")
        lines.append("-" * 40)
        comp = results["comparison"]
        for _, row in comp.sort_values(
            ["Property", "Model", "Strategy"]
        ).iterrows():
            lines.append(
                f"  {row.get('Strategy','--'):<20s} {row.get('Property','--'):>4s} / "
                f"{row.get('Model','--'):>4s}: R2={row.get('R2',0):.4f}  "
                f"RPD={row.get('RPD',0):.2f}"
            )

    # Statistical significance
    if "stat_tests" in results:
        lines.append("\n5. STATISTICAL SIGNIFICANCE")
        lines.append("-" * 40)
        for _, row in results["stat_tests"].iterrows():
            sig = "*" if row.get("significant", False) else " "
            lines.append(
                f"  {row.get('Property','--'):>4s}/{row.get('Model','--'):>4s}: "
                f"{row.get('Strategy','--'):<20s} dR2={row.get('R2_diff_mean',0):+.4f} "
                f"[{row.get('R2_diff_ci_low',0):+.4f}, "
                f"{row.get('R2_diff_ci_high',0):+.4f}] "
                f"p={row.get('wilcoxon_p',1):.4f} {sig}"
            )

    # Sensitivity (RQ3)
    if "exp_a_ratio" in results:
        lines.append("\n6. SENSITIVITY ANALYSIS — RQ3 (Step 7)")
        lines.append("-" * 40)
        exp_a = results["exp_a_ratio"]
        lines.append("  Experiment A: Optimal augmentation ratio")
        for model in exp_a["model"].unique():
            grouped = exp_a[exp_a["model"] == model].groupby("ratio")["R2"].mean()
            best = grouped.idxmax()
            lines.append(f"    {model}: optimal = {best:.2f}x "
                         f"(R2 = {grouped[best]:.4f})")

    if "exp_b_realsize" in results:
        exp_b = results["exp_b_realsize"]
        lines.append("  Experiment B: Data scarcity effect")
        for model in exp_b["model"].unique():
            for frac in sorted(exp_b["real_fraction"].unique()):
                real_r2 = exp_b[
                    (exp_b["model"] == model) &
                    (exp_b["real_fraction"] == frac) &
                    (exp_b["augmented"] == False)
                ]["R2"].mean()
                aug_r2 = exp_b[
                    (exp_b["model"] == model) &
                    (exp_b["real_fraction"] == frac) &
                    (exp_b["augmented"] == True)
                ]["R2"].mean()
                lines.append(f"    {model} @ {frac:.0%}: "
                             f"real={real_r2:.4f}, aug={aug_r2:.4f}, "
                             f"diff={aug_r2-real_r2:+.4f}")

    lines.append("\n" + "=" * 75)
    lines.append("END OF SUMMARY")
    lines.append("=" * 75)

    summary_text = "\n".join(lines)

    with open(export_dir / "RESULTS_SUMMARY.txt", "w") as f:
        f.write(summary_text)

    print(f"\n  Saved: RESULTS_SUMMARY.txt")
    print(f"\n{summary_text}")


# =============================================================================
# 6. EXPORT SUPPLEMENTARY DATA
# =============================================================================

def export_supplementary_data(data_export):
    """Export key data files for supplementary material or appendix."""
    import shutil

    files_to_export = {
        "wavelengths.npy": DATA_DIR / "wavelengths_preprocessed.npy",
        "preprocessing_config.csv": DATA_DIR / "preprocessing_config.csv",
        "baseline_results.csv": STEP3_RESULTS / "baseline_results_test.csv",
        "comparison_results.csv": STEP6_RESULTS / "comparison_full.csv",
        "statistical_tests.csv": STEP6_RESULTS / "statistical_tests.csv",
        "validation_metrics.csv": STEP5_DIR / "validation_metrics.csv",
        "sensitivity_ratio.csv": STEP7_RESULTS / "exp_a_ratio.csv",
        "sensitivity_realsize.csv": STEP7_RESULTS / "exp_b_realsize.csv",
    }

    n_copied = 0
    for dest_name, src in files_to_export.items():
        if src.exists():
            shutil.copy2(src, data_export / dest_name)
            n_copied += 1

    print(f"\n  Supplementary data: {n_copied} files exported to {data_export}/")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  STEP 8 -- Thesis-Ready Export")
    print("=" * 70)

    # 1. Collect results
    results = collect_results()

    # 2. LaTeX tables
    print(f"\n{'='*60}")
    print(f"LATEX TABLES")
    print(f"{'='*60}")
    generate_latex_tables(results, TABLE_DIR)

    # 3. Copy and rename figures
    print(f"\n{'='*60}")
    print(f"THESIS FIGURES")
    print(f"{'='*60}")
    figure_map = copy_key_figures(FIG_DIR)

    # 4. Composite figures
    create_composite_figure_rq2(results, FIG_DIR)
    create_composite_figure_rq4(results, FIG_DIR)

    # 5. Reproducibility manifest
    print(f"\n{'='*60}")
    print(f"REPRODUCIBILITY")
    print(f"{'='*60}")
    create_reproducibility_manifest(results, REPRO_DIR)

    # 6. Supplementary data
    print(f"\n{'='*60}")
    print(f"SUPPLEMENTARY DATA")
    print(f"{'='*60}")
    export_supplementary_data(DATA_EXPORT)

    # 7. Results summary
    print(f"\n{'='*60}")
    print(f"RESULTS SUMMARY")
    print(f"{'='*60}")
    write_results_summary(results, EXPORT_DIR)

    # Final
    print(f"\n{'='*70}")
    print(f"  STEP 8 COMPLETE — ALL THESIS OUTPUTS EXPORTED")
    print(f"{'='*70}")
    print(f"\n  Output structure:")
    print(f"    thesis_outputs/")
    print(f"      figures/              <- {len(list(FIG_DIR.glob('*.png')))} figures")
    print(f"      tables/               <- {len(list(TABLE_DIR.glob('*.tex')))} LaTeX tables")
    print(f"      data/                 <- Supplementary datasets")
    print(f"      reproducibility/      <- Configs, versions, seeds")
    print(f"      RESULTS_SUMMARY.txt   <- Quick reference")
    print(f"\n  USAGE:")
    print(f"    - Copy figures/ into your LaTeX project's images/ folder")
    print(f"    - \\input{{tables/table_baseline.tex}} in your .tex file")
    print(f"    - All figures are numbered fig_5_1_ ... fig_5_19_")
    print(f"      matching Chapter 5 structure")
    print(f"{'='*70}")
    print(f"\n  YOUR PIPELINE IS COMPLETE.")
    print(f"  All 8 steps from raw data to thesis-ready outputs.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
