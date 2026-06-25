"""
=============================================================================
Generate Synthetic Sample Data
=============================================================================
This script generates a small synthetic vis-NIR soil dataset that matches
the schema expected by the rest of the pipeline. It exists so that anyone
cloning this repository can run the full pipeline end-to-end without needing
real laboratory data.

The synthetic data is NOT suitable for scientific use. Spectra are generated
from a simple parametric model that captures broad-stroke vis-NIR behaviour
(broadband absorption increasing with organic carbon, water absorption bands
around 1450 and 1940 nm) but does not reproduce the full physical complexity
of real soil spectra. Soil property values are drawn from plausible ranges
but their inter-correlations are simplified.

USE THIS FILE FOR:
  - Verifying that the pipeline runs end-to-end
  - Inspecting the code structure
  - Adapting the pipeline to your own data

DO NOT USE THIS FILE FOR:
  - Drawing conclusions about real soil-spectra relationships
  - Benchmarking model performance
  - Training models for deployment

Output: data/sample/synthetic_soil_data.csv
=============================================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Reproducibility
SEED = 42
np.random.seed(SEED)

# Output location
OUT_DIR = Path("data/sample")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "synthetic_soil_data.csv"

# Dataset shape
N_SAMPLES = 200
WAVELENGTHS = np.arange(305, 2501, 1)  # 305-2500 nm at 1 nm resolution -> 2196 cols
N_WAVELENGTHS = len(WAVELENGTHS)


# -----------------------------------------------------------------------------
# 1. Generate soil property values
# -----------------------------------------------------------------------------

def generate_properties(n_samples):
    """Draw plausible-range soil property values with simplified correlations."""
    # Organic carbon (g/kg) - broad lognormal-ish distribution
    oc = np.clip(np.random.lognormal(mean=2.5, sigma=0.6, size=n_samples), 1, 80)

    # pH - normal around neutral
    ph = np.clip(np.random.normal(6.8, 1.2, n_samples), 3.5, 9.0)

    # Phosphorus (mg/kg) - mildly correlated with OC
    p = np.clip(0.5 * oc + np.random.normal(15, 8, n_samples), 1, 200)

    # Potassium (mg/kg) - independent
    k = np.clip(np.random.gamma(2, 80, n_samples), 20, 800)

    # Magnesium, Calcium, Sodium (cmol+/kg)
    mg = np.clip(np.random.gamma(2, 0.8, n_samples), 0.1, 12)
    ca = np.clip(np.random.gamma(3, 2.5, n_samples), 0.5, 40)
    na = np.clip(np.random.gamma(1.5, 0.3, n_samples), 0.05, 5)

    # Moisture content (%)
    mc = np.clip(np.random.normal(18, 6, n_samples), 2, 45)

    # CEC (cmol+/kg) - sum of bases plus correlation with OC
    cec = np.clip(0.3 * oc + mg + ca + na + np.random.normal(5, 2, n_samples), 2, 80)

    return pd.DataFrame({
        "PH": ph, "OC": oc, "P": p, "K": k, "Mg": mg,
        "Ca": ca, "Na": na, "MC": mc, "CEC": cec
    })


# -----------------------------------------------------------------------------
# 2. Generate synthetic spectra
# -----------------------------------------------------------------------------

def generate_spectra(properties, wavelengths):
    """
    Generate synthetic vis-NIR spectra as a simple parametric function
    of soil properties. Captures broad behaviour only.
    """
    n_samples = len(properties)
    n_wav = len(wavelengths)
    spectra = np.zeros((n_samples, n_wav))

    # Normalise wavelength to 0-1 for convenience
    w_norm = (wavelengths - wavelengths.min()) / (wavelengths.max() - wavelengths.min())

    for i in range(n_samples):
        oc = properties["OC"].iloc[i]
        mc = properties["MC"].iloc[i]

        # Baseline reflectance: decreases with OC (darker soils)
        baseline = 0.6 - 0.005 * oc + 0.0001 * oc**2

        # Broadband slope: positive slope from vis to NIR
        slope = 0.15 * w_norm

        # Water absorption bands (centred on 1450 and 1940 nm)
        water_1450 = 0.08 * (mc / 20) * np.exp(-((wavelengths - 1450) / 80) ** 2)
        water_1940 = 0.12 * (mc / 20) * np.exp(-((wavelengths - 1940) / 100) ** 2)

        # Clay/OH absorption band (centred ~2200 nm)
        clay_2200 = 0.04 * np.exp(-((wavelengths - 2200) / 60) ** 2)

        # Combine
        spectrum = baseline + slope - water_1450 - water_1940 - clay_2200

        # Add small noise
        noise = np.random.normal(0, 0.005, n_wav)
        spectrum += noise

        # Clip to physically plausible reflectance range
        spectra[i, :] = np.clip(spectrum, 0.02, 0.95)

    # Build DataFrame with spc.XXXX column names
    spec_cols = [f"spc.{int(w)}" for w in wavelengths]
    spec_df = pd.DataFrame(spectra, columns=spec_cols)
    return spec_df


# -----------------------------------------------------------------------------
# 3. Assemble and save
# -----------------------------------------------------------------------------

def main():
    print("Generating synthetic soil-spectra sample dataset")
    print(f"  Samples:      {N_SAMPLES}")
    print(f"  Wavelengths:  {N_WAVELENGTHS} ({WAVELENGTHS.min()}-{WAVELENGTHS.max()} nm)")
    print()

    # Properties
    props = generate_properties(N_SAMPLES)

    # Spectra
    specs = generate_spectra(props, WAVELENGTHS)

    # Metadata
    meta = pd.DataFrame({
        "idx": range(N_SAMPLES),
        "Fcode": [f"SYN{i:04d}" for i in range(N_SAMPLES)],
        "CODE": [f"synth_{i:04d}" for i in range(N_SAMPLES)],
    })

    # Concatenate in expected column order: meta | properties | spectra
    full = pd.concat([meta, props, specs], axis=1)

    # Save
    full.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(full)} samples x {len(full.columns)} columns")
    print(f"  -> {OUT_PATH}")
    print()
    print("Note: this is synthetic data for pipeline-running purposes only.")
    print("      It is not suitable for scientific use.")


if __name__ == "__main__":
    main()
