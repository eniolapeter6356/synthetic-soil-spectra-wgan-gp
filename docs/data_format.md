# Data format specification

If you want to run this pipeline with your own vis-NIR spectral library, your data should match the following schema. The structure mirrors the synthetic sample data in `data/sample/synthetic_soil_data.csv`.

## CSV layout

A single CSV file with the following column structure (in this order):

```
[metadata columns] | [property columns] | [spectral columns]
```

### Metadata columns (default: 3)

| Column  | Type    | Description                                |
| ------- | ------- | ------------------------------------------ |
| `idx`   | int     | Sample index (0-based, unique)             |
| `Fcode` | string  | Field/laboratory code (free-form)          |
| `CODE`  | string  | Alternate sample identifier (free-form)    |

You can change these in `src/step1_load_inspect.py` by editing `META_COLS`.

### Property columns (default: 9)

Standard soil property names used throughout the pipeline:

| Column | Description                          | Typical units |
| ------ | ------------------------------------ | ------------- |
| `PH`   | Soil pH                              | -             |
| `OC`   | Organic carbon                       | g/kg          |
| `P`    | Available phosphorus                 | mg/kg         |
| `K`    | Available potassium                  | mg/kg         |
| `Mg`   | Exchangeable magnesium               | cmol+/kg      |
| `Ca`   | Exchangeable calcium                 | cmol+/kg      |
| `Na`   | Exchangeable sodium                  | cmol+/kg      |
| `MC`   | Moisture content                     | %             |
| `CEC`  | Cation exchange capacity             | cmol+/kg      |

You can change these in `src/step1_load_inspect.py` by editing `PROPERTY_COLS`. The primary target for conditional generation is set by `PRIMARY_PROP` (default: `OC`).

### Spectral columns (default: vis-NIR 305-2500 nm at 1 nm resolution)

Spectral columns must be named with a consistent prefix and the wavelength in nm:

```
spc.305, spc.306, spc.307, ..., spc.2499, spc.2500
```

The prefix is configurable via `SPEC_PREFIX` (default: `"spc."`). The script auto-detects all columns starting with this prefix and uses them as spectral features. Non-integer wavelengths and non-uniform spacing are supported but may need preprocessing adjustments.

## Required quality

The pipeline assumes:

- **Spectra in reflectance units** (0-1), already corrected for instrumental dark/white references.
- **No missing wavelengths** in the spectral matrix. Missing values are dropped in `step1_load_inspect.py`.
- **Property values** in their standard ranges (negative values, extreme outliers, and obvious data-entry errors are flagged by `step1b_detailed_eda.py`).

## Sample size

The PCA-space cWGAN-GP is designed for small-to-moderate sample sizes (~100-500 samples). With fewer than ~100 samples, even the PCA bottleneck does not fully rescue training; for these cases, simpler augmentation methods (SMOTE, parametric Monte Carlo) may be more reliable. With larger datasets (~1000+ samples), direct GAN training in spectral space becomes feasible and the PCA bottleneck may be unnecessary.

## Adapting to MIR or other spectral ranges

The architecture is range-agnostic but a few constants need adjustment:

- `SPEC_PREFIX` in `step1_load_inspect.py` (e.g. `"mir."`)
- Preprocessing choices in `step2_preprocessing.py` (typical MIR pipelines differ from vis-NIR)
- Possibly `N_PCA_COMPONENTS` in `step4_pca_cwgan_gp.py` if your spectral dimensionality differs significantly
