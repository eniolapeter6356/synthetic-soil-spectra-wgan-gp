# Quickstart

A 5-minute path from clone to running pipeline.

## 1. Get the code

```bash
git clone https://github.com/petereniola/synthetic-soil-spectra-wgan-gp.git
cd synthetic-soil-spectra-wgan-gp
```

## 2. Set up environment

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Generate sample data

The repository does not ship with real soil data. Generate a small synthetic CSV that matches the expected schema:

```bash
python src/generate_sample_data.py
```

This creates `data/sample/synthetic_soil_data.csv` (~200 samples, 305-2500 nm at 1 nm).

## 4. Run the pipeline

Each step is a standalone Python file. Run them in order:

```bash
python src/step1_load_inspect.py           # Load and explore
python src/step1b_detailed_eda.py          # Detailed EDA, outlier flagging
python src/step2_preprocessing.py          # SNV, derivatives, smoothing
python src/step2b_preprocessing_variants.py  # Compare variants
python src/step3_baseline_models.py        # Baseline PLSR (pre-augmentation)
python src/step4_pca_cwgan_gp.py           # Train cWGAN-GP
python src/step5_generate_validate.py      # Generate and validate synthetic
python src/step6_augmented_comparison.py   # Real vs Real+Synthetic comparison
python src/step7_sensitivity_analysis.py   # PCA components, ratios
python src/step8_thesis_export.py          # Export thesis-ready figures
```

Outputs (figures, intermediate data, model checkpoints) are written to:

- `figures/step1/`, `figures/step2/`, ... (one per step)
- `data/processed/`, `data/preprocessed/` (intermediate data)
- `models/wgan_gp/` (trained model checkpoints)

## Using your own data

Replace the `CSV_PATH` in `src/step1_load_inspect.py` with a path to your CSV. The required schema is documented in [docs/data_format.md](data_format.md). Property columns and the primary conditioning target can be adjusted in the same file.

## Expected runtime (sample data, CPU)

| Step | Runtime |
| ---- | ------- |
| Step 1 / 1b | <1 minute each |
| Step 2 / 2b | 1-2 minutes |
| Step 3 | 1-2 minutes |
| Step 4 (GAN training) | 5-15 minutes on CPU, 1-3 minutes on GPU |
| Steps 5-8 | 1-3 minutes each |

GPU is not required for the sample dataset but speeds up Step 4 significantly on larger datasets.
