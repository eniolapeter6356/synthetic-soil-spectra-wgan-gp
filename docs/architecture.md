# Architecture: PCA-Space cWGAN-GP

This document describes the model design and the reasoning behind it. For the practical usage flow, see the main [README](../README.md).

## Why PCA-space generation

Vis-NIR soil spectra in this work are 1,351-dimensional vectors (one reflectance value per wavelength, after preprocessing). Available training data is small: typically 200-400 labelled samples per dataset, even in well-resourced labs.

Training a generator that maps a noise vector directly to 1,351 dimensions on 300 samples is an ill-posed problem. Earlier iterations of this work (v1 with Conv1D, v2 with deeper Conv1D + spectral normalisation) failed to converge. The generator produced spectra with inverted absorption bands and the Wasserstein loss diverged after the first few hundred iterations.

The fix is to reduce the dimensionality of the learning problem before introducing the GAN. PCA on the preprocessed spectra retains ~95% of the variance in 30 components. The GAN then learns a 30-dimensional distribution rather than a 1,351-dimensional one, conditioned on the target soil property.

```
Spectra (1,351-d) --PCA--> PCA components (30-d) --cWGAN-GP--> Synthetic PCA (30-d) --inverse PCA--> Synthetic spectra (1,351-d)
```

The trade-off is faithfulness in PCA-tail regions. Spectra whose true PCA representations sit far from the dense centre of the training distribution are reconstructed less accurately. This is a known limitation and is discussed in the thesis.

## Generator

A fully connected MLP that maps `(noise, condition)` -> PCA vector.

```
Input:  z (latent dim 64) + y (condition: target property value, scalar)
Layer:  Linear(65, 128) -> LeakyReLU(0.2) -> Linear(128, 128) -> LeakyReLU(0.2) -> Linear(128, 30)
Output: Synthetic PCA vector
```

Fully connected, not convolutional. PCA vectors have no local spatial structure, so convolutional kernels do not help. The network is small (~25k parameters), appropriate for the data scale.

## Critic

A fully connected MLP with spectral normalisation, mapping `(PCA vector, condition)` -> scalar score.

```
Input:  PCA vector (30-d) + y (condition)
Layer:  SN(Linear(31, 128)) -> LeakyReLU(0.2) -> SN(Linear(128, 128)) -> LeakyReLU(0.2) -> SN(Linear(128, 1))
Output: Wasserstein score (unbounded scalar)
```

Spectral normalisation on each linear layer improves training stability in the small-data regime by enforcing a 1-Lipschitz constraint on each weight matrix. The gradient penalty from WGAN-GP enforces the global 1-Lipschitz constraint required for the Wasserstein distance.

## Loss function

Standard WGAN-GP loss with continuous conditioning:

- **Critic loss:** maximise `E[D(real, y)] - E[D(G(z, y), y)] - lambda * GP`
- **Generator loss:** maximise `E[D(G(z, y), y)]`
- **Gradient penalty:** computed on linear interpolations between real and synthetic samples; `lambda = 10` (standard).

The conditioning vector `y` is concatenated with the latent noise input to the generator, and concatenated with the PCA vector input to the critic. For continuous conditions (e.g. organic carbon), `y` is standardised to zero mean and unit variance before concatenation.

## Training schedule

- 5 critic updates per 1 generator update (standard WGAN-GP convention)
- Adam optimiser, lr=1e-4, betas=(0.5, 0.9)
- Batch size 32, training for ~10,000 generator steps
- Early stopping based on Frechet-style PCA-space distance between real and synthetic batches

## Validation pipeline

Synthetic spectra are evaluated at three levels:

1. **Spectral plausibility:** smoothness (second-derivative variance), absorption band locations, distributional comparisons via 1-Wasserstein distance per wavelength.
2. **PCA-space distribution match:** Wasserstein distance and MMD between real and synthetic PCA distributions.
3. **Downstream task performance:** train PLSR on `{real}`, `{real + synthetic}`, and compare R², RMSE, RPD on a held-out **real-only** test set.

The third metric is the most important: synthetic data is only useful if it improves the model that consumes it.
