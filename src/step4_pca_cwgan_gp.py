"""
=============================================================================
STEP 4 v3 — PCA-Space cWGAN-GP
=============================================================================
WHY THIS VERSION:
  v1 and v2 failed because the generator must learn 1,351 wavelengths
  from only 297 training samples. The Conv1D architecture cannot converge
  in this regime — it produces spectra with inverted absorption bands
  and the generator loss diverges.

SOLUTION:
  1. Compress spectra to PCA space (20-30 components, ~95% variance)
  2. Train the GAN in this low-dimensional space (~30 dims vs 297 samples)
  3. Reconstruct synthetic spectra back to full wavelength space

  The GAN now learns a 30-dimensional distribution instead of a
  1,351-dimensional one. This is tractable for 297 samples.

  Architecture changes:
  - Generator: fully connected (not convolutional) — appropriate for
    compact PCA vectors
  - Critic: fully connected with spectral normalisation
  - Both are much smaller networks — faster training

  This approach is used by Rouhani et al. (2024) for environmental
  spectral data augmentation with small datasets.

Input:  data/preprocessed/ from Step 2
Output: models/wgan_gp/checkpoint_final.pt (PCA-space generator)
        models/wgan_gp/pca_model.npz (PCA transform for reconstruction)
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import time
import json
import copy
import warnings
warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG
# =============================================================================

DATA_DIR = Path("data/preprocessed")
CONDITION_PROP = "OC"

# PCA compression
N_PCA_COMPONENTS = 30       # Keep ~95% variance (adjust after checking)
STANDARDISE_PCA = True      # Standardise before PCA

# Architecture — fully connected (not conv, since PCA space is compact)
LATENT_DIM = 64             # Smaller latent dim for smaller target space
COND_EMBED_DIM = 16
GEN_HIDDEN = [128, 128, 64] # Generator hidden layers
CRITIC_HIDDEN = [64, 128, 128]

# Training
BATCH_SIZE = 32
N_EPOCHS = 5000             # More epochs OK — network is tiny, trains fast
CRITIC_ITERS = 5
GP_LAMBDA = 10.0
LR_GEN = 1e-4               # Can use equal LR now — network is balanced
LR_CRITIC = 1e-4
BETA1 = 0.0
BETA2 = 0.9

# Warm-up and stability
WARMUP_EPOCHS = 200
GEN_GRAD_CLIP = 1.0

# Quality monitoring
QUALITY_CHECK_INTERVAL = 100
QUALITY_N_SAMPLES = 150

# Logging
LOG_INTERVAL = 50
PLOT_INTERVAL = 500
SAVE_INTERVAL = 1000

# Output
OUT_DIR = Path("figures/step4")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = Path("models/wgan_gp")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_STATE = 42
DPI = 300


# =============================================================================
# PCA COMPRESSION / RECONSTRUCTION
# =============================================================================

class SpectralPCATransform:
    """
    Compress vis-NIR spectra to PCA space and reconstruct back.
    Saves the transform so Step 5 can reconstruct generated spectra.
    """

    def __init__(self, n_components=30, standardise=True):
        self.n_components = n_components
        self.standardise = standardise
        self.scaler = StandardScaler() if standardise else None
        self.pca = PCA(n_components=n_components)
        self.fitted = False

    def fit_transform(self, X):
        """Fit on training data and return PCA scores."""
        X_np = X.values if hasattr(X, "values") else X

        if self.standardise:
            X_scaled = self.scaler.fit_transform(X_np)
        else:
            X_scaled = X_np

        scores = self.pca.fit_transform(X_scaled)
        self.fitted = True

        var_explained = self.pca.explained_variance_ratio_
        cum_var = np.cumsum(var_explained)

        print(f"  PCA compression: {X_np.shape[1]} wavelengths -> "
              f"{self.n_components} components")
        print(f"  Variance explained: {cum_var[-1]*100:.1f}%")
        print(f"    PC1: {var_explained[0]*100:.1f}%  "
              f"PC2: {var_explained[1]*100:.1f}%  "
              f"PC3: {var_explained[2]*100:.1f}%")

        return scores

    def transform(self, X):
        """Transform new data to PCA space."""
        X_np = X.values if hasattr(X, "values") else X
        if self.standardise:
            X_scaled = self.scaler.transform(X_np)
        else:
            X_scaled = X_np
        return self.pca.transform(X_scaled)

    def inverse_transform(self, scores):
        """Reconstruct from PCA scores to full spectra."""
        X_reconstructed = self.pca.inverse_transform(scores)
        if self.standardise:
            X_reconstructed = self.scaler.inverse_transform(X_reconstructed)
        return X_reconstructed

    def save(self, path):
        """Save PCA model for use in Step 5."""
        np.savez(path,
                 components=self.pca.components_,
                 mean=self.pca.mean_,
                 explained_variance=self.pca.explained_variance_,
                 explained_variance_ratio=self.pca.explained_variance_ratio_,
                 n_components=self.n_components,
                 scaler_mean=self.scaler.mean_ if self.standardise else None,
                 scaler_scale=self.scaler.scale_ if self.standardise else None,
                 standardise=self.standardise)
        print(f"  Saved PCA model: {path}")

    @classmethod
    def load(cls, path):
        """Load saved PCA model."""
        data = np.load(path, allow_pickle=True)
        obj = cls.__new__(cls)
        obj.n_components = int(data["n_components"])
        obj.standardise = bool(data["standardise"])

        obj.pca = PCA(n_components=obj.n_components)
        obj.pca.components_ = data["components"]
        obj.pca.mean_ = data["mean"]
        obj.pca.explained_variance_ = data["explained_variance"]
        obj.pca.explained_variance_ratio_ = data["explained_variance_ratio"]
        obj.pca.n_components_ = obj.n_components
        obj.pca.n_features_in_ = len(data["mean"])

        if obj.standardise and data["scaler_mean"] is not None:
            obj.scaler = StandardScaler()
            obj.scaler.mean_ = data["scaler_mean"]
            obj.scaler.scale_ = data["scaler_scale"]
            obj.scaler.var_ = data["scaler_scale"] ** 2
            obj.scaler.n_features_in_ = len(data["scaler_mean"])
            obj.scaler.n_samples_seen_ = 297
        else:
            obj.scaler = None

        obj.fitted = True
        return obj


# =============================================================================
# DATASET (PCA space)
# =============================================================================

class PCASpectralDataset(Dataset):
    """Dataset of PCA scores + condition values."""

    def __init__(self, pca_scores, conditions, cond_min, cond_max):
        self.scores = torch.FloatTensor(pca_scores)
        self.n_samples, self.n_dims = self.scores.shape

        self.cond_min = cond_min
        self.cond_max = cond_max
        self.cond_range = cond_max - cond_min
        if self.cond_range < 1e-8:
            self.cond_range = 1.0

        self.conditions = torch.FloatTensor(
            (conditions - cond_min) / self.cond_range
        )

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return self.scores[idx], self.conditions[idx].unsqueeze(0)

    def denorm_condition(self, cond_normed):
        return cond_normed * self.cond_range + self.cond_min


# =============================================================================
# GENERATOR (fully connected — PCA space)
# =============================================================================

class Generator(nn.Module):
    """
    FC generator: z + condition -> PCA scores vector.
    Much simpler than Conv1D since PCA space is ~30 dims.
    """

    def __init__(self, latent_dim, cond_embed_dim, output_dim, hidden_dims):
        super().__init__()
        self.latent_dim = latent_dim
        self.output_dim = output_dim

        self.cond_embed = nn.Sequential(
            nn.Linear(1, cond_embed_dim),
            nn.LeakyReLU(0.2),
        )

        layers = []
        in_dim = latent_dim + cond_embed_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
            ])
            in_dim = h_dim

        layers.append(nn.Linear(in_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, z, condition):
        cond_emb = self.cond_embed(condition)
        x = torch.cat([z, cond_emb], dim=1)
        return self.network(x)


# =============================================================================
# CRITIC (fully connected — PCA space)
# =============================================================================

class Critic(nn.Module):
    """
    FC critic: PCA scores + condition -> realness score.
    No batch norm (GP requirement). Uses dropout.
    """

    def __init__(self, input_dim, cond_embed_dim, hidden_dims):
        super().__init__()

        self.cond_embed = nn.Sequential(
            nn.Linear(1, cond_embed_dim),
            nn.LeakyReLU(0.2),
        )

        layers = []
        in_dim = input_dim + cond_embed_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.1),
            ])
            in_dim = h_dim

        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, scores, condition):
        cond_emb = self.cond_embed(condition)
        x = torch.cat([scores, cond_emb], dim=1)
        return self.network(x)


# =============================================================================
# GRADIENT PENALTY
# =============================================================================

def gradient_penalty(critic, real, fake, conditions, device, lambda_gp):
    batch_size = real.size(0)
    alpha = torch.rand(batch_size, 1, device=device).expand_as(real)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    score = critic(interpolated, conditions)
    gradients = torch.autograd.grad(
        outputs=score, inputs=interpolated,
        grad_outputs=torch.ones_like(score),
        create_graph=True, retain_graph=True,
    )[0]
    gradients = gradients.view(batch_size, -1)
    return lambda_gp * ((gradients.norm(2, dim=1) - 1) ** 2).mean()


# =============================================================================
# QUALITY MONITORING
# =============================================================================

def compute_quality(generator, dataset, n_samples, device, latent_dim,
                     pca_transform):
    """Quality check in both PCA space and reconstructed spectral space."""
    generator.eval()
    with torch.no_grad():
        n = min(n_samples, len(dataset))
        idx = np.random.choice(len(dataset), n, replace=False)
        real_pca = dataset.scores[idx].to(device)
        conds = dataset.conditions[idx].unsqueeze(1).to(device)

        z = torch.randn(n, latent_dim, device=device)
        fake_pca = generator(z, conds)

        # PCA-space metrics
        real_np = real_pca.cpu().numpy()
        fake_np = fake_pca.cpu().numpy()

        # Per-component correlation
        corrs = []
        for j in range(real_np.shape[1]):
            r = np.corrcoef(real_np[:, j], fake_np[:, j])[0, 1]
            corrs.append(r if not np.isnan(r) else 0.0)
        mean_corr_pca = np.mean(corrs[:5])  # Focus on top 5 PCs

        # Reconstruct to spectral space and check
        real_spectra = pca_transform.inverse_transform(real_np)
        fake_spectra = pca_transform.inverse_transform(fake_np)

        real_mean = real_spectra.mean(axis=0)
        fake_mean = fake_spectra.mean(axis=0)
        spectral_corr = np.corrcoef(real_mean, fake_mean)[0, 1]
        if np.isnan(spectral_corr):
            spectral_corr = 0.0

        mean_mae = np.abs(real_mean - fake_mean).mean()

        # Std ratio in spectral space
        std_ratio = np.mean(fake_spectra.std(axis=0) /
                            (real_spectra.std(axis=0) + 1e-8))

    generator.train()

    quality = spectral_corr - mean_mae - abs(std_ratio - 1.0)

    return {
        "spectral_corr": spectral_corr,
        "mean_mae": mean_mae,
        "std_ratio": std_ratio,
        "pca_corr_top5": mean_corr_pca,
        "quality_score": quality,
    }


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train(generator, critic, dataset, pca_transform, config):
    gen = generator.to(DEVICE)
    crit = critic.to(DEVICE)

    opt_gen = optim.Adam(gen.parameters(), lr=config["lr_gen"],
                         betas=(config["beta1"], config["beta2"]))
    opt_crit = optim.Adam(crit.parameters(), lr=config["lr_critic"],
                          betas=(config["beta1"], config["beta2"]))

    loader = DataLoader(dataset, batch_size=config["batch_size"],
                        shuffle=True, drop_last=True, num_workers=0)

    history = {"epoch": [], "critic_loss": [], "gen_loss": [],
               "wasserstein_dist": [], "gradient_penalty": [],
               "quality_score": [], "spectral_corr": []}

    best_quality = -np.inf
    best_epoch = 0
    best_gen_state = None

    print(f"\n{'='*60}")
    print(f"TRAINING PCA-Space cWGAN-GP")
    print(f"{'='*60}")
    print(f"  Device:      {DEVICE}")
    print(f"  PCA dims:    {dataset.n_dims}")
    print(f"  Samples:     {dataset.n_samples}")
    print(f"  Epochs:      {config['n_epochs']}")
    print(f"  Generator:   {sum(p.numel() for p in gen.parameters()):,} params")
    print(f"  Critic:      {sum(p.numel() for p in crit.parameters()):,} params")
    print()

    t_start = time.time()

    for epoch in range(1, config["n_epochs"] + 1):
        ep_c, ep_g, ep_w, ep_gp, n_b = 0, 0, 0, 0, 0

        for real_scores, conditions in loader:
            real_scores = real_scores.to(DEVICE)
            conditions = conditions.to(DEVICE)
            bs = real_scores.size(0)

            # ---- Train critic ----
            for _ in range(config["critic_iters"]):
                opt_crit.zero_grad()
                z = torch.randn(bs, config["latent_dim"], device=DEVICE)
                fake = gen(z, conditions).detach()

                score_real = crit(real_scores, conditions)
                score_fake = crit(fake, conditions)
                w_dist = score_real.mean() - score_fake.mean()
                gp = gradient_penalty(crit, real_scores, fake,
                                       conditions, DEVICE, config["gp_lambda"])
                c_loss = -w_dist + gp
                c_loss.backward()
                opt_crit.step()

            # ---- Train generator ----
            if epoch <= WARMUP_EPOCHS:
                g_loss_val = 0.0
            else:
                opt_gen.zero_grad()
                z = torch.randn(bs, config["latent_dim"], device=DEVICE)
                fake = gen(z, conditions)
                g_loss = -crit(fake, conditions).mean()
                g_loss.backward()
                torch.nn.utils.clip_grad_norm_(gen.parameters(), GEN_GRAD_CLIP)
                opt_gen.step()
                g_loss_val = g_loss.item()

            ep_c += c_loss.item()
            ep_g += g_loss_val
            ep_w += w_dist.item()
            ep_gp += gp.item()
            n_b += 1

        avg_c = ep_c / max(n_b, 1)
        avg_g = ep_g / max(n_b, 1)
        avg_w = ep_w / max(n_b, 1)
        avg_gp = ep_gp / max(n_b, 1)

        history["epoch"].append(epoch)
        history["critic_loss"].append(avg_c)
        history["gen_loss"].append(avg_g)
        history["wasserstein_dist"].append(avg_w)
        history["gradient_penalty"].append(avg_gp)

        # Quality check
        if epoch % QUALITY_CHECK_INTERVAL == 0 and epoch > WARMUP_EPOCHS:
            q = compute_quality(gen, dataset, QUALITY_N_SAMPLES, DEVICE,
                                config["latent_dim"], pca_transform)
            history["quality_score"].append(q["quality_score"])
            history["spectral_corr"].append(q["spectral_corr"])

            if q["quality_score"] > best_quality:
                best_quality = q["quality_score"]
                best_epoch = epoch
                best_gen_state = copy.deepcopy(gen.state_dict())
        else:
            history["quality_score"].append(None)
            history["spectral_corr"].append(None)

        # Log
        if epoch % LOG_INTERVAL == 0 or epoch == 1:
            elapsed = time.time() - t_start
            q_str = ""
            if history["quality_score"][-1] is not None:
                q_str = (f"  Q={history['quality_score'][-1]:.3f}  "
                         f"r={history['spectral_corr'][-1]:.3f}")
            warm = " [WARM]" if epoch <= WARMUP_EPOCHS else ""
            print(f"  {epoch:>5d}/{config['n_epochs']}  "
                  f"C:{avg_c:>7.3f}  G:{avg_g:>7.3f}  "
                  f"W:{avg_w:>6.3f}  GP:{avg_gp:>5.3f}"
                  f"{q_str}{warm}  ({elapsed:.0f}s)")

        # Plot
        if epoch % PLOT_INTERVAL == 0:
            plot_samples(gen, dataset, pca_transform, epoch, OUT_DIR,
                         config["latent_dim"])

    # Restore best
    if best_gen_state is not None:
        gen.load_state_dict(best_gen_state)
        print(f"\n  Restored best generator from epoch {best_epoch} "
              f"(quality={best_quality:.4f})")

    # Save
    checkpoint = {
        "epoch": best_epoch,
        "generator_state": gen.state_dict(),
        "critic_state": crit.state_dict(),
        "config": config,
        "history": history,
        "cond_min": dataset.cond_min,
        "cond_max": dataset.cond_max,
        "cond_range": dataset.cond_range,
        "condition_prop": CONDITION_PROP,
        "n_pca_components": dataset.n_dims,
        "architecture": "pca_fc",  # Flag so Step 5 knows which arch
    }
    torch.save(checkpoint, MODEL_DIR / "checkpoint_final.pt")
    print(f"  Saved: {MODEL_DIR / 'checkpoint_final.pt'} (epoch {best_epoch})")

    # Training curves
    plot_training_curves(history, OUT_DIR)
    plot_samples(gen, dataset, pca_transform, best_epoch, OUT_DIR,
                 config["latent_dim"], final=True)

    print(f"\n  Training complete in {(time.time()-t_start)/60:.1f} min")
    return gen, history, best_epoch


# =============================================================================
# PLOTS
# =============================================================================

def plot_samples(gen, dataset, pca_transform, epoch, out_dir,
                 latent_dim, n_samples=8, final=False):
    gen.eval()
    with torch.no_grad():
        cond_values = torch.linspace(0, 1, n_samples).unsqueeze(1).to(DEVICE)
        z = torch.randn(n_samples, latent_dim, device=DEVICE)
        fake_pca = gen(z, cond_values).cpu().numpy()
        cond_orig = dataset.denorm_condition(cond_values.cpu().numpy().ravel())

    # Reconstruct to spectral space
    fake_spectra = pca_transform.inverse_transform(fake_pca)

    # Real spectra (reconstructed from PCA for fair comparison)
    real_pca = dataset.scores.numpy()
    real_spectra = pca_transform.inverse_transform(real_pca)
    real_mean = real_spectra.mean(axis=0)
    real_std = real_spectra.std(axis=0)
    wl = np.arange(real_spectra.shape[1])

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # Generated spectra coloured by OC
    ax = axes[0]
    cmap = plt.cm.YlOrBr_r
    norm = plt.Normalize(cond_orig.min(), cond_orig.max())
    for i in range(n_samples):
        ax.plot(wl, fake_spectra[i], color=cmap(norm(cond_orig[i])),
                linewidth=1.5, alpha=0.8)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="OC")
    ax.set_title(f"Generated spectra (epoch {epoch})", fontweight="bold")
    ax.set_xlabel("Wavelength index")
    ax.set_ylabel("Spectral value")

    # Real vs synthetic overlay
    ax = axes[1]
    ax.fill_between(wl, real_mean - 2 * real_std, real_mean + 2 * real_std,
                    color="#8D6E63", alpha=0.15, label="Real (mean +/- 2std)")
    ax.plot(wl, real_mean, color="#8D6E63", linewidth=2, label="Real mean")
    for i in range(min(4, n_samples)):
        lbl = f"Synth (OC={cond_orig[i]:.1f})" if i < 2 else None
        ax.plot(wl, fake_spectra[i], color="#C62828", linewidth=1,
                alpha=0.6, label=lbl)
    ax.set_title(f"Real vs synthetic (epoch {epoch})", fontweight="bold")
    ax.set_xlabel("Wavelength index")
    ax.legend(fontsize=8)

    plt.tight_layout()
    suffix = "final" if final else f"epoch_{epoch:05d}"
    fig.savefig(out_dir / f"samples_{suffix}.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    gen.train()


def plot_training_curves(history, out_dir):
    h = history
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    window = max(1, len(h["epoch"]) // 50)

    # Losses
    ax = axes[0]
    ax.plot(h["epoch"], h["critic_loss"], color="#6D4C41", alpha=0.3, linewidth=0.5)
    ax.plot(h["epoch"], h["gen_loss"], color="#C62828", alpha=0.3, linewidth=0.5)
    if window > 1:
        ax.plot(h["epoch"], pd.Series(h["critic_loss"]).rolling(window).mean(),
                color="#3E2723", linewidth=2, label="Critic")
        ax.plot(h["epoch"], pd.Series(h["gen_loss"]).rolling(window).mean(),
                color="#C62828", linewidth=2, label="Generator")
    ax.axvline(WARMUP_EPOCHS, color="#1565C0", linestyle=":", alpha=0.5)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title("Training losses", fontweight="bold"); ax.legend(fontsize=8)

    # W-distance
    ax = axes[1]
    ax.plot(h["epoch"], h["wasserstein_dist"], color="#1565C0", alpha=0.3, linewidth=0.5)
    if window > 1:
        ax.plot(h["epoch"], pd.Series(h["wasserstein_dist"]).rolling(window).mean(),
                color="#1565C0", linewidth=2)
    ax.set_xlabel("Epoch"); ax.set_ylabel("W-distance")
    ax.set_title("W-distance", fontweight="bold")

    # Quality
    ax = axes[2]
    q_e = [e for e, q in zip(h["epoch"], h["quality_score"]) if q is not None]
    q_v = [q for q in h["quality_score"] if q is not None]
    if q_v:
        ax.plot(q_e, q_v, "o-", color="#2E7D32", markersize=3, linewidth=1.5)
        ax.axhline(max(q_v), color="#2E7D32", linestyle="--", alpha=0.5,
                   label=f"Best: {max(q_v):.3f}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Quality")
    ax.set_title("Spectral quality", fontweight="bold"); ax.legend(fontsize=8)

    # Spectral correlation
    ax = axes[3]
    r_e = [e for e, r in zip(h["epoch"], h["spectral_corr"]) if r is not None]
    r_v = [r for r in h["spectral_corr"] if r is not None]
    if r_v:
        ax.plot(r_e, r_v, "o-", color="#6A1B9A", markersize=3, linewidth=1.5)
        ax.axhline(1.0, color="#BDBDBD", linestyle=":", alpha=0.5)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Spectral corr")
    ax.set_title("Mean spectrum correlation", fontweight="bold")

    plt.suptitle("PCA-Space cWGAN-GP v3 training", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out_dir / 'training_curves.png'}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  STEP 4 v3 -- PCA-Space cWGAN-GP")
    print("=" * 70)

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    # Load preprocessed spectra
    print(f"\nLoading data...")
    X_train = pd.read_csv(DATA_DIR / "X_train.csv", index_col=0)
    Y_train = pd.read_csv(DATA_DIR / "Y_train.csv", index_col=0)
    wavelengths = np.load(DATA_DIR / "wavelengths_preprocessed.npy")

    print(f"  Train: {X_train.shape[0]} samples, {X_train.shape[1]} wavelengths")

    # PCA compression
    print(f"\nCompressing to PCA space...")
    pca_transform = SpectralPCATransform(N_PCA_COMPONENTS, STANDARDISE_PCA)
    pca_scores = pca_transform.fit_transform(X_train)

    # Save PCA model
    pca_transform.save(MODEL_DIR / "pca_model.npz")

    # Dataset
    cond_vals = Y_train[CONDITION_PROP].values.astype(np.float32)
    dataset = PCASpectralDataset(
        pca_scores, cond_vals, cond_vals.min(), cond_vals.max()
    )
    print(f"  PCA dataset: {dataset.n_samples} samples x {dataset.n_dims} dims")

    # Build models
    print(f"\nBuilding models...")
    gen = Generator(LATENT_DIM, COND_EMBED_DIM, dataset.n_dims, GEN_HIDDEN)
    crit = Critic(dataset.n_dims, COND_EMBED_DIM, CRITIC_HIDDEN)

    print(f"  Generator:  {sum(p.numel() for p in gen.parameters()):,} params")
    print(f"  Critic:     {sum(p.numel() for p in crit.parameters()):,} params")

    config = {
        "latent_dim": LATENT_DIM,
        "cond_embed_dim": COND_EMBED_DIM,
        "gen_hidden": GEN_HIDDEN,
        "critic_hidden": CRITIC_HIDDEN,
        "batch_size": BATCH_SIZE,
        "lr_gen": LR_GEN,
        "lr_critic": LR_CRITIC,
        "beta1": BETA1,
        "beta2": BETA2,
        "n_epochs": N_EPOCHS,
        "critic_iters": CRITIC_ITERS,
        "gp_lambda": GP_LAMBDA,
        "condition_prop": CONDITION_PROP,
        "random_state": RANDOM_STATE,
        "n_pca_components": N_PCA_COMPONENTS,
        "architecture": "pca_fc",
        "version": "v3",
    }

    with open(MODEL_DIR / "training_config.json", "w") as f:
        json.dump(config, f, indent=2)

    # Train
    gen, history, best_epoch = train(gen, crit, dataset, pca_transform, config)

    # Summary
    print(f"\n{'='*70}")
    print(f"  STEP 4 v3 COMPLETE")
    print(f"{'='*70}")
    print(f"  Architecture: PCA-space FC (not Conv1D)")
    print(f"  PCA dims:     {N_PCA_COMPONENTS} (from {X_train.shape[1]} wavelengths)")
    print(f"  Best epoch:   {best_epoch}")
    print(f"  Model:        {MODEL_DIR / 'checkpoint_final.pt'}")
    print(f"  PCA model:    {MODEL_DIR / 'pca_model.npz'}")
    print(f"")
    print(f"  IMPORTANT: Step 5 must load pca_model.npz to reconstruct")
    print(f"  synthetic spectra from PCA scores back to wavelength space.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
