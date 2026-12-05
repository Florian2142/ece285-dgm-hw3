"""HW3 settings. YAML files in configs/ override these defaults; the CLI overrides YAML.

Add fields freely (for example to ModelConfig when your architecture needs a new
knob); YAML files and ``key=value`` overrides can then set them. Use a sentinel such
as 0 for "off" instead of ``X | None`` types.
"""

from dataclasses import dataclass, field


@dataclass
class DataConfig:
    image_size: int = 64  # histopathology patches are image_size x image_size, RGB, in [0, 1]
    batch_size: int = 64
    num_workers: int = 0  # the data sit in memory; 0 is fastest (and safest on Windows)


@dataclass
class ModelConfig:
    base_channels: int = 64  # width of the first U-Net level; scaled by channel_mults
    channel_mults: list[int] = field(default_factory=lambda: [1, 2, 4])  # e.g. 64 -> 128 -> 256
    time_emb_dim: int = 128  # width of the sinusoidal time embedding and time MLP
    num_groups: int = 8  # GroupNorm groups in each ResBlock (clamped via gcd for small widths)
    dropout: float = 0.0  # optional dropout inside ResBlocks; 0 = off


@dataclass
class DiffusionConfig:
    num_timesteps: int = 1000  # T: number of discrete diffusion steps
    schedule: str = "linear"  # "linear" (Ho et al., 2020) or "cosine" (Nichol & Dhariwal, 2021)
    beta_start: float = 1e-4  # linear schedule start
    beta_end: float = 0.02  # linear schedule end
    cosine_s: float = 0.008  # offset s of the cosine schedule
    variance: str = (
        "fixed_small"  # DDPM reverse variance: "fixed_small" (beta_tilde) or "fixed_large" (beta)
    )
    clip_denoised: bool = True  # clamp predicted x_0 to [-1, 1] inside DDPM/DDIM reverse steps


@dataclass
class TrainConfig:
    epochs: int = 100
    loss: str = "simple"  # "simple" (L_simple MSE), "l1", or "min_snr" (losses.py)
    min_snr_gamma: float = 5.0  # gamma cap for Min-SNR weighting (Hang et al., 2023)
    lr: float = 2e-4
    weight_decay: float = 0.0  # AdamW decoupled weight decay; 0 = plain Adam
    lr_schedule: str = "cosine"  # "none" or "cosine"
    warmup_epochs: int = 5  # linear LR warm-up over the first N epochs; 0 = off
    grad_clip_norm: float = 1.0  # max global gradient norm; 0 = off
    ema_decay: float = 0.995  # exponential moving average of weights for sampling; 0 = off
    augment: str = "dihedral"  # "none", "hflip", or "dihedral" (random flip + 90-deg rotation)
    seed: int = 0
    device: str = "auto"  # "auto" (CUDA if available), "cuda", or "cpu"
    sample_every: int = 10  # save a 64-image progress grid every N epochs (and epoch 1 / last)
    sample_method: str = "ddim"  # sampler for progress grids and val FID: ddpm / ddim / sde / ode
    sample_steps: int = 50  # reverse steps during training previews & val FID (0 = all T steps)
    fid_every: int = 20  # FID on the validation split every N epochs (picks best.pt); 0 = off
    fid_samples: int = 500  # images per validation FID (clamped to the size of the val split)
    max_batches_per_epoch: int = 0  # 0 = all; small values make quick smoke runs


@dataclass
class EvalConfig:
    checkpoint: str = (
        "best"  # "best" (lowest val FID-2048, or lowest val loss if FID off) or "last"
    )
    use_ema: bool = True  # sample from the EMA weights when the run has them
    sampler: str = "ddim"  # "ddpm", "ddim", "sde" (reverse VP-SDE), or "ode" (Probability Flow ODE)
    sample_steps: int = 50  # number of reverse steps (0 = all diffusion.num_timesteps steps)
    ddim_eta: float = 0.0  # DDIM stochasticity: 0 = deterministic ODE, 1 = DDPM-level noise
    reference_split: str = "test"  # real histopathology split that FID compares against
    num_samples: int = 0  # images per FID/IS estimate; 0 = full reference split
    repeats: int = 3  # independent sets of generated images -> mean and std
    batch_size: int = 64
    real_baseline: bool = True  # also score real training patches against the reference
    seed: int = 1234


@dataclass
class Config:
    name: str = "diffusion"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
