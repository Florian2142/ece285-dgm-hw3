"""Train the HW3 denoising diffusion model on histopathology images. >>> diffusion_step is yours. <<<

    uv run python -m hw3.train                                   # configs/base.yaml
    uv run python -m hw3.train --config homeworks/hw3/configs/smoke.yaml
    uv run python -m hw3.train diffusion.schedule=cosine train.loss=min_snr name=ddpm-cosine

One training step per batch, as in Algorithm 1 of Ho et al. (2020) / Lecture 6 slide 27:
sample timesteps t, corrupt x_0 -> x_t with q_sample, predict eps_theta(x_t, t), compute
diffusion_loss, and take one optimizer step (``diffusion_step``). After every epoch: held-out
validation loss (overall and across low/mid/high noise buckets, using deterministic seeded
timesteps), optional periodic validation FID (which picks ``best.pt`` when enabled; otherwise
lowest validation loss picks ``best.pt``), EMA weight tracking, sample grids from fixed x_T,
and live TensorBoard logging (``uv run tensorboard --logdir runs/hw3``).

Check your training step with:

    uv run pytest homeworks/hw3 -k train_step

Each run writes runs/hw3/<timestamp>-<name>/:
    config.yaml        the exact settings (re-load it to reproduce the run)
    env.json           versions, GPU, git revision, parameter and image counts
    metrics.csv        one row per epoch: train/val loss, noise-level val losses, val FID, lr, time
    steps.csv          one row per training batch
    tensorboard/       the same numbers plus sample images, for TensorBoard
    checkpoints/       last.pt and best.pt (includes EMA weights when ema_decay > 0)
    samples/           epoch_XXX.png: the same 64 fixed x_T denoised across epochs
    loss_curves.pdf    the curves, updated every epoch (also .png)
    summary.json       best epoch, final numbers, training time
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dgm.data.histopathology import Histopathology
from dgm.evaluation.metrics import InceptionScorer
from dgm.training.checkpoint import save_checkpoint
from dgm.training.loggers import CSVLogger, create_tqdm_bar, read_csv
from dgm.training.runs import create_run_dir, write_json
from dgm.utils.config import add_config_args, load_config, save_config
from dgm.utils.misc import count_parameters, environment_info, get_device, seed_everything
from dgm.utils.viz import plot_metric_panels, save_image_grid
from hw3.config import Config, TrainConfig
from hw3.losses import diffusion_loss
from hw3.models import Diffusion, UNet, to_model_range

EXPERIMENT = "hw3"
DEFAULT_CONFIG = Path(__file__).parent / "configs" / "base.yaml"
CURVES = (
    ("Diffusion loss", (("train/loss", "train"), ("val/loss", "val"), ("val/ema_loss", "val EMA"))),
    (
        "Val loss by noise level",
        (("val/loss_low_t", "low t"), ("val/loss_mid_t", "mid t"), ("val/loss_high_t", "high t")),
    ),
    ("FID-2048 (val)", (("val/fid_2048", "val"),)),
)
NO_FID = {"fid": math.nan, "fid_2048": math.nan, "inception_score": math.nan}

Batch = tuple[Tensor, Tensor]


# ---------------------------------------------------------------------------------------
# One training step (Ho et al., 2020, Alg. 1): YOUR CODE. Everything below runs it.
# ---------------------------------------------------------------------------------------


def diffusion_step(
    model: Diffusion,
    x_0: Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    loss: str = "simple",
    min_snr_gamma: float = 5.0,
    grad_clip_norm: float = 0.0,
) -> dict[str, float]:
    """One update of ``model.denoiser`` on clean images ``x_0 [B, ...]`` in [-1, 1].

    Returns ``{"loss": float}``.
    """

    ########################################################################
    # TODO: Implement one DDPM training step (Ho et al., 2020, Alg. 1;     #
    # Lecture 6 slide 27):                                                 #
    #                                                                      #
    # 1. Sample integer timesteps t ~ Uniform({0, ..., T - 1}) of shape    #
    #    [B] on x_0.device (T = model.num_timesteps).                      #
    # 2. Corrupt x_0 -> (x_t, noise) using model.q_sample(x_0, t).         #
    # 3. Predict the noise: eps_pred = model.denoiser(x_t, t).             #
    # 4. Compute scalar loss via diffusion_loss(                           #
    #        eps_pred, noise, kind=loss,                                   #
    #        alphas_cumprod_t=model.alphas_cumprod[t],                     #
    #        min_snr_gamma=min_snr_gamma,                                  #
    #    ).                                                                #
    # 5. Zero gradients, backpropagate, clip gradients if                  #
    #    grad_clip_norm > 0 (torch.nn.utils.clip_grad_norm_), step optim.  #
    # 6. Return {"loss": loss_val.item()}.                                 #
    #                                                                      #
              #
    ########################################################################


    t = torch.randint(0, model.num_timesteps, (x_0.shape[0],), device=x_0.device)
    x_t, noise = model.q_sample(x_0, t)
    eps_pred = model.denoiser(x_t, t)
    loss_val = diffusion_loss(
        eps_pred,
        noise,
        kind=loss,
        alphas_cumprod_t=model.alphas_cumprod[t],
        min_snr_gamma=min_snr_gamma,
    )
    optimizer.zero_grad(set_to_none=True) # never forget that zero
    loss_val.backward()
    if grad_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(model.denoiser.parameters(), grad_clip_norm)
    optimizer.step()
    return {"loss": loss_val.item()}


# ---------------------------------------------------------------------------------------
# Plumbing: data, augmentation, validation, EMA, logging, checkpoints.
# ---------------------------------------------------------------------------------------


def build_model(cfg: Config) -> Diffusion:
    denoiser = UNet(cfg.model, image_size=cfg.data.image_size, in_channels=3)
    return Diffusion(
        denoiser, cfg.diffusion, image_shape=(3, cfg.data.image_size, cfg.data.image_size)
    )


def make_loader(split: str, cfg: Config, *, shuffle: bool) -> DataLoader:
    return DataLoader(
        Histopathology(split, cfg.data.image_size),
        batch_size=cfg.data.batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(cfg.train.seed) if shuffle else None,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def augment_batch(x: Tensor, mode: str) -> Tensor:
    """Symmetry-preserving augmentation for top-down histopathology slides.

    - ``"none"``: no augmentation
    - ``"hflip"``: random horizontal mirror (p = 0.5)
    - ``"dihedral"``: random horizontal flip + random 0/90/180/270-degree rotation (D4 group, 8x)
    """
    if mode == "none":
        return x
    if mode not in ("hflip", "dihedral"):
        raise ValueError(f"Unknown augment mode: {mode!r} (choose 'none', 'hflip', or 'dihedral')")
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    if mode == "dihedral":
        vflip = torch.rand(len(x), device=x.device) < 0.5
        x = torch.where(vflip[:, None, None, None], x.flip(-2), x)
        transpose = torch.rand(len(x), device=x.device) < 0.5
        x = torch.where(transpose[:, None, None, None], x.transpose(-2, -1), x)
    return x


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainConfig
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Optional linear warm-up + cosine decay over ``cfg.epochs``."""
    if cfg.lr_schedule not in ("none", "cosine"):
        raise ValueError(f"Unknown lr_schedule: {cfg.lr_schedule!r}")
    if cfg.warmup_epochs <= 0 and cfg.lr_schedule == "none":
        return None
    warmup = max(0, cfg.warmup_epochs)
    total = max(1, cfg.epochs)

    def lr_lambda(epoch_idx: int) -> float:
        # epoch_idx is 0-based (0 .. epochs - 1)
        if warmup > 0 and epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        if cfg.lr_schedule == "cosine":
            progress = (epoch_idx - warmup) / max(1, total - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def training_step(
    model: Diffusion,
    batch: Batch,
    optimizer: torch.optim.Optimizer,
    *,
    cfg: TrainConfig,
    device: torch.device,
    ema: AveragedModel | None = None,
) -> dict[str, float]:
    """Prepare one batch, call your ``diffusion_step``, and update the EMA shadow weights."""
    model.train()
    x, _ = batch
    x = to_model_range(x.to(device, non_blocking=True))
    x = augment_batch(x, cfg.augment)
    terms = diffusion_step(
        model,
        x,
        optimizer,
        loss=cfg.loss,
        min_snr_gamma=cfg.min_snr_gamma,
        grad_clip_norm=cfg.grad_clip_norm,
    )
    if ema is not None:
        ema.update_parameters(model)
    return terms


@torch.no_grad()
def validation_step(
    model: Diffusion,
    batch: Batch,
    *,
    batch_index: int,
    cfg: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    """Validation loss overall and at low / mid / high noise levels (deterministic timesteps)."""
    model.eval()
    x = to_model_range(batch[0].to(device, non_blocking=True))
    b = len(x)
    t_max = model.num_timesteps
    gen = torch.Generator().manual_seed(cfg.seed + 10_000 + batch_index)

    t = torch.randint(0, t_max, (b,), generator=gen).to(device)
    noise = torch.randn(x.shape, generator=gen).to(device=device, dtype=x.dtype)
    x_t, _ = model.q_sample(x, t, noise=noise)
    eps_pred = model.denoiser(x_t, t)
    total_loss = diffusion_loss(
        eps_pred,
        noise,
        kind=cfg.loss,
        alphas_cumprod_t=model.alphas_cumprod[t],
        min_snr_gamma=cfg.min_snr_gamma,
    ).item()

    # Noise-level diagnostics (low / mid / high t): compare fine detail vs. coarse structure.
    third = max(1, t_max // 3)
    buckets = {
        "loss_low_t": (0, third),
        "loss_mid_t": (third, min(t_max, 2 * third)),
        "loss_high_t": (min(t_max - 1, 2 * third), t_max),
    }
    out = {"loss": total_loss}
    for name, (lo, hi) in buckets.items():
        tb = torch.randint(lo, max(lo + 1, hi), (b,), generator=gen).to(device)
        nb = torch.randn(x.shape, generator=gen).to(device=device, dtype=x.dtype)
        xt_b, _ = model.q_sample(x, tb, noise=nb)
        pred_b = model.denoiser(xt_b, tb)
        out[name] = diffusion_loss(
            pred_b,
            nb,
            kind=cfg.loss,
            alphas_cumprod_t=model.alphas_cumprod[tb],
            min_snr_gamma=cfg.min_snr_gamma,
        ).item()
    return out


def run_epoch(
    step: Callable[[int, Batch], dict[str, float]],
    loader: DataLoader,
    *,
    desc: str,
    max_batches: int = 0,
    on_step: Callable[[int, dict[str, float]], None] | None = None,
) -> dict[str, float]:
    """Apply ``step(batch_index, batch)`` to every batch; return per-image averages."""
    total = min(max_batches, len(loader)) if max_batches else len(loader)
    if total == 0:
        raise ValueError(f"{desc}: no batches (is the batch size larger than the split?)")
    totals: dict[str, float] = defaultdict(float)
    seen = 0
    loop = create_tqdm_bar(loader, desc=desc, total=total)
    for i, batch in loop:
        if i >= total:
            break
        values = step(i, batch)
        bad = {name: value for name, value in values.items() if not math.isfinite(value)}
        if bad:
            raise FloatingPointError(f"{desc}: {bad} in batch {i}: {values}")
        seen += len(batch[0])
        for name, value in values.items():
            totals[name] += value * len(batch[0])
        loop.set_postfix(loss=f"{totals.get('loss', 0) / seen:.4f}")
        if on_step is not None:
            on_step(i, values)
    loop.close()
    return {name: total_value / seen for name, total_value in totals.items()}


@torch.no_grad()
def generate(
    model: Diffusion,
    n: int,
    batch_size: int,
    device: torch.device,
    *,
    sampler: str = "ddim",
    steps: int = 50,
    eta: float = 0.0,
) -> Tensor:
    """``n`` new images ``[n, 3, H, W]`` in [0, 1] on the CPU, from ``model.sample`` in eval mode."""
    was_training = model.training
    model.eval()
    chunks = [
        model.sample(min(batch_size, n - start), device, sampler=sampler, steps=steps, eta=eta)
        .float()
        .cpu()
        for start in range(0, n, batch_size)
    ]
    model.train(was_training)
    return torch.cat(chunks)


@torch.no_grad()
def save_progress_images(
    sampler_model: Diffusion,
    fixed_x_T: Tensor,
    folder: Path,
    epoch: int,
    *,
    sample_method: str = "ddim",
    sample_steps: int = 50,
) -> Tensor:
    """Denoise the SAME 64 initial noise tensors every epoch so the grids show progress."""
    was_training = sampler_model.training
    sampler_model.eval()
    images = sampler_model.sample(
        len(fixed_x_T),
        fixed_x_T.device,
        sampler=sample_method,
        steps=sample_steps,
        x_T=fixed_x_T,
    )
    save_image_grid(images, folder / f"epoch_{epoch:03d}.png", nrow=8)
    sampler_model.train(was_training)
    return images


def random_subset(images: Tensor, n: int, seed: int) -> Tensor:
    """``n`` images in deterministic random order."""
    n = min(n, len(images))
    return images[torch.randperm(len(images), generator=torch.Generator().manual_seed(seed))[:n]]


def train_model(
    model: Diffusion,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    tb_logger: SummaryWriter,
    *,
    cfg: TrainConfig,
    run_dir: Path,
    device: torch.device,
) -> dict:
    """The training loop: each epoch is one pass over train, then validation, plus previews/FID."""
    epoch_log = CSVLogger(run_dir / "metrics.csv")
    step_log = CSVLogger(run_dir / "steps.csv")
    fixed_x_T = torch.randn(
        (64, *model.image_shape), generator=torch.Generator().manual_seed(cfg.seed)
    ).to(device)

    ema = None
    if cfg.ema_decay > 0:
        ema = AveragedModel(
            model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema_decay), use_buffers=True
        )
    sampler_model = ema.module if ema is not None else model
    scheduler = build_scheduler(optimizer, cfg)

    scorer, fid_real = None, None
    if cfg.fid_every > 0:
        fid_real = random_subset(val_loader.dataset.as_float(), cfg.fid_samples, cfg.seed)
        scorer = InceptionScorer(device)

    global_step = 0

    def log_step(batch_index: int, values: dict[str, float]) -> None:
        nonlocal global_step
        step_log.log({"epoch": epoch, "batch": batch_index, **values})
        for name, value in values.items():
            tb_logger.add_scalar(f"step/{name}", value, global_step)
        global_step += 1

    best_epoch = 0
    best_val_loss = math.inf
    best_val_fid = math.inf
    start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_stats = run_epoch(
            lambda _i, batch: training_step(
                model, batch, optimizer, cfg=cfg, device=device, ema=ema
            ),
            train_loader,
            desc=f"Training Epoch [{epoch}/{cfg.epochs}]",
            max_batches=cfg.max_batches_per_epoch,
            on_step=log_step,
        )
        # val/loss* use the RAW weights, like train/loss, so the train-val gap is like-for-like.
        val_stats = run_epoch(
            lambda i, batch: validation_step(model, batch, batch_index=i, cfg=cfg, device=device),
            val_loader,
            desc=f"Validation Epoch [{epoch}/{cfg.epochs}]",
            max_batches=cfg.max_batches_per_epoch,
        )
        if ema is not None:  # the EMA weights are the ones that sample: log their loss too
            ema_stats = run_epoch(
                lambda i, batch: validation_step(
                    sampler_model, batch, batch_index=i, cfg=cfg, device=device
                ),
                val_loader,
                desc=f"Validation EMA [{epoch}/{cfg.epochs}]",
                max_batches=cfg.max_batches_per_epoch,
            )
            val_stats["ema_loss"] = ema_stats["loss"]

        last_epoch = epoch == cfg.epochs
        scores = NO_FID
        if scorer is not None and (epoch % cfg.fid_every == 0 or last_epoch):
            fake = generate(
                sampler_model,
                len(fid_real),
                train_loader.batch_size or 64,
                device,
                sampler=cfg.sample_method,
                steps=cfg.sample_steps,
            )
            scores = scorer(fake, fid_real)
        val_stats |= scores

        if scheduler is not None:
            scheduler.step()

        elapsed = time.perf_counter() - start
        epoch_log.log(
            {
                "epoch": epoch,
                "lr": current_lr,
                **{f"train/{k}": v for k, v in train_stats.items()},
                **{f"val/{k}": v for k, v in val_stats.items()},
                "time_s": round(elapsed, 2),
            }
        )
        for split, stats in (("train", train_stats), ("val", val_stats)):
            for name, value in stats.items():
                if math.isfinite(value):
                    tb_logger.add_scalar(f"{split}/{name}", value, epoch)
        tb_logger.add_scalar("train/lr", current_lr, epoch)

        extra: dict = {}
        if ema is not None:
            extra["ema"] = ema.module.state_dict()
        save_checkpoint(
            run_dir / "checkpoints" / "last.pt",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            **extra,
        )

        # Pick best.pt by validation FID-2048 when FID is enabled, else by the validation loss
        # of the weights that sample (EMA when on). best_val_loss is the one at the best epoch.
        fid_2048 = scores["fid_2048"]
        val_loss = val_stats.get("ema_loss", val_stats["loss"])
        is_best = False
        if scorer is not None:
            if math.isfinite(fid_2048) and fid_2048 < best_val_fid:
                best_val_fid = fid_2048
                best_val_loss = val_loss
                best_epoch = epoch
                is_best = True
        elif val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            is_best = True
        if is_best:
            save_checkpoint(
                run_dir / "checkpoints" / "best.pt",
                model=model,
                epoch=epoch,
                val_loss=val_loss,
                val_fid_2048=fid_2048,
                **({"ema": extra["ema"]} if ema is not None else {}),
            )

        if epoch % cfg.sample_every == 0 or epoch == 1 or last_epoch:
            images = save_progress_images(
                sampler_model,
                fixed_x_T,
                run_dir / "samples",
                epoch,
                sample_method=cfg.sample_method,
                sample_steps=cfg.sample_steps,
            )
            tb_logger.add_images("samples/fixed_x_T", images, epoch)
        plot_metric_panels(read_csv(run_dir / "metrics.csv"), run_dir / "loss_curves", CURVES)

        fid_text = f"  val FID-2048 {fid_2048:.1f}" if math.isfinite(fid_2048) else ""
        ema_text = f"  val EMA {val_stats['ema_loss']:.4f}" if "ema_loss" in val_stats else ""
        print(
            f"epoch {epoch:3d}/{cfg.epochs}  train {train_stats['loss']:.4f}  "
            f"val {val_stats['loss']:.4f}{ema_text} (low {val_stats['loss_low_t']:.4f} / "
            f"mid {val_stats['loss_mid_t']:.4f} / high {val_stats['loss_high_t']:.4f})"
            f"{fid_text}  lr {current_lr:.1e}  {elapsed:.0f}s",
            flush=True,
        )

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
        "best_val_fid_2048": best_val_fid
        if (scorer is not None and math.isfinite(best_val_fid))
        else None,
        "final_train": train_stats,
        "final_val": val_stats,
        "epochs_completed": cfg.epochs,
        "train_time_s": round(time.perf_counter() - start, 1),
    }


def train(cfg: Config, *, model: Diffusion | None = None, run_dir: Path | None = None) -> Path:
    """Build everything from ``cfg`` (default: your UNet + Diffusion), then train."""
    seed_everything(cfg.train.seed)
    device = get_device(cfg.train.device)
    torch.backends.cudnn.benchmark = True

    train_loader = make_loader("train", cfg, shuffle=True)
    val_loader = make_loader("val", cfg, shuffle=False)
    model = (model if model is not None else build_model(cfg)).to(device)
    optimizer = torch.optim.AdamW(
        model.denoiser.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )

    run_dir = run_dir if run_dir is not None else create_run_dir(EXPERIMENT, cfg.name)
    save_config(cfg, run_dir / "config.yaml")
    n_params = count_parameters(model.denoiser)
    write_json(
        run_dir / "env.json",
        {
            **environment_info(),
            "device": str(device),
            "parameters": n_params,
            "images": {"train": len(train_loader.dataset), "val": len(val_loader.dataset)},
        },
    )
    print(f"run folder: {run_dir}")
    print(
        f"device {device} | {n_params:,} parameters | "
        f"{len(train_loader.dataset)} train / {len(val_loader.dataset)} val histopathology images"
    )

    tb_logger = SummaryWriter(log_dir=str(run_dir / "tensorboard"))
    try:
        summary = train_model(
            model,
            train_loader,
            val_loader,
            optimizer,
            tb_logger,
            cfg=cfg.train,
            run_dir=run_dir,
            device=device,
        )
    finally:
        tb_logger.close()
    write_json(run_dir / "summary.json", summary)
    if summary["best_val_fid_2048"] is not None:
        best_text = (
            f"best val FID-2048 {summary['best_val_fid_2048']:.1f} at epoch {summary['best_epoch']}"
        )
    else:
        best_text = f"best val loss {summary['best_val_loss']:.4f} at epoch {summary['best_epoch']}"
    print(f"{best_text} -> {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_args(parser, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    cfg = load_config(Config, args.config, args.overrides)
    try:
        train(cfg)
    except NotImplementedError as err:
        raise SystemExit(
            f"\nNot implemented yet: {err}\n"
            "Finish the TODOs in homeworks/hw3/models/unet.py, models/diffusion.py, "
            "losses.py, and train.py, then check:\n"
            "    uv run pytest homeworks/hw3"
        ) from None


if __name__ == "__main__":
    main()
