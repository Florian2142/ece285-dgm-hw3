"""Evaluate a trained HW3 diffusion run: samples, denoising trajectory, FID and Inception Score.

    uv run python -m hw3.evaluate                                        # latest run, best ckpt
    uv run python -m hw3.evaluate eval.sampler=ode eval.sample_steps=100 # compare samplers!
    uv run python -m hw3.evaluate --run <name> eval.repeats=5
    uv run python -m hw3.evaluate --no-scores                            # image grids only

Writes <run>/eval/:
    samples.png       64 new histopathology images from x_T ~ N(0, I)
    trajectory.png    8 rows: reverse denoising x_T -> ... -> x_0 across 8 snapshots
    real.png          64 reference histopathology images, for comparison
    metrics.json      all scores (mean, std, every repeat) and the sampler/eval settings used

Scores (details in dgm/evaluation/metrics.py): ``fid`` is ignite's default FID exactly as in the
course tutorial (1000-d class probabilities, so values are small); ``fid_2048`` is the standard
FID on 2048-d pool features; ``inception_score`` is ignite's default IS.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from dgm.data.histopathology import Histopathology
from dgm.evaluation.metrics import InceptionScorer
from dgm.training.checkpoint import load_checkpoint
from dgm.training.runs import resolve_run_dir, write_json
from dgm.utils.config import load_config
from dgm.utils.misc import get_device, seed_everything
from dgm.utils.viz import save_image_grid
from hw3.config import Config
from hw3.models import Diffusion, to_image_range
from hw3.train import EXPERIMENT, build_model, generate, random_subset

SCORES = {"fid": "FID (tutorial)", "fid_2048": "FID-2048", "inception_score": "IS"}


@torch.no_grad()
def denoising_trajectory(
    model: Diffusion,
    rows: int,
    frames: int,
    seed: int,
    device: torch.device,
    *,
    sampler: str,
    steps: int,
    eta: float,
) -> Tensor:
    """``rows`` trajectories from pure noise ``x_T`` to clean ``x_0``, ``frames`` snapshots each."""
    gen = torch.Generator().manual_seed(seed)
    x_T = torch.randn((rows, *model.image_shape), generator=gen).to(device)
    _, snapshots = model.sample_raw(
        x_T,
        sampler=sampler,
        steps=steps,
        eta=eta,
        return_trajectory=True,
        trajectory_frames=frames,
    )
    # snapshots: list[Tensor[rows, C, H, W]] -> interleave by row so each row is one trajectory
    stacked = torch.stack([to_image_range(s) for s in snapshots], dim=1)  # [rows, frames, C, H, W]
    return stacked.reshape(-1, *model.image_shape)


def summarize(values: list[float]) -> dict[str, float | list[float]]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "values": [float(v) for v in values],
    }


def load_run(run_dir: Path, cfg: Config, device: torch.device) -> tuple[Diffusion, str]:
    """The run's diffusion model with the chosen checkpoint; EMA weights if available."""
    model = build_model(cfg)
    state = load_checkpoint(
        run_dir / "checkpoints" / f"{cfg.eval.checkpoint}.pt", model, map_location=device
    )
    weights = "raw"
    if cfg.eval.use_ema and "ema" in state:
        model.load_state_dict(state["ema"])
        weights = "ema"
    return model, weights


def evaluate(
    run_dir: Path,
    overrides: list[str] | None = None,
    *,
    model: Diffusion | None = None,
    compute_scores: bool = True,
) -> dict:
    cfg = load_config(Config, run_dir / "config.yaml", overrides or [])
    device = get_device(cfg.train.device)
    weights = "given"
    if model is None:
        model, weights = load_run(run_dir, cfg, device)
    model.to(device).eval()
    seed_everything(cfg.eval.seed)
    out_dir = run_dir / "eval"
    out_dir.mkdir(exist_ok=True)

    reference = Histopathology(cfg.eval.reference_split, cfg.data.image_size).as_float()
    n = cfg.eval.num_samples or len(reference)
    if n > len(reference):
        raise ValueError(
            f"eval.num_samples={n} exceeds the {len(reference)} '{cfg.eval.reference_split}' images"
        )
    steps = cfg.eval.sample_steps or model.num_timesteps
    sampler = cfg.eval.sampler
    eta = cfg.eval.ddim_eta

    samples_64 = generate(
        model, 64, min(64, cfg.eval.batch_size), device, sampler=sampler, steps=steps, eta=eta
    )
    save_image_grid(samples_64, out_dir / "samples.png", nrow=8)
    rows = 8
    traj = denoising_trajectory(
        model, rows, 8, cfg.eval.seed, device, sampler=sampler, steps=steps, eta=eta
    )
    # Very few sampling steps give fewer than 8 snapshots: one row per trajectory regardless.
    save_image_grid(traj, out_dir / "trajectory.png", nrow=len(traj) // rows)
    save_image_grid(random_subset(reference, 64, cfg.eval.seed), out_dir / "real.png", nrow=8)

    results: dict = {
        "run": run_dir.name,
        "checkpoint": cfg.eval.checkpoint,
        "weights": weights,
        "sampler": sampler,
        "sample_steps": steps,
        "ddim_eta": eta,
        "reference_split": cfg.eval.reference_split,
        "num_samples": n,
        "repeats": cfg.eval.repeats,
        "seed": cfg.eval.seed,
        "preprocessing": "PIL bilinear 299x299, RGB, [0,1]; torchvision Inception-v3",
        "scores": {
            "fid": "ignite FID() default as in the tutorial: 1000-d class probabilities",
            "fid_2048": "ignite FID on 2048-d pool features (standard definition)",
            "inception_score": "ignite InceptionScore() default",
        },
    }
    if compute_scores:
        scorer = InceptionScorer(device, batch_size=cfg.eval.batch_size)
        per_repeat: dict[str, list[float]] = {name: [] for name in SCORES}
        for repeat in range(cfg.eval.repeats):
            real = random_subset(reference, n, cfg.eval.seed + repeat)
            fake = generate(
                model, n, cfg.eval.batch_size, device, sampler=sampler, steps=steps, eta=eta
            )
            scores = scorer(fake, real)
            for name in SCORES:
                per_repeat[name].append(scores[name])
            shown = "  ".join(f"{SCORES[k]} {fmt(v)}" for k, v in scores.items())
            print(f"repeat {repeat + 1}/{cfg.eval.repeats}: {shown}", flush=True)
        results["samples"] = {name: summarize(values) for name, values in per_repeat.items()}
        if cfg.eval.real_baseline and cfg.eval.reference_split != "train":
            training = Histopathology("train", cfg.data.image_size).as_float()
            if len(training) >= n:
                real = random_subset(reference, n, cfg.eval.seed)
                results["real_train_images"] = scorer(
                    random_subset(training, n, cfg.eval.seed), real
                )
        write_json(out_dir / "metrics.json", results)
    print_summary(results)
    return results


def fmt(value: float, like: float | None = None) -> str:
    """Enough digits for both scales: tutorial FID (< 1) and FID-2048 (tens to hundreds)."""
    ref = abs(value if like is None else like)
    return f"{value:.{4 if ref < 1 else 2 if ref < 100 else 1}f}"


def print_summary(results: dict) -> None:
    if "samples" not in results:
        print(
            f"saved image grids for {results['run']} "
            f"({results['sampler']}, {results['sample_steps']} steps; scores skipped)"
        )
        return
    print(
        f"\n{results['run']} ({results['weights']} weights, {results['sampler']} "
        f"{results['sample_steps']} steps): {results['num_samples']} images vs. "
        f"'{results['reference_split']}', {results['repeats']} repeat(s)"
    )
    print(f"  {'':<17}" + "".join(f"{label:>22}" for label in SCORES.values()))
    samples = results["samples"]
    cells = [
        f"{fmt(samples[k]['mean'])} +- {fmt(samples[k]['std'], like=samples[k]['mean'])}"
        for k in SCORES
    ]
    print(f"  {'samples':<17}" + "".join(f"{cell:>22}" for cell in cells))
    if "real_train_images" in results:
        real = results["real_train_images"]
        print(f"  {'real (train)':<17}" + "".join(f"{fmt(real[k]):>22}" for k in SCORES))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run", default="latest", help="run name or folder under runs/hw3 (default: latest)"
    )
    parser.add_argument("--no-scores", action="store_true", help="only save the image grids")
    parser.add_argument(
        "overrides",
        nargs="*",
        metavar="KEY=VALUE",
        help="override eval settings, e.g. eval.sampler=ode eval.sample_steps=100",
    )
    args = parser.parse_args(argv)
    try:
        run_dir = resolve_run_dir(EXPERIMENT, args.run)
        evaluate(run_dir, args.overrides, compute_scores=not args.no_scores)
    except FileNotFoundError as err:
        raise SystemExit(f"error: {err}") from None
    except NotImplementedError as err:
        raise SystemExit(
            f"\nNot implemented yet: {err}\n"
            "Finish homeworks/hw3/models/unet.py and models/diffusion.py first."
        ) from None


if __name__ == "__main__":
    main()
