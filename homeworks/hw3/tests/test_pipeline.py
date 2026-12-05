"""End-to-end check of the HW3 plumbing (data -> train -> evaluate -> report assets).

Uses tiny synthetic histopathology images, a stand-in diffusion model, and stand-in step/loss,
so it runs before your U-Net, diffusion math, and loss exist. The stand-ins are NOT a diffusion
model (nothing meaningful is denoised); they only satisfy the same interface.
"""

import math

import pytest
import torch
from torch import Tensor, nn

from dgm.data.histopathology import prepare, raw_dir
from dgm.data.synthetic import make_fake_histopathology
from dgm.training.loggers import read_csv
from dgm.training.runs import read_json
from dgm.utils.config import load_config
from hw3 import evaluate as hw3_evaluate
from hw3 import report_assets
from hw3 import train as train_module
from hw3.config import Config
from hw3.evaluate import evaluate
from hw3.models import SAMPLERS
from hw3.train import train

SIZE = 16


class StandInDenoiser(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        return self.conv(x)


class StandInDiffusion(nn.Module):
    """Minimal module with the Diffusion interface for testing the training/eval plumbing."""

    def __init__(self, image_size: int, num_timesteps: int = 20) -> None:
        super().__init__()
        self.num_timesteps = num_timesteps
        self.image_shape = (3, image_size, image_size)
        self.denoiser = StandInDenoiser()
        betas = torch.linspace(1e-4, 0.02, num_timesteps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(1.0 - betas, dim=0))

    def q_sample(
        self, x_0: Tensor, t: Tensor, noise: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        if noise is None:
            noise = torch.randn_like(x_0)
        return x_0 + 0.1 * noise, noise

    @torch.no_grad()
    def sample_raw(
        self,
        x_T: Tensor,
        *,
        sampler: str = "ddim",
        steps: int = 4,
        eta: float = 0.0,
        return_trajectory: bool = False,
        trajectory_frames: int = 8,
    ):
        assert sampler in SAMPLERS
        x_0 = torch.tanh(
            self.denoiser(x_T, torch.zeros(len(x_T), device=x_T.device, dtype=torch.long))
        )
        if return_trajectory:
            frames = [
                torch.lerp(x_T.cpu(), x_0.cpu(), alpha)
                for alpha in torch.linspace(0.0, 1.0, trajectory_frames).tolist()
            ]
            return x_0, frames
        return x_0

    @torch.no_grad()
    def sample(
        self,
        n: int,
        device: torch.device | str | None = None,
        *,
        sampler: str = "ddim",
        steps: int = 4,
        eta: float = 0.0,
        x_T: Tensor | None = None,
    ) -> Tensor:
        if device is None:
            device = next(self.parameters()).device
        if x_T is None:
            x_T = torch.randn((n, *self.image_shape), device=device)
        x_0 = self.sample_raw(x_T.to(device), sampler=sampler, steps=steps, eta=eta)
        return ((x_0 + 1) / 2).clamp(0, 1)


def standin_step(model, x_0, optimizer, *, loss, min_snr_gamma, grad_clip_norm):
    t = torch.zeros(len(x_0), device=x_0.device, dtype=torch.long)
    x_t, noise = model.q_sample(x_0, t)
    pred = model.denoiser(x_t, t)
    val = (pred - noise).pow(2).mean()
    optimizer.zero_grad(set_to_none=True)
    val.backward()
    optimizer.step()
    return {"loss": val.item()}


def standin_loss(eps_pred, eps_target, *, kind="simple", alphas_cumprod_t=None, min_snr_gamma=5.0):
    return (eps_pred - eps_target).pow(2).mean()


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("DGM_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DGM_RUNS_DIR", str(tmp_path / "runs"))
    make_fake_histopathology(raw_dir(), count=48)
    prepare(SIZE, val_fraction=0.20, test_fraction=0.25, seed=0)
    monkeypatch.setattr(train_module, "diffusion_step", standin_step)
    monkeypatch.setattr(train_module, "diffusion_loss", standin_loss)
    monkeypatch.setattr(report_assets, "GENERATED", tmp_path / "generated")
    return tmp_path


def smoke_config(**overrides):
    values = {
        "data.image_size": SIZE,
        "data.batch_size": 4,
        "diffusion.num_timesteps": 20,
        "train.epochs": 2,
        "train.warmup_epochs": 1,
        "train.sample_every": 1,
        "train.sample_steps": 4,
        "train.fid_every": 0,
        "train.device": "cpu",
        "eval.batch_size": 4,
        "eval.num_samples": 8,
        "eval.sample_steps": 4,
        "eval.repeats": 1,
        **overrides,
    }
    return load_config(Config, overrides=[f"{k}={v}" for k, v in values.items()])


def test_train_evaluate_export(workspace):
    run_dir = train(smoke_config(), model=StandInDiffusion(SIZE))

    metrics = read_csv(run_dir / "metrics.csv")
    assert list(metrics["epoch"]) == [1.0, 2.0]
    assert {
        "train/loss",
        "val/loss",
        "val/loss_low_t",
        "val/loss_mid_t",
        "val/loss_high_t",
        "val/fid_2048",
    } <= set(metrics)
    assert all(math.isnan(v) for v in metrics["val/fid_2048"]), "FID is off in this config"
    for name in ("config.yaml", "env.json", "steps.csv", "summary.json", "loss_curves.pdf"):
        assert (run_dir / name).exists(), name
    assert (run_dir / "checkpoints" / "best.pt").exists()
    assert (run_dir / "samples" / "epoch_002.png").exists()
    assert list((run_dir / "tensorboard").glob("events.out.tfevents.*")), "no TensorBoard log"
    env = read_json(run_dir / "env.json")
    assert env["parameters"] > 0 and env["images"]["train"] > 0
    summary = read_json(run_dir / "summary.json")
    assert summary["best_val_fid_2048"] is None and summary["best_val_loss"] is not None

    results = evaluate(
        run_dir, ["eval.sampler=ode"], model=StandInDiffusion(SIZE), compute_scores=False
    )
    for name in ("samples.png", "trajectory.png", "real.png"):
        assert (run_dir / "eval" / name).exists(), name
    assert results["sampler"] == "ode" and results["num_samples"] == 8

    report_assets.export(run_dir)
    generated = report_assets.GENERATED
    for name in (
        "loss_curves.pdf",
        "samples.png",
        "trajectory.png",
        "real.png",
        "hparams.tex",
        "results.tex",
    ):
        assert (generated / name).exists(), name
    assert r"\newcommand{\ResultTrainImages}" in (generated / "results.tex").read_text()


def test_ema_weights_are_saved_and_used(workspace, monkeypatch):
    run_dir = train(smoke_config(**{"train.ema_decay": 0.9}), model=StandInDiffusion(SIZE))
    last = torch.load(run_dir / "checkpoints" / "last.pt", weights_only=True)
    best = torch.load(run_dir / "checkpoints" / "best.pt", weights_only=True)
    assert {"ema", "optimizer"} <= set(last) and "ema" in best
    assert set(last["ema"]) == set(last["model"])

    monkeypatch.setattr(hw3_evaluate, "build_model", lambda cfg: StandInDiffusion(SIZE))
    results = evaluate(run_dir, compute_scores=False)
    assert results["weights"] == "ema"
    results = evaluate(run_dir, ["eval.use_ema=false"], compute_scores=False)
    assert results["weights"] == "raw"


def test_val_loss_is_raw_weights_and_ema_loss_is_logged(workspace):
    # val/loss uses the raw weights (like train/loss); val/ema_loss the EMA weights.
    run_dir = train(smoke_config(**{"train.ema_decay": 0.5}), model=StandInDiffusion(SIZE))
    metrics = read_csv(run_dir / "metrics.csv")
    assert {"val/loss", "val/ema_loss"} <= set(metrics)
    assert not all(
        math.isclose(a, b)
        for a, b in zip(metrics["val/loss"], metrics["val/ema_loss"], strict=True)
    ), "val/loss and val/ema_loss should come from different weights"

    run_dir = train(smoke_config(**{"train.ema_decay": 0}), model=StandInDiffusion(SIZE))
    assert "val/ema_loss" not in read_csv(run_dir / "metrics.csv")


def test_trajectory_grid_keeps_one_trajectory_per_row(workspace, monkeypatch):
    # Very few sampling steps give fewer than 8 snapshots; each row must still be one trajectory.
    run_dir = train(smoke_config(**{"train.ema_decay": 0}), model=StandInDiffusion(SIZE))
    model = StandInDiffusion(SIZE)
    full_sample_raw = model.sample_raw

    def five_frames(x_T, **kwargs):
        out = full_sample_raw(x_T, **kwargs)
        if kwargs.get("return_trajectory"):
            x_0, frames = out
            return x_0, frames[:5]
        return out

    model.sample_raw = five_frames
    grids = {}
    save = hw3_evaluate.save_image_grid

    def spy(images, path, nrow=8):
        grids[path.name] = (len(images), nrow)
        return save(images, path, nrow=nrow)

    monkeypatch.setattr(hw3_evaluate, "save_image_grid", spy)
    evaluate(run_dir, model=model, compute_scores=False)
    assert grids["trajectory.png"] == (8 * 5, 5)


@pytest.mark.parametrize("name", ["base.yaml", "smoke.yaml"])
def test_config_noise_schedule_ends_near_pure_noise(name):
    # Sampling starts from x_T ~ N(0, I); that only matches q(x_T) when alpha_bar_T ~ 0.
    cfg = load_config(Config, train_module.DEFAULT_CONFIG.parent / name)
    d = cfg.diffusion
    assert d.schedule == "linear"
    betas = torch.linspace(d.beta_start, d.beta_end, d.num_timesteps, dtype=torch.float64)
    assert torch.prod(1.0 - betas).item() < 1e-3


def test_placeholders(workspace):
    report_assets.write_placeholders()
    text = (report_assets.GENERATED / "results.tex").read_text()
    assert r"\newcommand{\ResultFIDpool}{\textcolor{red}{??}}" in text
    assert (report_assets.GENERATED / "hparams.tex").exists()


@pytest.mark.slow
def test_validation_fid_and_final_scores(workspace):
    cfg = smoke_config(**{"train.fid_every": 1, "train.fid_samples": 6, "eval.repeats": 2})
    run_dir = train(cfg, model=StandInDiffusion(SIZE))
    metrics = read_csv(run_dir / "metrics.csv")
    assert all(math.isfinite(v) for v in metrics["val/fid_2048"])
    assert read_json(run_dir / "summary.json")["best_val_fid_2048"] is not None

    results = evaluate(run_dir, model=StandInDiffusion(SIZE))
    for score in ("fid", "fid_2048", "inception_score"):
        assert len(results["samples"][score]["values"]) == 2
        assert score in results["real_train_images"]
    evaluate(run_dir, model=StandInDiffusion(SIZE), compute_scores=False)  # keeps saved scores
    assert "samples" in read_json(run_dir / "eval" / "metrics.json")

    report_assets.export(run_dir)
    text = (report_assets.GENERATED / "results.tex").read_text()
    assert "??" not in text, text
