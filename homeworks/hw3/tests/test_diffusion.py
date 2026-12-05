"""Checks for YOUR diffusion model (models/unet.py, models/diffusion.py), loss (losses.py),
and training step (train.py).

Every test is skipped while the code it needs still raises NotImplementedError, so
`uv run pytest homeworks/hw3` shows your progress: skipped = TODO, passed = done.
Check one TODO at a time with -k, for example `uv run pytest homeworks/hw3 -k schedule`.
"""

import math

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hw3.config import DataConfig, DiffusionConfig, ModelConfig
from hw3.losses import LOSSES, diffusion_loss
from hw3.models import (
    SAMPLERS,
    Diffusion,
    ResBlock,
    SinusoidalTimeEmbedding,
    UNet,
    make_beta_schedule,
)
from hw3.train import diffusion_step

IMAGE_SIZE = DataConfig().image_size
TINY_UNET_CFG = ModelConfig(
    base_channels=16, channel_mults=[1, 2, 4], time_emb_dim=32, num_groups=8, dropout=0.0
)
DIFF_CFG = DiffusionConfig(num_timesteps=200, schedule="linear", clip_denoised=False)


def todo(fn, *args, **kwargs):
    """Call ``fn``; skip the test (instead of failing) while it is not implemented."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as err:
        pytest.skip(f"TODO: {err}")


class ConstantDenoiser(nn.Module):
    """Returns a fixed constant noise prediction; handy for exact step-formula checks."""

    def __init__(self, value: float = 0.5) -> None:
        super().__init__()
        self.value = value
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        return torch.full_like(x, self.value) + 0.0 * self.dummy


class AnalyticGaussianDenoiser(nn.Module):
    """Exact optimal noise predictor eps*(x_t, t) when data x_0 ~ N(mu0, sig0^2 I)."""

    def __init__(self, alphas_cumprod: Tensor, mu0: float = 2.0, sig0: float = 0.3) -> None:
        super().__init__()
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.mu0 = mu0
        self.sig0 = sig0

    def forward(self, x_t: Tensor, t: Tensor) -> Tensor:
        a = self.alphas_cumprod[t.long()].view(-1, *([1] * (x_t.ndim - 1)))
        mean = a.sqrt() * self.mu0
        var = a * (self.sig0**2) + (1.0 - a)
        score = -(x_t - mean) / var
        return -(1.0 - a).sqrt() * score


class ToyMLPDenoiser(nn.Module):
    """Tiny 1-D denoiser eps_theta(x_t, t) for testing diffusion_step and end-to-end learning."""

    def __init__(self, num_timesteps: int) -> None:
        super().__init__()
        self.num_timesteps = num_timesteps
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_t: Tensor, t: Tensor) -> Tensor:
        t_feat = t.float().unsqueeze(-1) / max(1, self.num_timesteps - 1)
        return self.net(torch.cat([x_t, t_feat], dim=-1))


def analytic_diffusion(*, num_timesteps: int = 200, variance: str = "fixed_small") -> Diffusion:
    # Scale beta endpoints inversely with T so sum(betas) ~= 10 and alpha_bar[-1] ~= 0
    # (just like Ho et al.'s T=1000 linear schedule), avoiding terminal prior mismatch.
    scale = 1000.0 / num_timesteps
    cfg = DiffusionConfig(
        num_timesteps=num_timesteps,
        schedule="linear",
        beta_start=1e-4 * scale,
        beta_end=0.02 * scale,
        variance=variance,
        clip_denoised=False,
    )
    betas = todo(make_beta_schedule, cfg).float()
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
    denoiser = AnalyticGaussianDenoiser(alphas_cumprod, mu0=2.0, sig0=0.3)
    return todo(Diffusion, denoiser, cfg, image_shape=(1,))


def constant_noise(monkeypatch, value: float) -> None:
    """Make ``torch.randn_like`` and ``torch.randn`` return ``value`` instead of random numbers."""

    def randn_like(x, *args, dtype=None, device=None, **kwargs):
        return torch.full_like(x, value, dtype=dtype, device=device)

    def randn(*size, dtype=None, device=None, **kwargs):
        if len(size) == 1 and isinstance(size[0], tuple | list | torch.Size):
            size = tuple(size[0])
        return torch.full(size, value, dtype=dtype, device=device)

    monkeypatch.setattr(torch, "randn_like", randn_like)
    monkeypatch.setattr(torch, "randn", randn)


def mean_and_sigma(monkeypatch, step, *args, **kwargs) -> tuple[Tensor, Tensor]:
    """One reverse step with the noise z fixed to 0 (-> the mean) and to 1 (-> mean + sigma)."""

    def run():
        return step(*(a.clone() if isinstance(a, Tensor) else a for a in args), **kwargs)

    constant_noise(monkeypatch, 0.0)
    mean = todo(run)
    if not torch.equal(mean, run()):
        pytest.fail(
            "the step is still random with torch.randn_like / torch.randn patched to return 0: "
            "draw the noise z with torch.randn_like(x_t) so the tests can control it"
        )
    constant_noise(monkeypatch, 1.0)
    return mean, run() - mean


def abar(diff: Diffusion, t: int) -> float:
    """alpha_bar_t in float64, with alpha_bar_{-1} = 1 (the final step into x_0)."""
    return 1.0 if t < 0 else diff.alphas_cumprod[t].double().item()


def steps_at(t: int, t_prev: int, batch: int = 3) -> tuple[Tensor, Tensor]:
    return torch.full((batch,), t), torch.full((batch,), t_prev)


def assert_values(actual: Tensor, expected, what: str, *, rtol: float = 1e-4) -> None:
    expected = torch.as_tensor(expected, dtype=torch.float64).expand(actual.shape)
    torch.testing.assert_close(
        actual.double(), expected, rtol=rtol, atol=1e-6, msg=lambda m: f"{what}\n{m}"
    )


# --- 1. Noise schedules (models/diffusion.py: make_beta_schedule) -----------------------


def test_schedule_linear():
    cfg = DiffusionConfig(num_timesteps=1000, schedule="linear", beta_start=1e-4, beta_end=0.02)
    betas = todo(make_beta_schedule, cfg)
    assert betas.shape == (1000,) and betas.dtype == torch.float32
    assert (betas > 0).all() and (betas < 1).all()
    assert (betas[1:] >= betas[:-1]).all(), "linear betas should be non-decreasing"
    torch.testing.assert_close(betas[0], torch.tensor(1e-4))
    torch.testing.assert_close(betas[-1], torch.tensor(0.02))
    abar = torch.cumprod(1.0 - betas, dim=0)
    assert abar[0] > 0.99 and abar[-1] < 1e-3, "x_T should be nearly pure Gaussian noise"


def test_schedule_cosine():
    lin = todo(make_beta_schedule, DiffusionConfig(num_timesteps=1000, schedule="linear"))
    cos = todo(make_beta_schedule, DiffusionConfig(num_timesteps=1000, schedule="cosine"))
    assert cos.shape == (1000,) and cos.dtype == torch.float32
    assert (cos > 0).all() and (cos <= 0.999 + 1e-6).all()
    abar_lin = torch.cumprod(1.0 - lin, dim=0)
    abar_cos = torch.cumprod(1.0 - cos, dim=0)
    assert (abar_cos[1:] < abar_cos[:-1]).all(), "alpha_bar must strictly decrease"
    assert abar_cos[500] > abar_lin[500], (
        "cosine preserves more signal at mid-timesteps than linear"
    )
    assert abar_cos[-1] < 1e-2


def test_schedule_rejects_unknown():
    with pytest.raises(ValueError):
        todo(make_beta_schedule, DiffusionConfig(schedule="quadratic-ish"))


# --- 2. Forward diffusion kernel (models/diffusion.py: Diffusion.q_sample) --------------


def test_q_sample_matches_closed_form_and_moments():
    diff = todo(Diffusion, ConstantDenoiser(), DIFF_CFG, image_shape=(3, 16, 16))
    gen = torch.Generator().manual_seed(0)
    x0 = torch.randn(4, 3, 16, 16, generator=gen)
    eps = torch.randn(4, 3, 16, 16, generator=gen)
    t = torch.tensor([0, 25, 100, 199])

    x_t, returned_eps = todo(diff.q_sample, x0, t, noise=eps)
    assert x_t.shape == x0.shape and returned_eps.shape == x0.shape
    torch.testing.assert_close(returned_eps, eps)

    abar = diff.alphas_cumprod[t].view(-1, 1, 1, 1)
    expected = abar.sqrt() * x0 + (1.0 - abar).sqrt() * eps
    torch.testing.assert_close(x_t, expected)

    # Empirical mean and std over many fresh draws at a mid timestep (works for 1-D too).
    torch.manual_seed(1)
    x0_const = torch.full((20_000, 1), 1.5)
    t_mid = torch.full((20_000,), 100, dtype=torch.long)
    xt_samples, drawn = todo(diff.q_sample, x0_const, t_mid)
    assert xt_samples.shape == x0_const.shape and drawn.shape == x0_const.shape
    a_mid = diff.alphas_cumprod[100].item()
    assert abs(xt_samples.mean().item() - math.sqrt(a_mid) * 1.5) < 0.03
    assert abs(xt_samples.std().item() - math.sqrt(1.0 - a_mid)) < 0.03


# --- 3. U-Net denoiser (models/unet.py) -------------------------------------------------


def test_time_emb_shapes_range_and_distinctness():
    emb = todo(SinusoidalTimeEmbedding, 32)
    t = torch.tensor([0, 1, 50, 999])
    out = todo(emb, t)
    assert out.shape == (4, 32)
    assert torch.isfinite(out).all()
    assert out.min() >= -1.0 - 1e-6 and out.max() <= 1.0 + 1e-6
    torch.testing.assert_close(todo(emb, t), out)  # deterministic
    assert not torch.allclose(out[0], out[1]), "different timesteps must give different embeddings"
    assert not torch.allclose(out[2], out[3])


def test_resblock_shapes_time_sensitivity_and_gradients():
    torch.manual_seed(0)
    same = todo(ResBlock, 16, 16, 32, num_groups=8)
    wide = todo(ResBlock, 16, 32, 32, num_groups=8)
    x = torch.randn(2, 16, 16, 16, requires_grad=True)
    t_emb_a = torch.randn(2, 32, requires_grad=True)
    t_emb_b = torch.randn(2, 32)

    y_same = todo(same, x, t_emb_a)
    y_wide_a = todo(wide, x, t_emb_a)
    y_wide_b = todo(wide, x, t_emb_b)
    assert y_same.shape == (2, 16, 16, 16)
    assert y_wide_a.shape == (2, 32, 16, 16)
    assert not torch.allclose(y_wide_a, y_wide_b), "ResBlock output must depend on t_emb"

    (y_same.pow(2).mean() + y_wide_a.pow(2).mean()).backward()
    assert x.grad is not None and t_emb_a.grad is not None
    missing = [n for n, p in wide.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"parameters without gradient: {missing}"


def test_unet_shapes_unconstrained_and_gradients():
    torch.manual_seed(0)
    net = todo(UNet, TINY_UNET_CFG, IMAGE_SIZE, 3)
    x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    t_a = torch.tensor([5, 500])
    t_b = torch.tensor([900, 10])

    out_a = todo(net, x, t_a)
    out_b = todo(net, x, t_b)
    assert out_a.shape == x.shape
    assert torch.isfinite(out_a).all()
    assert not torch.allclose(out_a, out_b), "U-Net prediction must depend on timestep t"

    # Output head must NOT apply Tanh/Sigmoid: noise targets are unbounded N(0, I).
    assert not any(isinstance(m, nn.Tanh | nn.Sigmoid) for m in net.modules()), (
        "do not put Tanh/Sigmoid on the U-Net output: eps ~ N(0, I) is unbounded"
    )

    out_a.pow(2).mean().backward()
    missing = [n for n, p in net.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"parameters without gradient: {missing}"


def small_unet_cfg(**changes) -> ModelConfig:
    values = {
        "base_channels": 8,
        "channel_mults": [1, 2],
        "time_emb_dim": 16,
        "num_groups": 4,
        "dropout": 0.0,
    }
    return ModelConfig(**(values | changes))


@pytest.mark.parametrize("mults", [[1, 2], [2, 4], [1, 2, 2, 4]])
def test_unet_follows_channel_mults(mults):
    torch.manual_seed(0)
    cfg = small_unet_cfg(channel_mults=mults)
    net = todo(UNet, cfg, 16, 3)
    x = torch.randn(2, 3, 16, 16)
    out = todo(net, x, torch.tensor([3, 150]))
    assert out.shape == x.shape, f"channel_mults={mults}: output {tuple(out.shape)}"
    widths = {m.out_channels for m in net.modules() if isinstance(m, nn.Conv2d)}
    missing = sorted({cfg.base_channels * m for m in mults} - widths)
    assert not missing, (
        f"channel_mults={mults}: no Conv2d gives {missing} channels "
        "(level i should have base_channels * channel_mults[i] channels)"
    )


def test_unet_grows_with_channel_mults():
    sizes = []
    for mults in ([1, 2], [1, 2, 4], [1, 2, 8]):
        net = todo(UNet, small_unet_cfg(channel_mults=mults), 16, 3)
        sizes.append(sum(p.numel() for p in net.parameters()))
    assert sizes[0] < sizes[1] < sizes[2], (
        f"parameter counts {sizes} for channel_mults [1, 2], [1, 2, 4], [1, 2, 8]: "
        "more or wider levels must add parameters (build the levels from cfg.channel_mults)"
    )


def wrong_group_norms(module: nn.Module, num_groups: int) -> list[tuple[int, int]]:
    norms = [m for m in module.modules() if isinstance(m, nn.GroupNorm)]
    assert norms, "no nn.GroupNorm layers found (use group_norm(channels, num_groups))"
    return [
        (m.num_channels, m.num_groups)
        for m in norms
        if m.num_groups != math.gcd(num_groups, m.num_channels)
    ]


def assert_dropout_is_used(module: nn.Module, *inputs: Tensor) -> None:
    module.train()
    first = todo(module, *inputs)
    assert not torch.allclose(first, module(*inputs)), (
        "dropout > 0: two train-mode forward passes must differ (pass dropout on to nn.Dropout)"
    )
    module.eval()
    torch.testing.assert_close(module(*inputs), module(*inputs))


def test_resblock_uses_num_groups_and_dropout():
    torch.manual_seed(0)
    block = todo(ResBlock, 8, 16, 16, num_groups=2, dropout=0.5)
    wrong = wrong_group_norms(block, 2)
    assert not wrong, f"GroupNorm (channels, groups) {wrong}: use num_groups=2 as given"
    assert_dropout_is_used(block, torch.randn(2, 8, 8, 8), torch.randn(2, 16))


def test_unet_uses_num_groups_and_dropout():
    torch.manual_seed(0)
    net = todo(UNet, small_unet_cfg(num_groups=2, dropout=0.5), 16, 3)
    wrong = wrong_group_norms(net, 2)
    assert not wrong, (
        f"GroupNorm (channels, groups) {wrong}: pass cfg.num_groups to every ResBlock "
        "and to the output head"
    )
    assert_dropout_is_used(net, torch.randn(2, 3, 16, 16), torch.tensor([3, 150]))


# --- 4. Loss function (losses.py: diffusion_loss) ---------------------------------------


def test_loss_simple_and_l1():
    gen = torch.Generator().manual_seed(0)
    pred = torch.randn(4, 3, 8, 8, generator=gen, requires_grad=True)
    target = torch.randn(4, 3, 8, 8, generator=gen)

    l_simple = todo(diffusion_loss, pred, target, kind="simple")
    assert l_simple.shape == ()
    torch.testing.assert_close(l_simple, F.mse_loss(pred, target))

    l_l1 = todo(diffusion_loss, pred, target, kind="l1")
    assert l_l1.shape == ()
    torch.testing.assert_close(l_l1, F.l1_loss(pred, target))


def test_loss_min_snr_weights_high_snr_down():
    gen = torch.Generator().manual_seed(2)
    pred = torch.randn(4, 3, 8, 8, generator=gen)
    target = torch.randn(4, 3, 8, 8, generator=gen)
    # Mix of very high SNR (small t: alpha_bar ~ 0.99) and low SNR (large t: alpha_bar ~ 0.05)
    abar = torch.tensor([0.99, 0.80, 0.50, 0.05])
    gamma = 5.0
    snr = abar / (1.0 - abar)
    weights = snr.clamp(max=gamma) / snr
    expected = (weights * (pred - target).pow(2).flatten(1).mean(dim=1)).mean()

    actual = todo(
        diffusion_loss, pred, target, kind="min_snr", alphas_cumprod_t=abar, min_snr_gamma=gamma
    )
    assert actual.shape == ()
    torch.testing.assert_close(actual, expected)
    assert weights[0] < 0.1 and weights[-1] == 1.0  # sanity check on the Min-SNR curve


def test_loss_simple_matches_weighted_denoising_score_matching():
    """Verify Lecture 6 slide 57-58: sigma_t^2 ||s_theta - grad log q(x_t|x_0)||^2 == ||eps - eps_hat||^2."""
    diff = todo(Diffusion, ConstantDenoiser(0.25), DIFF_CFG, image_shape=(3, 8, 8))
    gen = torch.Generator().manual_seed(3)
    x0 = torch.randn(4, 3, 8, 8, generator=gen)
    eps = torch.randn(4, 3, 8, 8, generator=gen)
    t = torch.tensor([10, 50, 120, 190])
    x_t, _ = todo(diff.q_sample, x0, t, noise=eps)
    eps_hat = diff.denoiser(x_t, t)
    score_hat = todo(diff.predict_score, x_t, t)

    sigma_t = diff.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    true_cond_score = -eps / sigma_t
    dsm = ((sigma_t**2) * (score_hat - true_cond_score).pow(2)).mean()
    simple = todo(diffusion_loss, eps_hat, eps, kind="simple")
    torch.testing.assert_close(simple, dsm)


def test_loss_rejects_unknown_kind_and_missing_alpha_bar():
    a = torch.zeros(2, 3, 4, 4)
    with pytest.raises(ValueError):
        todo(diffusion_loss, a, a, kind="huber-ish")
    with pytest.raises(ValueError):
        todo(diffusion_loss, a, a, kind="min_snr", alphas_cumprod_t=None)


# --- 5. Score conversion & reverse samplers (models/diffusion.py) -----------------------


def test_predict_score_matches_noise_identity():
    diff = todo(Diffusion, ConstantDenoiser(0.4), DIFF_CFG, image_shape=(3, 8, 8))
    x_t = torch.randn(3, 3, 8, 8)
    t = torch.tensor([0, 50, 199])
    score = todo(diff.predict_score, x_t, t)
    expected = -0.4 / diff.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    torch.testing.assert_close(score, expected.expand_as(x_t))


@pytest.mark.parametrize("variance", ["fixed_small", "fixed_large"])
def test_ddpm_sampler_recovers_analytic_gaussian(variance):
    """Exact analytic denoiser + YOUR ddpm_step must map N(0, 1) -> N(2.0, 0.3^2)."""
    diff = analytic_diffusion(num_timesteps=200, variance=variance)
    torch.manual_seed(0)
    x_T = torch.randn(4000, 1)
    x_0 = todo(diff.sample_raw, x_T, sampler="ddpm", steps=200)
    assert x_0.shape == (4000, 1)
    assert abs(x_0.mean().item() - 2.0) < 0.08, f"mean {x_0.mean():.3f}, want 2.0"
    assert abs(x_0.std().item() - 0.3) < 0.06, f"std {x_0.std():.3f}, want 0.3"


def test_ddpm_is_stochastic_and_rejects_bad_variance():
    diff = analytic_diffusion(num_timesteps=40)
    x_T = torch.randn(16, 1, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(1)
    a = todo(diff.sample_raw, x_T, sampler="ddpm", steps=40)
    torch.manual_seed(2)
    b = todo(diff.sample_raw, x_T, sampler="ddpm", steps=40)
    assert not torch.allclose(a, b), "DDPM must inject stochastic noise during reverse steps"

    bad = todo(
        Diffusion,
        ConstantDenoiser(),
        DiffusionConfig(num_timesteps=20, variance="bogus"),
        image_shape=(1,),
    )
    with pytest.raises(ValueError):
        todo(bad.ddpm_step, torch.zeros(2, 1), torch.tensor([5, 5]), torch.tensor([4, 4]))


def test_ddim_eta0_is_deterministic_and_recovers_analytic_gaussian():
    """Exact analytic denoiser + YOUR ddim_step (eta=0, 50 steps) -> deterministic N(2.0, 0.3^2)."""
    diff = analytic_diffusion(num_timesteps=200)
    x_T = torch.randn(4000, 1, generator=torch.Generator().manual_seed(0))
    x_a = todo(diff.sample_raw, x_T, sampler="ddim", steps=50, eta=0.0)
    x_b = todo(diff.sample_raw, x_T, sampler="ddim", steps=50, eta=0.0)
    torch.testing.assert_close(x_a, x_b)
    assert abs(x_a.mean().item() - 2.0) < 0.08, f"mean {x_a.mean():.3f}, want 2.0"
    assert abs(x_a.std().item() - 0.3) < 0.06, f"std {x_a.std():.3f}, want 0.3"


def test_ddim_eta_positive_is_stochastic():
    diff = analytic_diffusion(num_timesteps=50)
    x_T = torch.randn(16, 1, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(1)
    a = todo(diff.sample_raw, x_T, sampler="ddim", steps=25, eta=1.0)
    torch.manual_seed(2)
    b = todo(diff.sample_raw, x_T, sampler="ddim", steps=25, eta=1.0)
    assert not torch.allclose(a, b), "DDIM with eta > 0 should add reverse noise"


def test_sde_sampler_is_stochastic_and_recovers_analytic_gaussian():
    """Exact analytic denoiser + YOUR sde_step (reverse VP-SDE) -> stochastic N(2.0, 0.3^2)."""
    diff = analytic_diffusion(num_timesteps=200)
    x_T = torch.randn(4000, 1, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(1)
    x_a = todo(diff.sample_raw, x_T, sampler="sde", steps=200)
    torch.manual_seed(2)
    x_b = todo(diff.sample_raw, x_T, sampler="sde", steps=200)
    assert not torch.allclose(x_a, x_b), "reverse VP-SDE must be stochastic"
    assert abs(x_a.mean().item() - 2.0) < 0.08, f"mean {x_a.mean():.3f}, want 2.0"
    assert abs(x_a.std().item() - 0.3) < 0.06, f"std {x_a.std():.3f}, want 0.3"


def test_ode_sampler_is_deterministic_and_recovers_analytic_gaussian():
    """Exact analytic denoiser + YOUR ode_step (Probability Flow ODE) -> deterministic N(2.0, 0.3^2)."""
    diff = analytic_diffusion(num_timesteps=200)
    x_T = torch.randn(4000, 1, generator=torch.Generator().manual_seed(0))
    x_a = todo(diff.sample_raw, x_T, sampler="ode", steps=100)
    x_b = todo(diff.sample_raw, x_T, sampler="ode", steps=100)
    torch.testing.assert_close(x_a, x_b)
    assert abs(x_a.mean().item() - 2.0) < 0.08, f"mean {x_a.mean():.3f}, want 2.0"
    assert abs(x_a.std().item() - 0.3) < 0.06, f"std {x_a.std():.3f}, want 0.3"


# --- 5b. One reverse step at a time: exact mean and sigma --------------------------------
# The noise z is fixed (0 gives the mean, 1 gives mean + sigma), so each formula is checked
# exactly: single steps (t_prev = t - 1), strided steps (DDIM grids, fewer steps), the final
# step into x_0 (t_prev = -1, no noise), and clip_denoised=True.

X_T = torch.tensor([[-1.2], [0.4], [2.0]])  # three 1-D states x_t
X_T_FAR = torch.tensor([[2.5], [-2.5], [0.3]])  # x0_hat of the first two is outside [-1, 1]


@pytest.mark.parametrize("variance", ["fixed_small", "fixed_large"])
@pytest.mark.parametrize(("t", "t_prev"), [(120, 119), (120, 100), (0, -1), (7, -1)])
def test_ddpm_step_exact_mean_and_sigma(monkeypatch, variance, t, t_prev):
    cfg = DiffusionConfig(num_timesteps=200, variance=variance, clip_denoised=False)
    diff = todo(Diffusion, ConstantDenoiser(0.3), cfg, image_shape=(1,))
    mean, sigma = mean_and_sigma(monkeypatch, diff.ddpm_step, X_T, *steps_at(t, t_prev))

    a_t, a_prev = abar(diff, t), abar(diff, t_prev)
    alpha = a_t / a_prev  # strided steps: NOT betas[t]
    beta = 1.0 - alpha
    want_mean = (X_T.double() - beta / math.sqrt(1.0 - a_t) * 0.3) / math.sqrt(alpha)
    var = beta * (1.0 - a_prev) / (1.0 - a_t) if variance == "fixed_small" else beta
    want_sigma = math.sqrt(var) if t_prev >= 0 else 0.0
    where = f"ddpm_step t={t} -> t_prev={t_prev}, {variance}"
    assert_values(mean, want_mean, f"{where}: mean (alpha_t = a_t / a_prev)")
    assert_values(sigma, want_sigma, f"{where}: sigma (and 0 when t_prev < 0)")


@pytest.mark.parametrize(("t", "t_prev"), [(150, 149), (150, 130), (0, -1)])
def test_ddpm_step_clips_x0_hat(monkeypatch, t, t_prev):
    cfg = DiffusionConfig(num_timesteps=200, clip_denoised=True)
    diff = todo(Diffusion, ConstantDenoiser(0.5), cfg, image_shape=(1,))
    a_t, a_prev = abar(diff, t), abar(diff, t_prev)
    x0_hat = (X_T_FAR.double() - math.sqrt(1.0 - a_t) * 0.5) / math.sqrt(a_t)
    assert x0_hat[0] > 1 and x0_hat[1] < -1, "test setup: x0_hat should leave [-1, 1]"

    mean, _ = mean_and_sigma(monkeypatch, diff.ddpm_step, X_T_FAR, *steps_at(t, t_prev))
    alpha = a_t / a_prev
    x0_clip = x0_hat.clamp(-1.0, 1.0)
    want = (
        math.sqrt(a_prev) * (1.0 - alpha) * x0_clip
        + math.sqrt(alpha) * (1.0 - a_prev) * X_T_FAR.double()
    ) / (1.0 - a_t)
    assert_values(
        mean,
        want,
        f"ddpm_step t={t} -> t_prev={t_prev}, clip_denoised=True: mean from clamped x0_hat",
    )


@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
@pytest.mark.parametrize(("t", "t_prev"), [(120, 119), (120, 100), (7, -1)])
def test_ddim_step_exact_mean_and_sigma(monkeypatch, eta, t, t_prev):
    diff = todo(Diffusion, ConstantDenoiser(0.3), DIFF_CFG, image_shape=(1,))
    mean, sigma = mean_and_sigma(monkeypatch, diff.ddim_step, X_T, *steps_at(t, t_prev), eta=eta)

    a_t, a_prev = abar(diff, t), abar(diff, t_prev)
    want_sigma = eta * math.sqrt((1.0 - a_prev) / (1.0 - a_t) * (1.0 - a_t / a_prev))
    x0_hat = (X_T.double() - math.sqrt(1.0 - a_t) * 0.3) / math.sqrt(a_t)
    dir_xt = math.sqrt(max(0.0, 1.0 - a_prev - want_sigma**2)) * 0.3
    where = f"ddim_step t={t} -> t_prev={t_prev}, eta={eta}"
    assert_values(mean, math.sqrt(a_prev) * x0_hat + dir_xt, f"{where}: mean")
    assert_values(sigma, want_sigma, f"{where}: sigma")


@pytest.mark.parametrize(("t", "t_prev"), [(150, 130), (0, -1), (150, -1)])
def test_ddim_step_clips_x0_hat(monkeypatch, t, t_prev):
    cfg = DiffusionConfig(num_timesteps=200, clip_denoised=True)
    diff = todo(Diffusion, ConstantDenoiser(0.5), cfg, image_shape=(1,))
    mean, _ = mean_and_sigma(monkeypatch, diff.ddim_step, X_T_FAR, *steps_at(t, t_prev), eta=0.0)

    a_t, a_prev = abar(diff, t), abar(diff, t_prev)
    x = X_T_FAR.double()
    x0_clip = ((x - math.sqrt(1.0 - a_t) * 0.5) / math.sqrt(a_t)).clamp(-1.0, 1.0)
    eps_from_x0 = (x - math.sqrt(a_t) * x0_clip) / math.sqrt(1.0 - a_t)
    # The hint keeps the predicted eps in dir_xt; recomputing eps from the clamped x0_hat is fine too.
    wants = [math.sqrt(a_prev) * x0_clip + math.sqrt(1.0 - a_prev) * e for e in (0.5, eps_from_x0)]
    assert any(torch.allclose(mean.double(), w, rtol=1e-4, atol=1e-6) for w in wants), (
        f"ddim_step t={t} -> t_prev={t_prev}, clip_denoised=True: got {mean.flatten().tolist()}, "
        f"want {wants[0].flatten().tolist()} (clamp x0_hat to [-1, 1])"
    )


@pytest.mark.parametrize("sampler", ["sde", "ode"])
@pytest.mark.parametrize(("t", "t_prev"), [(60, 59), (60, 55), (0, -1), (5, -1)])
def test_sde_ode_step_drift_and_noise_scale(monkeypatch, sampler, t, t_prev):
    diff = todo(Diffusion, ConstantDenoiser(0.3), DIFF_CFG, image_shape=(1,))
    step = diff.sde_step if sampler == "sde" else diff.ode_step
    mean, sigma = mean_and_sigma(monkeypatch, step, X_T, *steps_at(t, t_prev))

    a_t, a_prev = abar(diff, t), abar(diff, t_prev)
    delta_b = -math.log(a_t / a_prev)  # strided steps: NOT betas[t]
    score = -0.3 / math.sqrt(1.0 - a_t)
    score_factor = 2.0 if sampler == "sde" else 1.0
    want_drift = 0.5 * delta_b * (X_T.double() + score_factor * score)
    want_sigma = math.sqrt(delta_b) if sampler == "sde" and t_prev >= 0 else 0.0
    # 5 % tolerance: other first-order step sizes such as 1 - a_t / a_prev pass as well.
    where = f"{sampler}_step t={t} -> t_prev={t_prev}"
    assert_values(mean - X_T, want_drift, f"{where}: drift x_prev - x_t", rtol=0.05)
    noise = (
        "sqrt(delta_B), and 0 when t_prev < 0" if sampler == "sde" else "0: the ODE adds no noise"
    )
    assert_values(sigma, want_sigma, f"{where}: noise scale {noise}", rtol=0.05)


# --- 6. Training step (train.py: diffusion_step) ----------------------------------------


@pytest.mark.parametrize("loss_kind", LOSSES)
def test_train_step_updates_denoiser(loss_kind):
    torch.manual_seed(0)
    diff = todo(Diffusion, ToyMLPDenoiser(DIFF_CFG.num_timesteps), DIFF_CFG, image_shape=(1,))
    optimizer = torch.optim.Adam(diff.denoiser.parameters(), lr=1e-2)
    before = {k: v.detach().clone() for k, v in diff.denoiser.named_parameters()}
    x0 = torch.randn(16, 1)
    terms = todo(
        diffusion_step, diff, x0, optimizer, loss=loss_kind, min_snr_gamma=5.0, grad_clip_norm=1.0
    )
    assert (
        set(terms) == {"loss"} and isinstance(terms["loss"], float) and math.isfinite(terms["loss"])
    )
    changed = [k for k, v in diff.denoiser.named_parameters() if not torch.equal(v, before[k])]
    assert changed, "diffusion_step did not update the denoiser parameters"


class RecordingDenoiser(ToyMLPDenoiser):
    """ToyMLPDenoiser that remembers its last input and output."""

    def forward(self, x_t: Tensor, t: Tensor) -> Tensor:
        out = super().forward(x_t, t)
        self.last = (x_t.detach().clone(), t.detach().clone(), out.detach().clone())
        return out


def recorded_training(monkeypatch, num_timesteps: int = 200):
    """Toy 1-D model and an SGD optimizer with lr = 0 (weights never change). Records every
    ``q_sample`` call as ``(t, x_t, noise)`` and the gradient norm seen by ``optimizer.step``."""
    cfg = DiffusionConfig(num_timesteps=num_timesteps, schedule="linear", clip_denoised=False)
    diff = todo(Diffusion, RecordingDenoiser(num_timesteps), cfg, image_shape=(1,))
    q_calls, grad_norms = [], []
    q_sample = diff.q_sample

    def recording_q_sample(x_0, t, *args, **kwargs):
        x_t, noise = q_sample(x_0, t, *args, **kwargs)
        q_calls.append((t.detach().clone(), x_t.detach().clone(), noise.detach().clone()))
        return x_t, noise

    optimizer = torch.optim.SGD(diff.denoiser.parameters(), lr=0.0)
    step = optimizer.step

    def recording_step(*args, **kwargs):
        grads = [p.grad.flatten() for p in diff.denoiser.parameters() if p.grad is not None]
        grad_norms.append(torch.cat(grads).norm().item() if grads else 0.0)
        return step(*args, **kwargs)

    monkeypatch.setattr(diff, "q_sample", recording_q_sample)
    monkeypatch.setattr(optimizer, "step", recording_step)
    return diff, optimizer, q_calls, grad_norms


@pytest.mark.parametrize("loss_kind", LOSSES)
def test_train_step_loss_uses_q_sample_noise_and_kind(monkeypatch, loss_kind):
    torch.manual_seed(0)
    diff, optimizer, q_calls, _ = recorded_training(monkeypatch)
    terms = todo(
        diffusion_step, diff, torch.randn(32, 1), optimizer, loss=loss_kind, min_snr_gamma=2.0
    )
    assert q_calls, "corrupt x_0 with model.q_sample(x_0, t)"
    t, x_t, noise = q_calls[-1]
    seen_x, seen_t, eps_pred = diff.denoiser.last
    torch.testing.assert_close(seen_x, x_t, msg="the denoiser must get x_t from q_sample")
    assert torch.equal(seen_t, t), "the denoiser must get the same t as q_sample"
    want = diffusion_loss(
        eps_pred, noise, kind=loss_kind, alphas_cumprod_t=diff.alphas_cumprod[t], min_snr_gamma=2.0
    ).item()
    assert math.isclose(terms["loss"], want, rel_tol=1e-5), (
        f"loss {terms['loss']:.6f}, want {want:.6f}: pass kind=loss, the noise from q_sample as "
        "target, alphas_cumprod_t=model.alphas_cumprod[t], and min_snr_gamma to diffusion_loss"
    )


def test_train_step_samples_every_timestep(monkeypatch):
    torch.manual_seed(0)
    diff, optimizer, q_calls, _ = recorded_training(monkeypatch, num_timesteps=8)
    for _ in range(20):
        todo(diffusion_step, diff, torch.randn(64, 1), optimizer)
    per_image = all(t.shape == (64,) and len(set(t.tolist())) > 1 for t, _, _ in q_calls)
    assert per_image, "draw a different random timestep for each image: t of shape [B]"
    seen = sorted({int(v) for t, _, _ in q_calls for v in t.tolist()})
    assert seen == list(range(8)), f"timesteps seen {seen}: sample t uniformly from 0, ..., T - 1"


def test_train_step_zeroes_old_gradients(monkeypatch):
    diff, optimizer, _, grad_norms = recorded_training(monkeypatch)
    x0 = torch.randn(32, 1, generator=torch.Generator().manual_seed(0))
    for _ in range(2):  # the same t and noise twice; lr = 0 keeps the weights fixed
        torch.manual_seed(5)
        todo(diffusion_step, diff, x0, optimizer, grad_clip_norm=0.0)
    assert len(grad_norms) == 2, "call optimizer.step() once per diffusion_step"
    assert grad_norms[0] > 0, "optimizer.step() saw no gradients: call loss.backward() first"
    assert math.isclose(grad_norms[1], grad_norms[0], rel_tol=1e-4), (
        f"gradient norm {grad_norms[0]:.4g}, then {grad_norms[1]:.4g} for the same batch: "
        "gradients pile up, call optimizer.zero_grad() before loss.backward()"
    )


def test_train_step_clips_gradients(monkeypatch):
    diff, optimizer, _, grad_norms = recorded_training(monkeypatch)
    x0 = 3.0 * torch.randn(32, 1, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(5)
    todo(diffusion_step, diff, x0, optimizer, grad_clip_norm=0.0)
    assert grad_norms and grad_norms[-1] > 0, "call loss.backward() and optimizer.step()"
    max_norm = grad_norms[-1] / 4
    torch.manual_seed(5)
    diffusion_step(diff, x0, optimizer, grad_clip_norm=max_norm)
    assert grad_norms[-1] <= max_norm * (1 + 1e-3), (
        f"gradient norm {grad_norms[-1]:.4g} at optimizer.step() with grad_clip_norm={max_norm:.4g}: "
        "clip with torch.nn.utils.clip_grad_norm_ after backward() and before step()"
    )


# --- 7. End-to-end learning sanity check (all parts together) ---------------------------


@pytest.mark.slow
def test_learn_1d_gaussian_with_all_four_samplers():
    """All YOUR pieces together: learn 1-D N(3.0, 0.5^2) and sample with DDPM, DDIM, SDE, ODE."""
    torch.manual_seed(0)
    # Scaled linear schedule (sum(betas) ~= 10 -> alpha_bar[-1] ~= 0, max beta = 0.1) so
    # unbounded 1-D sampling (clip_denoised=False) has no terminal mismatch or beta -> 1 blow-up.
    cfg = DiffusionConfig(
        num_timesteps=200,
        schedule="linear",
        beta_start=5e-4,
        beta_end=0.1,
        clip_denoised=False,
    )
    diff = todo(Diffusion, ToyMLPDenoiser(cfg.num_timesteps), cfg, image_shape=(1,))
    optimizer = torch.optim.Adam(diff.denoiser.parameters(), lr=3e-3)
    for _ in range(1500):
        x0 = 3.0 + 0.5 * torch.randn(128, 1)
        todo(diffusion_step, diff, x0, optimizer, loss="simple")

    diff.eval()
    x_T = torch.randn(2000, 1, generator=torch.Generator().manual_seed(42))
    for sampler in SAMPLERS:
        steps = 50 if sampler == "ddim" else 200
        samples = todo(diff.sample_raw, x_T, sampler=sampler, steps=steps)
        assert abs(samples.mean().item() - 3.0) < 0.35, (
            f"{sampler}: mean {samples.mean():.2f}, want 3"
        )
        assert 0.25 < samples.std().item() < 0.85, f"{sampler}: std {samples.std():.2f}, want 0.5"
