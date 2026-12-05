"""Forward diffusion, score function, and reverse samplers.   >>> TODOs are your homework. <<<

Everything from Lecture 6 in one unified model around your noise predictor eps_theta(x_t, t):

    Forward (fixed corruption):
        q(x_t | x_0) = N(x_t ; sqrt(alpha_bar_t) x_0, (1 - alpha_bar_t) I)
        x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps,   eps ~ N(0, I)

    Score-noise identity (Lecture 6, slide 57; Song et al., 2021):
        s_theta(x_t, t) = grad_{x_t} log q_t(x_t) ~= -eps_theta(x_t, t) / sqrt(1 - alpha_bar_t)

    Reverse generation (from x_T ~ N(0, I) back to x_0), FOUR samplers from the SAME weights:
    - ``"ddpm"``  Discrete-time ancestral sampling (Ho et al., 2020, Alg. 2; stochastic)
    - ``"ddim"``  Non-Markovian / accelerated sampler (Song et al., 2021; eta=0 deterministic)
    - ``"sde"``   Reverse VP-SDE via Euler-Maruyama (Song et al., 2021; Lecture 6 slide 68)
    - ``"ode"``   Probability Flow ODE via Euler's method (Song et al., 2021; deterministic)

Indexing convention (0-based timesteps so PyTorch tensors index without off-by-one bugs):
- ``t`` takes integer values in ``{0, 1, ..., T - 1}`` (corresponding to steps 1..T in papers).
- ``t_prev`` is the next (earlier) timestep in the reverse loop, with ``t_prev = -1`` on the
  final step reaching clean ``x_0`` (where ``alpha_bar_{-1} = 1`` and no noise is added).
- ``extract(buf, t, x.shape)`` and ``self._alpha_bar_at(t, x.shape)`` broadcast cleanly to
  ANY tensor rank (1-D toys ``[B, 1]``, 2-D toys ``[B, 2]``, and RGB images ``[B, 3, H, W]``).

Work through the TODOs in this order and check each one as you go:

    1. make_beta_schedule     uv run pytest homeworks/hw3 -k schedule
    2. Diffusion.q_sample     uv run pytest homeworks/hw3 -k q_sample
    3. Diffusion.predict_score uv run pytest homeworks/hw3 -k score
    4. Diffusion.ddpm_step    uv run pytest homeworks/hw3 -k ddpm
    5. Diffusion.ddim_step    uv run pytest homeworks/hw3 -k ddim
    6. Diffusion.sde_step     uv run pytest homeworks/hw3 -k sde
    7. Diffusion.ode_step     uv run pytest homeworks/hw3 -k ode
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hw3.config import DiffusionConfig

SCHEDULES = ("linear", "cosine")
SAMPLERS = ("ddpm", "ddim", "sde", "ode")


def to_model_range(x: Tensor) -> Tensor:
    """Images in [0, 1] (data loader) -> [-1, 1] (the diffusion model)."""
    return 2 * x - 1


def to_image_range(x: Tensor) -> Tensor:
    """Images in [-1, 1] (the diffusion model) -> [0, 1] (image grids, FID)."""
    return ((x + 1) / 2).clamp(0, 1)


def extract(values: Tensor, t: Tensor, x_shape: tuple[int, ...]) -> Tensor:
    """Gather ``values[t]`` for a batch of indices ``t [B]`` and reshape to ``[B, 1, ..., 1]``."""
    out = values.gather(0, t.long())
    return out.view(t.shape[0], *([1] * (len(x_shape) - 1)))


def make_timestep_grid(num_timesteps: int, steps: int = 0) -> list[int]:
    """Ascending subset of ``{0, ..., T - 1}`` of length ``steps`` (or all T if ``steps <= 0``)."""
    if steps <= 0 or steps >= num_timesteps:
        return list(range(num_timesteps))
    if steps == 1:
        return [num_timesteps - 1]
    grid = torch.linspace(0, num_timesteps - 1, steps).round().long().tolist()
    return sorted(set(grid))


# ---------------------------------------------------------------------------------------
# Core diffusion math: YOUR CODE.
# ---------------------------------------------------------------------------------------


def make_beta_schedule(cfg: DiffusionConfig) -> Tensor:
    """Return a 1-D float32 tensor ``betas [T]`` with values strictly in (0, 1).

    Supports ``cfg.schedule`` in ``("linear", "cosine")``; raises ``ValueError`` otherwise.
    """

    ########################################################################
    # TODO: Implement both noise schedules; raise ValueError for any other #
    # name.                                                                #
    #                                                                      #
    # - "linear" (Ho et al., 2020):                                        #
    #     T evenly spaced betas from cfg.beta_start to cfg.beta_end.       #
    # - "cosine" (Nichol & Dhariwal, 2021, Eq. 17):                        #
    #     s = cfg.cosine_s                                                 #
    #     For u = 0, 1, ..., T (T + 1 points):                             #
    #       f(u) = cos(((u / T + s) / (1 + s)) * (pi / 2))^2               #
    #       alpha_bar(u) = f(u) / f(0)                                     #
    #     betas = clip(1 - alpha_bar[1:] / alpha_bar[:-1], 1e-4, 0.999)    #
    #                                                                      #
    # Return a 1-D float32 tensor of length T = cfg.num_timesteps.         #
    #                                                                      #
    # Question for you: look at notebook 02 section 1 after you finish     #
    # this -- why does the linear schedule destroy image information too   #
    # fast at 64x64, and how does the cosine schedule fix that?
    #
    # A: With linear betas, alpha bar falls too fast, so the image is gone early.
    #    When you choose alpha bar directly, you control exactly how fast the image goes.           #
    ########################################################################

    T = cfg.num_timesteps

    if cfg.schedule == "linear": # if linear
        betas = torch.linspace(cfg.beta_start, cfg.beta_end, T, dtype=torch.float64) # directly gives linear space
    elif cfg.schedule == "cosine": # cosine plan
        s = cfg.cosine_s
        u = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos(((u / T + s) / (1 + s)) * (math.pi / 2)) ** 2
        a_bar = f / f[0]
        betas = 1 - a_bar[1:] / a_bar[:-1]
        betas = betas.clamp(1e-4, 0.999)
    else:
        raise ValueError("Please enter a good schedule here we only have linear and cosine")
    # alphas multiplied must always be zero so assertation needed I believe.
    assert betas.shape == (T,) and ((betas > 0) & (betas < 1)).all(), "betas must be T values in (0, 1)"

    return betas.float()

    ########################################################################
    #                           END OF YOUR CODE                           #
    ########################################################################


class Diffusion(nn.Module):
    """Holds the noise schedule buffers, the denoiser ``eps_theta``, and all reverse samplers."""

    def __init__(
        self,
        denoiser: nn.Module,
        cfg: DiffusionConfig,
        image_shape: tuple[int, ...] = (3, 64, 64),
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.cfg = cfg
        self.num_timesteps = cfg.num_timesteps
        self.image_shape = tuple(image_shape)

        # Precompute schedule quantities as buffers so .to(device) moves them with the model.
        betas = make_beta_schedule(cfg).float()
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", alphas_cumprod.sqrt())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1.0 - alphas_cumprod).sqrt())
        self.register_buffer("posterior_variance", posterior_variance.clamp_min(1e-20))

    # Short readable names (same tensors; the long names stay because tests and train.py use them).
    @property
    def alpha_bar(self) -> Tensor:
        return self.alphas_cumprod

    @property
    def sqrt_alpha_bar(self) -> Tensor:
        return self.sqrt_alphas_cumprod

    @property
    def sqrt_one_minus_alpha_bar(self) -> Tensor:
        return self.sqrt_one_minus_alphas_cumprod

    def _alpha_bar_at(self, t: Tensor, x_shape: tuple[int, ...]) -> Tensor:
        """``alpha_bar[t]`` broadcast to ``x_shape``, returning ``1.0`` wherever ``t < 0``."""
        a = extract(self.alphas_cumprod, t.clamp_min(0), x_shape)
        at_zero = (t < 0).view(t.shape[0], *([1] * (len(x_shape) - 1)))
        return torch.where(at_zero, torch.ones_like(a), a)

    def q_sample(
        self, x_0: Tensor, t: Tensor, noise: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Forward diffusion kernel ``q(x_t | x_0)``: corrupt ``x_0`` to timestep ``t``.

        Returns ``(x_t, noise)``, both with the same shape as ``x_0``. If ``noise`` is None,
        draw ``noise ~ N(0, I)`` with ``torch.randn_like(x_0)``.
        """

        ########################################################################
        # TODO: Closed-form forward corruption (Ho et al., 2020, Eq. 4;        #
        # Lecture 6 slide 20):                                                 #
        #                                                                      #
        #     x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise    #
        #                                                                      #
        # Hint: use extract(self.sqrt_alphas_cumprod, t, x_0.shape) and        #
        # extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape) so this    #
        # works for 1-D toys, 2-D toys, and 4-D images alike.                  #
        ########################################################################

        # just the implementation step
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_ab = extract(self.sqrt_alpha_bar, t, x_0.shape)
        sqrt_one_minus_ab = extract(self.sqrt_one_minus_alpha_bar, t, x_0.shape)

        x_t = sqrt_ab * x_0 + sqrt_one_minus_ab * noise
        return x_t, noise

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    def predict_score(self, x_t: Tensor, t: Tensor) -> Tensor:
        """Estimate the score ``grad_{x_t} log q_t(x_t)`` from the noise predictor ``eps_theta``."""

        ########################################################################
        # TODO: Convert the denoiser's noise prediction into the score         #
        # function (Song et al., 2021; Lecture 6 slide 57):                    #
        #                                                                      #
        #     s_theta(x_t, t) = -eps_theta(x_t, t) / sqrt(1 - alpha_bar_t)     #
        #                                                                      #
        # Derive the sign on paper from q(x_t | x_0) = N(gamma_t x_0, sigma_t^2 I):
        # why is there a minus sign? Which direction does the score point      #
        # relative to the added noise eps?                                     #
        # A: I believe or assume eps is the push away from the image. The score is the push back So it has the opposite sign.
        ########################################################################

        noisy = self.denoiser(x_t, t) # The output of the U-Net as the noise network
        return -noisy / extract(self.sqrt_one_minus_alpha_bar, t, x_t.shape) # pushes the noise towards zero

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    def ddpm_step(self, x_t: Tensor, t: Tensor, t_prev: Tensor) -> Tensor:
        """One reverse DDPM ancestral step from ``t`` to ``t_prev`` (``-1`` = final clean step)."""

        ########################################################################
        # TODO: Discrete-time reverse DDPM step (Ho et al., 2020, Alg. 2;      #
        # Lecture 6 slides 24-27).                                             #
        #                                                                      #
        # Let a_t = self._alpha_bar_at(t, x_t.shape) and                       #
        #     a_prev = self._alpha_bar_at(t_prev, x_t.shape).                  #
        # Effective step parameters (exact betas[t], alphas[t] when            #
        # t_prev = t - 1, and also valid for strided steps):                   #
        #     alpha_t = a_t / a_prev,    beta_t = 1 - alpha_t.                 #
        #                                                                      #
        # 1. Predict noise: eps = self.denoiser(x_t, t).                       #
        # 2. Compute the reverse mean mu:                                      #
        #    - If self.cfg.clip_denoised:                                      #
        #        x0_hat = ((x_t - sqrt(1 - a_t) * eps) / sqrt(a_t)).clamp(-1,1)#
        #        mu = (sqrt(a_prev) * beta_t * x0_hat                          #
        #              + sqrt(alpha_t) * (1 - a_prev) * x_t) / (1 - a_t)       #
        #    - Else (unclipped; algebraically identical before clamping!):     #
        #        mu = (x_t - (beta_t / sqrt(1 - a_t)) * eps) / sqrt(alpha_t)   #
        # 3. Reverse variance sigma_t^2 (cfg.variance):                        #
        #    - "fixed_small": beta_tilde = beta_t * (1 - a_prev) / (1 - a_t)   #
        #    - "fixed_large": beta_t                                           #
        #    Raise ValueError for any other variance name.                     #
        # 4. Sample z ~ N(0, I) and return mu + sigma_t * z, EXCEPT where      #
        #    t_prev < 0 (the final step into x_0) where NO noise is added!     #
        ########################################################################

        # sample the noise first for the backward diffusion
        e = self.denoiser(x_t, t)
        shape = x_t.shape

        alpha_t = self._alpha_bar_at(t, shape)            # image left now
        alpha_t_prev = self._alpha_bar_at(t_prev, shape)  # image left one step cleaner
        alpha = alpha_t / alpha_t_prev
        beta = 1 - alpha

        # remove this step's noise
        if self.cfg.clip_denoised:
            x0_hat = ((x_t - (1 - alpha_t).sqrt() * e) / alpha_t.sqrt()).clamp(-1, 1)
            mu = (alpha_t_prev.sqrt() * beta * x0_hat
                  + alpha.sqrt() * (1 - alpha_t_prev) * x_t) / (1 - alpha_t)
        else:
            step_noise = beta / (1 - alpha_t).sqrt() * e   # share of total noise
            mu = (x_t - step_noise) / alpha.sqrt()          # best guess

        # size of fresh noise
        if self.cfg.variance == "fixed_small":
            var = beta * (1 - alpha_t_prev) / (1 - alpha_t)
        elif self.cfg.variance == "fixed_large":
            var = beta
        else:
            raise ValueError(f"Unknown variance: {self.cfg.variance!r}")

        # add fresh noise, but not for images on the last step
        not_last = (t_prev >= 0).view(-1, *[1] * (x_t.ndim - 1)).to(x_t.dtype)
        z = torch.randn_like(x_t)
        return mu + not_last * var.clamp_min(0).sqrt() * z



        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    def ddim_step(self, x_t: Tensor, t: Tensor, t_prev: Tensor, *, eta: float = 0.0) -> Tensor:
        """One reverse DDIM step from ``t`` to ``t_prev`` (``eta=0`` deterministic ODE)."""

        ########################################################################
        # TODO: DDIM non-Markovian reverse step (Song et al., 2021, Eq. 12;    #
        # Lecture 6 slides 86-91).                                             #
        #                                                                      #
        # Let a_t = self._alpha_bar_at(t, x_t.shape) and                       #
        #     a_prev = self._alpha_bar_at(t_prev, x_t.shape).                  #
        # 1. Predict eps = self.denoiser(x_t, t).                              #
        # 2. Estimate clean x0_hat = (x_t - sqrt(1 - a_t) * eps) / sqrt(a_t).  #
        #    If self.cfg.clip_denoised, clamp x0_hat to [-1, 1].               #
        # 3. Noise scale:                                                      #
        #      sigma_t = eta * sqrt(((1 - a_prev) / (1 - a_t))                 #
        #                           * (1 - a_t / a_prev))                      #
        # 4. Direction pointing to x_t:                                        #
        #      dir_xt = sqrt((1 - a_prev - sigma_t^2).clamp_min(0.0)) * eps    #
        # 5. Return sqrt(a_prev) * x0_hat + dir_xt + sigma_t * z               #
        #    (only draw z when eta > 0; at t_prev < 0, a_prev = 1 so sigma_t   #
        #    and dir_xt vanish automatically and you return x0_hat!).          #
        #                                                                      #
        # Question for you: why does DDIM need NO retraining, and why does     #
        # eta = 0 let you sample cleanly in 50 steps instead of 1000?          #
        ########################################################################

        shape = x_t.shape # shape as typcial

        alpha_t = self._alpha_bar_at(t, shape)
        a_prev  = self._alpha_bar_at(t_prev, shape)

        # noise
        e = self.denoiser(x_t, t) # u-net output

        # clearn image trick prediction via linear velocity#
        x0_hat = (x_t - (1 - alpha_t).sqrt() * e) /alpha_t.sqrt() # equation just refactored
        if self.cfg.clip_denoised:
            x0_hat = x0_hat.clamp(-1 , 1) # clamp the image into the range it needs usuallyo

        # finally put back the estimator for the solver
        if eta == 0:
            return a_prev.sqrt() * x0_hat + (1 - a_prev).sqrt() * e # if zero

        sigma = eta * ((1 - a_prev) / (1 - alpha_t) * (1 - alpha_t / a_prev)).clamp_min(0).sqrt()
        old_noise = (1 - a_prev - sigma**2).clamp_min(0).sqrt() * e
        fresh_noise = sigma * torch.randn_like(x_t) # for the SDE since early erros accumulate its helping to add a brownian process
        return a_prev.sqrt() * x0_hat + old_noise + fresh_noise


        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    def sde_step(self, x_t: Tensor, t: Tensor, t_prev: Tensor) -> Tensor:
        """One reverse VP-SDE step via Euler-Maruyama (stochastic; uses ``predict_score``)."""

        ########################################################################
        # TODO: Reverse Variance-Preserving SDE step (Song et al., 2021;       #
        # Lecture 6 slides 49, 63, 68):                                        #
        #                                                                      #
        #     dx = [-1/2 beta(tau) x - beta(tau) s_theta(x, tau)] dtau         #
        #          + sqrt(beta(tau)) d w_bar                                   #
        #                                                                      #
        # Integrated over one backward step from t to t_prev:                  #
        #     delta_B = -log(a_t / a_prev)     (~= beta_t for single steps)    #
        #     score   = self.predict_score(x_t, t)                             #
        #     drift   = 0.5 * delta_B * (x_t + 2 * score)                      #
        #     x_prev  = x_t + drift + sqrt(delta_B) * z                        #
        #                                                                      #
        # Add noise z ~ N(0, I) only where t_prev >= 0 (no noise on the final  #
        # step into x_0).                                                      #
        #                                                                      #
        # Question for you: expand 1/sqrt(1 - beta_t) in a Taylor series to    #
        # first order in beta_t and compare this formula to ddpm_step!
        # A:  sinceits first order 1 + ß/2  -> f(0) = 1
        #       f'(0) = 1/2
        # f(ß) = 1 + beta * 0.5  #
        ########################################################################
        shape = x_t.shape
        alpha_t = self._alpha_bar_at(t, shape)
        a_prev  = self._alpha_bar_at(t_prev, shape)

        step = -torch.log(alpha_t / a_prev) # same as ddpm but just smoothened out


        score = self.predict_score(x_t, t)

        x_prev = x_t + step * (0.5 * x_t + score)

        # add the random noise
        not_last = (t_prev >= 0).view(-1, *[1] * (x_t.ndim - 1)).to(x_t.dtype)
        return x_prev + not_last * step.sqrt() * torch.randn_like(x_t) # brownian noise


        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    def ode_step(self, x_t: Tensor, t: Tensor, t_prev: Tensor) -> Tensor:
        """One Probability Flow ODE step via Euler's method (deterministic; uses ``predict_score``)."""

        ########################################################################
        # TODO: Probability Flow ODE reverse step (Song et al., 2021;          #
        # Lecture 6 slides 61-68):                                             #
        #                                                                      #
        #     dx = -1/2 beta(tau) [ x + s_theta(x, tau) ] dtau                 #
        #                                                                      #
        # Integrated backward from t to t_prev (Euler's method):               #
        #     delta_B = -log(a_t / a_prev)                                     #
        #     score   = self.predict_score(x_t, t)                             #
        #     x_prev  = x_t + 0.5 * delta_B * (x_t + score)                    #
        #                                                                      #
        # Notice the ONLY two differences from sde_step:                       #
        #   1. factor 1 (not 2) on the score, and                              #
        #   2. NO stochastic noise term!                                       #
        #                                                                      #
        # Question for you: why does halving the score coefficient cancel the  #
        # removed diffusion noise in the Fokker-Planck equation so both share  #
        # the EXACT same marginal densities q_t(x_t)?                          #
        ########################################################################

        shape = x_t.shape
        alpha_t = self._alpha_bar_at(t, shape)
        a_prev = self._alpha_bar_at(t_prev, shape)
        step = -torch.log(alpha_t / a_prev)

        score = self.predict_score(x_t, t)

        return x_t + step * 0.5 * (x_t + score)   # half the score, no noise

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    # -----------------------------------------------------------------------------------
    # Plumbing: reverse loop that drives your step methods (DDPM / DDIM / SDE / ODE).
    # -----------------------------------------------------------------------------------

    def forward(self, x_t: Tensor, t: Tensor) -> Tensor:
        """Delegate directly to the underlying noise predictor ``eps_theta(x_t, t)``."""
        return self.denoiser(x_t, t)

    @torch.no_grad()
    def sample_raw(
        self,
        x_T: Tensor,
        *,
        sampler: str = "ddim",
        steps: int = 50,
        eta: float = 0.0,
        return_trajectory: bool = False,
        trajectory_frames: int = 8,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """Integrate ``x_T`` backward to ``x_0`` in model space (works for 1-D, 2-D, or 4-D).

        If ``return_trajectory`` is True, returns ``(x_0, frames)`` with ``trajectory_frames``
        snapshots evenly spaced from ``x_T`` to ``x_0``.
        """
        if sampler not in SAMPLERS:
            raise ValueError(f"Unknown sampler: {sampler!r} (choose from {SAMPLERS})")
        grid = make_timestep_grid(self.num_timesteps, steps)
        total = len(grid)
        batch_size, device = x_T.shape[0], x_T.device
        x = x_T.clone()

        record_at: set[int] = set()
        frames: list[Tensor] = []
        if return_trajectory:
            frames.append(x.detach().cpu())
            n_mid = max(0, trajectory_frames - 2)
            if n_mid > 0 and total > 1:
                idx = torch.linspace(0, total - 2, n_mid + 2).round().long().tolist()[1:-1]
                record_at = set(idx)

        for step_idx, grid_pos in enumerate(range(total - 1, -1, -1)):
            t_val = grid[grid_pos]
            t_prev_val = grid[grid_pos - 1] if grid_pos > 0 else -1
            t = torch.full((batch_size,), t_val, device=device, dtype=torch.long)
            t_prev = torch.full((batch_size,), t_prev_val, device=device, dtype=torch.long)
            if sampler == "ddpm":
                x = self.ddpm_step(x, t, t_prev)
            elif sampler == "ddim":
                x = self.ddim_step(x, t, t_prev, eta=eta)
            elif sampler == "sde":
                x = self.sde_step(x, t, t_prev)
            else:
                x = self.ode_step(x, t, t_prev)
            if return_trajectory and step_idx in record_at:
                frames.append(x.detach().cpu())

        if return_trajectory:
            frames.append(x.detach().cpu())
            return x, frames
        return x

    @torch.no_grad()
    def sample(
        self,
        n: int,
        device: torch.device | str | None = None,
        *,
        sampler: str = "ddim",
        steps: int = 50,
        eta: float = 0.0,
        x_T: Tensor | None = None,
    ) -> Tensor:
        """Generate ``n`` NEW images ``[n, C, H, W]`` in [0, 1] for grids and FID."""
        if device is None:
            param = next(self.parameters(), None)
            device = param.device if param is not None else self.betas.device
        x_T = torch.randn((n, *self.image_shape), device=device) if x_T is None else x_T.to(device)
        x_0 = self.sample_raw(x_T, sampler=sampler, steps=steps, eta=eta)
        return to_image_range(x_0)
