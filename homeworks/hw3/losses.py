"""The denoising diffusion / score-matching objective.   >>> TODOs are your homework. <<<

In Lecture 6 (slides 25-26 & 57-58), both the variational bound (DDPM, Ho et al. 2020) and
denoising score matching (Song et al. 2021) reduce to predicting the added Gaussian noise eps:

    L(theta) = E_{t, x_0, eps} [ w_t * || eps - eps_theta(x_t, t) ||^2 ]

With score-noise identity s_theta(x_t, t) = -eps_theta(x_t, t) / sigma_t (sigma_t = sqrt(1 - alpha_bar_t)):

    sigma_t^2 * || s_theta(x_t, t) - grad_{x_t} log q(x_t | x_0) ||^2
        = || eps - eps_theta(x_t, t) ||^2       (weighting lambda(t) = sigma_t^2 -> L_simple!)

Three variants (``cfg.train.loss``):
- ``"simple"``   Ho et al. (2020) L_simple: unweighted MSE over batch and pixels (w_t = 1).
- ``"l1"``       Mean absolute error (L1) between predicted and target noise.
- ``"min_snr"``  Min-SNR-gamma weighting (Hang et al., 2023):
                   SNR_t = alpha_bar_t / (1 - alpha_bar_t)
                   w_t   = min(SNR_t, gamma) / SNR_t
                 Per-example MSE weighted by w_t, then averaged over the batch. Prevents the
                 model from over-focusing on nearly clean timesteps where SNR_t >> gamma.

Conventions that train.py, the plots, and the report rely on: ``diffusion_loss`` returns ONE
scalar tensor (mean over batch and non-batch dimensions) that the optimizer minimizes.

Check your implementation with:

    uv run pytest homeworks/hw3 -k loss
"""

from __future__ import annotations

from torch import Tensor

LOSSES = ("simple", "l1", "min_snr") # we have a few different losses will try all later.


def diffusion_loss(
    eps_pred: Tensor,
    eps_target: Tensor,
    *,
    kind: str = "simple",
    alphas_cumprod_t: Tensor | None = None,
    min_snr_gamma: float = 5.0,
) -> Tensor:
    """Scalar denoising loss between ``eps_pred`` and ``eps_target`` (same shape ``[B, ...]``)."""

    ########################################################################
    # TODO: Implement all three kinds ("simple", "l1", "min_snr"); raise   #
    # ValueError for any other name (or if kind == "min_snr" and           #
    # alphas_cumprod_t is None).                                           #
    #                                                                      #
    # Hints:                                                               #
    # - "simple": mean squared error over all elements (batch & pixels).   #
    # - "l1":     mean absolute error over all elements.                   #
    # - "min_snr":                                                         #
    #     per_example_mse = ((eps_pred - eps_target) ** 2)                 #
    #                         .flatten(1).mean(dim=1)          # shape [B] #
    #     snr = alphas_cumprod_t / (1.0 - alphas_cumprod_t)    # shape [B] #
    #     weight = snr.clamp(max=min_snr_gamma) / snr                      #
    #     return (weight * per_example_mse).mean()                         #
    #                                                                      #
    # Question for you: what is w_t when t is small (high SNR) vs. when t  #
    # is large (low SNR)? Why does that balance coarse structure vs. fine  #
    # histopathology texture?                                              #
    #
    # A::: At small t (high SNR), w_t = γ/SNR < 1, so the almost-clean steps count less.
    # At large t (low SNR), w_t = 1, so they count fully.
    # Without this, the easy clean steps take most of the training effort.
    # With it, the model also learns the coarse tissue structure from
    # the noisy steps, and still learns the fine texture at small t. -> We have to show the loss function its far aways.
    ########################################################################

    discrepancy = eps_pred - eps_target

    if kind == "simple":
        return ((discrepancy)**2).mean()

    elif kind == "l1":
        return discrepancy.abs().mean() # will not be used probably but tried out

    elif kind == "min_snr": # made by AI because we have a known problem ->>> T. Hang, S. Gu, C. Li, J. Bao, D. Chen, H. Hu, X. Geng, B. Guo. Efficient Diffusion Training via Min-SNR Weighting Strategy. ICCV 2023, pp. 7441–7451. arXiv:2303.09556.
        if alphas_cumprod_t is None:# sanity check
            raise ValueError("min_snr needs alphas_cumprod_t")
        per_image = discrepancy.pow(2).flatten(1).mean(dim=1)   # typical squared error
        snr = alphas_cumprod_t / (1 - alphas_cumprod_t)         # check where the image is regardgin cleaness
        weight = snr.clamp(max=min_snr_gamma) / snr              # count clean images less
        return (weight * per_image).mean()

    else:
        raise ValueError("Nope")
    ########################################################################
    #                           END OF YOUR CODE                           #
    ########################################################################
