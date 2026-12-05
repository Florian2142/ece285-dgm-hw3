"""Your time-conditioned U-Net denoiser eps_theta(x_t, t).   >>> TODOs are your homework. <<<

In a denoising diffusion model, ONE shared neural network predicts the Gaussian noise eps
added to a clean image x_0 at ANY timestep t in {0, ..., T - 1}:

    x_t [B, 3, H, W]  --+
                        +--> UNet --> eps_hat [B, 3, H, W]   (unconstrained; NO tanh!)
    t   [B]           --+

The U-Net has three classic pieces (Ho et al., 2020; Ronneberger et al., 2015; Lecture 6):

1. ``SinusoidalTimeEmbedding``: maps integer/float timestep ``t [B]`` to a smooth vector
   ``[B, dim]`` of sines and cosines across frequencies.
2. ``ResBlock``: two 3x3 convolutions with GroupNorm + SiLU, conditioned on the time
   embedding (added into the feature map), plus a residual skip connection.
3. ``UNet``: encoder (downsampling, saving skip feature maps at each scale) -> bottleneck ->
   decoder (upsampling, concatenating the matching skip features) -> 3-channel noise output.

Work through the TODOs in this order and check each one as you go
(skipped = still TODO, passed = done; or use notebooks/02_diffusion_step_by_step.ipynb):

    1. SinusoidalTimeEmbedding    uv run pytest homeworks/hw3 -k time_emb
    2. ResBlock                   uv run pytest homeworks/hw3 -k resblock
    3. UNet                       uv run pytest homeworks/hw3 -k unet

Contract (train.py, diffusion.py, and the tests use only this interface):
- ``SinusoidalTimeEmbedding(dim)(t)``: ``t [B]`` -> ``[B, dim]`` in [-1, 1]
- ``ResBlock(in_ch, out_ch, time_emb_dim)(x, t_emb)``: ``[B, in_ch, H, W]`` -> ``[B, out_ch, H, W]``
- ``UNet(cfg, image_size)(x_t, t)``: ``x_t [B, 3, H, W]``, ``t [B]`` -> ``eps_hat [B, 3, H, W]``
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from hw3.config import ModelConfig


def group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """GroupNorm with ``min(max_groups, channels)`` valid groups (works for tiny test widths)."""
    return nn.GroupNorm(math.gcd(max_groups, channels), channels)


class SinusoidalTimeEmbedding(nn.Module):
    """Map timesteps ``t [B]`` -> sinusoidal positional features ``[B, dim]`` in [-1, 1]."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2 != 0 or dim <= 0:
            raise ValueError(f"time embedding dim must be a positive even integer, got {dim}")
        self.dim = dim

    def forward(self, t: Tensor) -> Tensor:
        """``t [B]`` (int or float) -> ``[B, dim]``."""

        ########################################################################
        # TODO: Sinusoidal positional embedding (Vaswani et al., 2017;         #
        # Ho et al., 2020; Lecture 6 slide 28).                                #
        #                                                                      #
        # Let half = self.dim // 2. Compute geometrically spaced frequencies:  #
        #   freqs = exp(-log(10000) * i / (half - 1))   for i = 0..half-1      #
        # (handle half == 1 cleanly), then angles = t[:, None].float() * freqs #
        # and concatenate [sin(angles), cos(angles)] along dim=-1 -> [B, dim]. #
        #                                                                      #
        # Question for you: why not feed the scalar t / T directly as a single #
        # extra channel into Conv2d? What do multiple frequencies give the     #
        # network across fine (small t) vs. coarse (large t) noise levels?     #
        # A::: single scalar t/T is hard for the network to use.
        # Sinusoidal features at many frequencies give a rich,
        # smooth code of t: high frequencies separate nearby timesteps,
        # low frequencies give the coarse noise level.
        # This makes conditioning on t much easier to learn. -> I guess its similar so positional encdings in transformers
        ########################################################################

        halb = self.dim // 2

        i = torch.arange(halb, device = t.device)
        frequencies = torch.exp(-math.log(10000) * i / (halb - 1))

        angles = t[:, None].float() * frequencies[None, :]

        return torch.cat([angles.sin(), angles.cos()], dim=-1) # concateate the vector

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################


class ResBlock(nn.Module):
    """Residual conv block conditioned on the time embedding ``t_emb [B, time_emb_dim]``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        *,
        num_groups: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_emb_dim = time_emb_dim

        ########################################################################
        # TODO: Build a DDPM residual block with time conditioning.            #
        #                                                                      #
        # Standard structure (Ho et al., 2020; Lecture 6 slide 28):            #
        #   1. block1: group_norm(in_channels, num_groups) -> SiLU ->          #
        #              Conv2d(in_channels, out_channels, 3, padding=1)         #
        #   2. time_mlp: SiLU -> Linear(time_emb_dim, out_channels)            #
        #      (broadcast over H, W and added to the hidden activations)       #
        #   3. block2: group_norm(out_channels, num_groups) -> SiLU ->         #
        #              Dropout(dropout) ->                                     #
        #              Conv2d(out_channels, out_channels, 3, padding=1)        #
        #   4. skip: Identity if in_channels == out_channels else              #
        #            Conv2d(in_channels, out_channels, kernel_size=1)          #
        #                                                                      #
        # Question for you: why do diffusion U-Nets prefer GroupNorm over      #
        # BatchNorm? (Think about small batches and train vs. eval stats       #
        # across different noise levels t.)
        # A::: Well because different noises can be from different times and
        # this would make the average very very noisy. Hence we use a groupnorm
        # which focuses only on one picture and all its channels.          #
        ########################################################################

       # here we only built the resNET block
        self.block1 = nn.Sequential(
            group_norm(in_channels, num_groups),
            nn.SiLU(), # eventually try relu later
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
        )
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, out_channels))
        self.block2 = nn.Sequential(
            group_norm(out_channels, num_groups),
            nn.SiLU(),
            nn.Dropout(dropout), # regularization
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )


        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    def forward(self, x: Tensor, t_emb: Tensor) -> Tensor:
        """``x [B, in_c, H, W]``, ``t_emb [B, time_emb_dim]`` -> ``[B, out_c, H, W]``."""

        ########################################################################
        # TODO: Apply block1, add the projected time embedding                 #
        # ``[:, :, None, None]``, apply block2, and add the residual skip.     #
        ########################################################################

        h = self.block1(x)
        h = h + self.time_mlp(t_emb)[:, :, None, None]  # add the time as defined in the time embeddings layer.
        h = self.block2(h) # uses now both informatino the noise from block1 + time
        return h + self.skip(x) # skipping better for vanishing gradients

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################


class UNet(nn.Module):
    """Time-conditioned U-Net ``eps_theta(x_t, t)`` for ``[B, C, H, W]`` images."""

    def __init__(self, cfg: ModelConfig, image_size: int = 64, in_channels: int = 3) -> None:
        super().__init__()
        self.cfg = cfg
        self.image_size = image_size
        self.in_channels = in_channels

        ########################################################################
        # TODO: Build the U-Net denoiser from SinusoidalTimeEmbedding and      #
        # ResBlock.                                                            #
        #                                                                      #
        #                                                                      #
        # Question for you: why must the output head have NO Tanh or Sigmoid?  #
        # What is the target distribution of eps_theta(x_t, t)?                #
        #
        # A::: Well its gaussian noise and it has no limit. Applying these functions would distort that.-
        ########################################################################


        # Claude helped here with the generalization
        d = cfg.time_emb_dim
        base = cfg.base_channels
        mults = list(cfg.channel_mults)

        def block(cin: int, cout: int) -> ResBlock:
            return ResBlock(cin, cout, d, num_groups=cfg.num_groups, dropout=cfg.dropout)

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d)
        )
        self.input_conv = nn.Conv2d(in_channels, base, 3, padding=1)


        # encoder: one ResBlock per level, skip saved, then downsample (not at the last level)
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        skip_channels = []
        ch = base
        for level, mult in enumerate(mults):
            out_ch = base * mult
            self.down_blocks.append(block(ch, out_ch))
            ch = out_ch
            skip_channels.append(ch) # skip the channels for vanishing gradients and better trianing
            last = level == len(mults) - 1
            self.downsamples.append(
                nn.Identity() if last else nn.Conv2d(ch, ch, 3, stride=2, padding=1) # use stride 2 to downsample
            )

        self.mid = nn.ModuleList([block(ch, ch), block(ch, ch)])

        # decoder (deepest first): concat skip -> ResBlock -> upsample (not at the top level)
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for level in reversed(range(len(mults))):
            out_ch = base * mults[level]
            self.up_blocks.append(block(ch + skip_channels[level], out_ch))
            ch = out_ch
            self.upsamples.append(
                nn.Identity()
                if level == 0
                else nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, 3, padding=1)
                )
            )

        self.out = nn.Sequential(
            group_norm(ch, cfg.num_groups), nn.SiLU(), nn.Conv2d(ch, in_channels, 3, padding=1)
        )

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        """``x [B, C, H, W]``, ``t [B]`` -> predicted noise ``eps_hat [B, C, H, W]``."""

        ########################################################################
        # TODO: Embed t, run encoder (saving skip maps), bottleneck, decoder   #
        # (concatenating skips in LIFO order), and output head.                #
        ########################################################################

        time = self.time_mlp(t)
        h = self.input_conv(x)

        skips = []
        for block, down in zip(self.down_blocks, self.downsamples, strict=True): # encoder
            h = block(h, time)
            skips.append(h)
            h = down(h)

        for block in self.mid: # bottleneck layer
            h = block(h, time)

        for block, up in zip(self.up_blocks, self.upsamples, strict=True): # decoder
            h = torch.cat([h, skips.pop()], dim=1)  # this here makes the skip connection horizontally from encoder to decodeer helps with spatial enrichtment
            h = block(h, time)
            h = up(h)

        return self.out(h)

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################
