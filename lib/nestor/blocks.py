"""Tensor-axis helpers and convolution blocks shared by NEST regression."""

from einops import rearrange
import torch
from torch import Tensor
import torch.nn as nn


def linear_apply(func, x: Tensor, *args, **kwargs) -> Tensor:
    B, C, *shape = x.shape
    x = rearrange(x, "b c ... -> (b ...) c")
    x = func(x, *args, **kwargs)
    x = x.unflatten(0, (B, *shape))
    return rearrange(x, "b ... c -> b c ...")


def spatial_apply(func, x: Tensor, *args, **kwargs) -> Tensor:
    B, C, *T, H, W, D = x.shape
    x = rearrange(x, "b c ... h w d -> (b ...) c h w d")
    x = func(x, *args, **kwargs)
    x = x.unflatten(0, (B, *T))
    return rearrange(x, "b ... c h w d -> b c ... h w d")


def temporal_apply(func, x: Tensor, *args, **kwargs) -> Tensor:
    B, C, T, H, W, D = x.shape
    x = rearrange(x, "b c t h w d -> (b h w d) c t")
    x = func(x, *args, **kwargs)
    x = x.unflatten(0, (B, H, W, D))
    return rearrange(x, "b h w d c t -> b c t h w d")


def attention_apply(func, x: Tensor, *args, **kwargs) -> Tensor:
    B, C, *T, H, W, D = x.shape
    x = rearrange(x, "b c ... h w d -> b (... h w d) c")
    x = func(x, *args, **kwargs)
    x = x.unflatten(1, (*T, H, W, D))
    return rearrange(x, "b ... h w d c -> b c ... h w d")


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_chans: int,
        out_chans: int,
        latent_chans: int | None = None,
        group_dim: int = 32,
        has_time: bool = False,
    ):
        super().__init__()
        latent_chans = latent_chans or in_chans
        n_norm_groups = min(32, latent_chans)
        n_groups = latent_chans // group_dim or 1
        self.sconv = nn.Sequential(
            nn.GELU(),
            nn.GroupNorm(n_norm_groups, in_chans),
            nn.Conv3d(in_chans, latent_chans, kernel_size=1),
            nn.Conv3d(latent_chans, latent_chans, kernel_size=3, padding=1, groups=n_groups),
            nn.GELU(),
            nn.GroupNorm(n_norm_groups, latent_chans),
            nn.Conv3d(latent_chans, out_chans, kernel_size=1),
        )

        self.linear_skip = in_chans != out_chans
        if self.linear_skip:
            self.res = nn.Linear(in_chans, out_chans)

        self.has_time = has_time
        if has_time:
            self.tconv = nn.Sequential(
                nn.GELU(),
                nn.GroupNorm(n_norm_groups, in_chans),
                nn.Conv1d(out_chans, out_chans, kernel_size=3, padding=1),
            )

    def forward(self, x: Tensor) -> Tensor:
        B, C, *T, H, W, D = x.shape
        h = spatial_apply(self.sconv, x)

        if self.has_time:
            h = temporal_apply(self.tconv, h)

        if self.linear_skip:
            x = linear_apply(self.res, x)

        x = x + h
        return x
