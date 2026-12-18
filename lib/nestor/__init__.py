"""Frozen MAISI autoencoder and NEST fMRI regression models."""

import os

import torch

from lib.nestor.fmri_loss import FMRIRegressionLoss
from lib.nestor.fmri_regressor import FMRIRegressor



def _load_maisi(device):
    from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi

    vae = AutoencoderKlMaisi(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        latent_channels=4,
        num_channels=[64, 128, 256],
        num_res_blocks=[2, 2, 2],
        norm_num_groups=32,
        norm_eps=1e-6,
        attention_levels=[False] * 3,
        with_encoder_nonlocal_attn=False,
        with_decoder_nonlocal_attn=False,
        use_checkpointing=False,
        use_convtranspose=False,
        norm_float16=False,
        num_splits=1,
        dim_split=1,
    ).to(device)

    ckpt = os.environ.get("NEST_MAISI_CKPT")
    if not ckpt:
        raise RuntimeError("Set NEST_MAISI_CKPT (or pass --maisi) to the MAISI autoencoder.pt")
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    missing, unexpected = vae.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[maisi] partial load: missing={len(missing)} unexpected={len(unexpected)}")
    return vae.eval()


def load_vae(vae_version: str, device: str | torch.device = "cuda"):
    if vae_version != "maisi":
        raise ValueError("Only MAISI is supported; pre-V3NOAF VAE/data pipelines are retired")
    return _load_maisi(device)
