"""Reference EEG + sMRI to fMRI latent regressor."""

from einops import rearrange
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lib.nestor.blocks import ConvBlock, attention_apply, linear_apply, spatial_apply
from lib.nestor.ldm_utils import TimestepEmbedder

REVE_DIM = 512
N_ELECTRODES = 129
HRF_TAPS = 38


def hrf_conv1d(dim: int, tr: float = 0.8) -> nn.Conv1d:
    conv = nn.Conv1d(dim, dim, kernel_size=HRF_TAPS, groups=dim, bias=False)
    with torch.no_grad():
        lags = torch.arange(HRF_TAPS, dtype=torch.float64) * tr

        def gamma_pdf(values, shape):
            values = values.clamp(min=1e-9)
            return torch.exp(
                (shape - 1) * values.log() - values - torch.lgamma(torch.tensor(shape))
            )

        kernel = gamma_pdf(lags, 6.0) - gamma_pdf(lags, 16.0) / 6.0
        kernel = (kernel / kernel.sum()).flip(0).float()
        conv.weight.copy_(kernel.view(1, 1, -1).expand(dim, 1, -1))
    return conv


class EEGConditioner(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.eeg_proj = nn.Sequential(nn.Linear(REVE_DIM, dim), nn.GELU())
        self.electrode_emb = nn.Parameter(torch.empty(N_ELECTRODES, dim))
        nn.init.trunc_normal_(self.electrode_emb, std=0.02)
        self.hrf_conv = hrf_conv1d(dim)

    def forward(self, eeg: Tensor, time: int) -> Tensor:
        batch = eeg.shape[0]
        x = self.eeg_proj(eeg) + self.electrode_emb[:, None]
        x = rearrange(x, "b e p d -> (b e) d p")
        x = F.interpolate(x, size=time, mode="linear", align_corners=False)
        x = self.hrf_conv(F.pad(x, (HRF_TAPS - 1, 0), mode="replicate"))
        return rearrange(x, "(b e) d t -> (b t) e d", b=batch)


class ReveFrontend(nn.Module):
    CHUNK = 6400

    def __init__(self, unfreeze_top: int = 0):
        super().__init__()
        from lib.nestor.reve_eeg_embedder import EGI_CHANNELS, model, pos_bank

        self.reve = model

        self.unfreeze_top = int(unfreeze_top)
        for parameter in self.reve.parameters():
            parameter.requires_grad = False
        if self.unfreeze_top > 0:
            blocks = None
            for attr in ("blocks", "layers", "transformer", "encoder"):
                cand = getattr(self.reve, attr, None)
                if isinstance(cand, nn.ModuleList):
                    blocks = cand
                    break
                if cand is not None and isinstance(getattr(cand, "layers", None), nn.ModuleList):
                    blocks = cand.layers
                    break
            if blocks is None:
                raise RuntimeError("ReveFrontend: could not locate REVE block list to unfreeze")
            n = min(self.unfreeze_top, len(blocks))
            for blk in blocks[-n:]:
                for parameter in blk.parameters():
                    parameter.requires_grad = True
            print(
                f"[reve] unfroze top {n}/{len(blocks)} blocks "
                f"({sum(p.numel() for p in self.reve.parameters() if p.requires_grad)/1e6:.1f}M trainable)"
            )
        self.register_buffer("pos", pos_bank(EGI_CHANNELS).unsqueeze(0), persistent=False)
        self.norm = nn.LayerNorm(REVE_DIM)

    def forward(self, eeg: Tensor) -> Tensor:
        batch, electrodes, samples = eeg.shape
        chunks = samples // self.CHUNK
        x = eeg[:, :, : chunks * self.CHUNK].reshape(batch, electrodes, chunks, self.CHUNK)
        x = x.permute(0, 2, 1, 3).reshape(batch * chunks, electrodes, self.CHUNK)
        if self.unfreeze_top > 0:
            encoded = self.reve(x, self.pos.expand(x.shape[0], -1, -1))
        else:
            with torch.no_grad():
                encoded = self.reve(x, self.pos.expand(x.shape[0], -1, -1))
        if isinstance(encoded, (list, tuple)):
            encoded = encoded[-1]
        encoded = encoded.reshape(batch, chunks, electrodes, -1, REVE_DIM)
        encoded = encoded.permute(0, 2, 1, 3, 4).reshape(batch, electrodes, -1, REVE_DIM)
        return self.norm(encoded)


class EEGCrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int, max_queries: int = 32768):
        super().__init__()
        if max_queries <= 0:
            raise ValueError("Cross-attention query batch size must be positive")
        self.max_queries = max_queries
        self.norm = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def forward(self, x: Tensor, eeg: Tensor, temporal_shape: int) -> Tensor:
        batch = x.shape[0]
        queries = self.norm(x).unflatten(1, (temporal_shape, -1)).flatten(0, 1)
        values = self.norm_kv(eeg)

        limit = min(
            self.max_queries,
            max(1, (1 << 30) // (queries.shape[0] * queries.shape[2] * queries.element_size())),
        )
        if queries.shape[1] <= limit:
            output = self.attn(queries, values, values, need_weights=False)[0]
        else:
            output = torch.cat(
                [
                    self.attn(q, values, values, need_weights=False)[0]
                    for q in queries.split(limit, dim=1)
                ],
                dim=1,
            )
        return x + output.unflatten(0, (batch, temporal_shape)).flatten(1, 2)


class TemporalAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        window_size: int = -1,
        shift: bool = False,
        max_batch: int = 32768,
    ):
        super().__init__()
        if max_batch <= 0:
            raise ValueError("Attention batch size must be positive")
        self.max_batch = max_batch
        self.norm = nn.LayerNorm(dim)
        self.window_size = window_size
        self.shift = window_size // 2 if window_size > 0 and shift else 0
        self.temporal_attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def _attention(self, values: Tensor) -> Tensor:
        if values.shape[0] <= self.max_batch:
            return self.temporal_attn(values, values, values, need_weights=False)[0]
        return torch.cat(
            [
                self.temporal_attn(v, v, v, need_weights=False)[0]
                for v in values.split(self.max_batch, dim=0)
            ],
            dim=0,
        )

    def forward(self, x: Tensor, temporal_shape: int) -> Tensor:
        batch, _, dim = x.shape
        values = self.norm(x).unflatten(1, (temporal_shape, -1))
        spatial = values.shape[2]
        values = values.transpose(1, 2).flatten(0, 1)

        if self.window_size > 0:
            window = self.window_size
            padding = (window - values.shape[1] % window) % window
            values = F.pad(values, (0, 0, 0, padding))
            if self.shift:
                values = torch.roll(values, -self.shift, dims=1)
            windows = values.shape[1] // window
            values = values.view(-1, windows, window, dim).flatten(0, 1)
            output = self._attention(values)
            output = output.unflatten(0, (-1, windows)).flatten(1, 2)
            if self.shift:
                output = torch.roll(output, self.shift, dims=1)
            output = output[:, :temporal_shape]
        else:
            output = self._attention(values)

        output = output.unflatten(0, (batch, spatial)).transpose(1, 2).flatten(1, 2)
        return (x + output).contiguous()


class FMRIRegressor(nn.Module):
    def __init__(
        self,
        n_channels: int = 4,
        dim: int = 128,
        depth: int = 4,
        conv_dim: int | None = None,
        group_dim: int = 64,
        num_heads: int = 8,
        eeg_basis: int = 32,
        temporal_window_size: int = -1,
        fmri_time: int = 120,
        reve_unfreeze_top: int = 0,
        smri_inject: str = "tile",
        n_windows: int = 0,
        latent_spatial_shape=(18, 22, 18),
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        if len(latent_spatial_shape) != 3 or any(
            int(v) != v or v <= 0 for v in latent_spatial_shape
        ):
            raise ValueError("Expected three positive integer latent spatial dimensions")
        self.latent_spatial_shape = tuple(int(v) for v in latent_spatial_shape)
        conv_dim = conv_dim or dim
        self.depth = depth
        self.smri_inject = smri_inject

        if smri_inject == "tile":
            self.encoder = nn.Sequential(nn.Linear(n_channels, dim), nn.GELU())
        self.attn_layers = nn.ModuleList(
            TemporalAttention(dim, num_heads, temporal_window_size, shift=i % 2 == 1)
            for i in range(depth)
        )
        self.conv_layers = nn.ModuleList(
            ConvBlock(dim, dim, latent_chans=conv_dim, group_dim=group_dim, has_time=False)
            for _ in range(depth)
        )
        self.decoder = nn.Sequential(nn.GELU(), nn.Linear(dim, n_channels))

        if n_windows == 0:
            self.reve_frontend = ReveFrontend(unfreeze_top=reve_unfreeze_top)
            self.eeg_conditioner = EEGConditioner(dim)
        self.eeg_cross_attn = nn.ModuleList(EEGCrossAttention(dim, num_heads) for _ in range(depth))
        self.eeg_film_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.img_encoder = nn.Sequential(
            nn.Conv3d(n_channels, dim // 4, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(dim // 4, dim, kernel_size=1),
        )

        self.x_pos_embedder = TimestepEmbedder(dim)
        self.y_pos_embedder = TimestepEmbedder(dim)
        self.z_pos_embedder = TimestepEmbedder(dim)
        self.t_pos_embedder = TimestepEmbedder(dim)

        self.n_windows = n_windows
        if n_windows > 0:
            self.window_emb = nn.Embedding(n_windows, dim)
            nn.init.trunc_normal_(self.window_emb.weight, std=0.02)

        self.eeg_basis = eeg_basis
        if eeg_basis > 0:
            self.basis_q = nn.Parameter(torch.randn(1, dim) * 0.02)
            self.basis_coef = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, eeg_basis))
            self.basis_U = nn.Parameter(torch.randn(eeg_basis, fmri_time) * 0.02)
            self.basis_V = nn.Parameter(
                torch.randn(eeg_basis, n_channels, *self.latent_spatial_shape) * 1e-3
            )

    def _positions(self, x: Tensor) -> Tensor:
        _, _, time, height, width, depth = x.shape
        px = self.x_pos_embedder(torch.linspace(0, 1, height, device=x.device)).T
        py = self.y_pos_embedder(torch.linspace(0, 1, width, device=x.device)).T
        pz = self.z_pos_embedder(torch.linspace(0, 1, depth, device=x.device)).T
        pt = self.t_pos_embedder(torch.linspace(0, 1, time, device=x.device)).T
        return (
            x
            + px.view(1, -1, 1, height, 1, 1)
            + py.view(1, -1, 1, 1, width, 1)
            + pz.view(1, -1, 1, 1, 1, depth)
            + pt.view(1, -1, time, 1, 1, 1)
        )

    @staticmethod
    def _attend(
        x: Tensor, self_attn: nn.Module, cross_attn: nn.Module, eeg: Tensor, temporal_shape: int
    ) -> Tensor:
        x = self_attn(x, temporal_shape)
        return cross_attn(x, eeg, temporal_shape)

    def _block(self, x, image_features, cond_tokens, self_attn, cross_attn, conv):
        if self.smri_inject == "tile":
            x = x + image_features
        if cross_attn is None:
            x = attention_apply(self_attn, x, temporal_shape=x.shape[2])
        else:
            x = attention_apply(
                self._attend, x, self_attn, cross_attn, cond_tokens, temporal_shape=x.shape[2]
            )
        return spatial_apply(conv, x)

    def forward(
        self,
        x: Tensor,
        img: Tensor,
        eeg: Tensor | None = None,
        window_idx: Tensor | None = None,
        **_,
    ) -> Tensor:
        if x.shape[3:] != img.shape[2:]:
            raise ValueError("Structural and functional latent grids must match")
        if self.eeg_basis > 0 and (
            x.shape[3:] != self.basis_V.shape[2:] or x.shape[2] != self.basis_U.shape[1]
        ):
            raise ValueError("Input time/spatial shape differs from the learned EEG basis")
        image_features = self.img_encoder(img).unsqueeze(2)
        if self.smri_inject == "tile":
            x = linear_apply(self.encoder, x)
        else:
            x = image_features.expand(-1, -1, x.shape[2], -1, -1, -1).contiguous()

        batch, time = x.shape[0], x.shape[2]
        cond_tokens = None

        if self.n_windows > 0:
            if window_idx is None:
                raise ValueError("stimulus-conditioned model called without window_idx")
            cond_tokens = (
                self.window_emb(window_idx)
                .view(batch, 1, 1, -1)
                .expand(batch, time, 1, -1)
                .reshape(batch * time, 1, -1)
            )
        elif eeg is not None:
            cond_tokens = self.eeg_conditioner(self.reve_frontend(eeg), time)

        coefficients = None
        if cond_tokens is not None:
            if self.eeg_basis > 0:
                tokens = cond_tokens.reshape(batch, -1, cond_tokens.shape[-1])
                weights = torch.softmax(
                    (tokens * self.basis_q[0]).sum(-1) / tokens.shape[-1] ** 0.5, dim=1
                )
                coefficients = self.basis_coef(torch.einsum("bn,bnd->bd", weights, tokens))
            film = self.eeg_film_proj(cond_tokens.mean(1))
            x = x + film.view(batch, time, -1).permute(0, 2, 1).reshape(batch, -1, time, 1, 1, 1)

        x = self._positions(x)
        cross_layers = self.eeg_cross_attn if cond_tokens is not None else [None] * self.depth
        for self_attn, cross_attn, conv in zip(self.attn_layers, cross_layers, self.conv_layers):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(
                    self._block,
                    x,
                    image_features,
                    cond_tokens,
                    self_attn,
                    cross_attn,
                    conv,
                    use_reentrant=False,
                )
            else:
                x = self._block(x, image_features, cond_tokens, self_attn, cross_attn, conv)

        with torch.autocast(device_type=x.device.type, enabled=False):
            x = linear_apply(self.decoder, x.float())
            if coefficients is not None:
                x = x + torch.einsum(
                    "bk,kt,kcijl->bctijl",
                    coefficients.float(),
                    self.basis_U.float(),
                    self.basis_V.float(),
                )
        return x
