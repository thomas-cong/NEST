"""NEST objective: ROI correlation + 2 latent MSE + 0.5 temporal Gram loss."""

import os

import torch
from torch import Tensor

MSE_WEIGHT = 2.0
GRAM_WEIGHT = 0.5
CHANNEL_WEIGHTS = os.path.join(os.path.dirname(__file__), "..", "data", "latent_atlas_W.pt")


class FMRIRegressionLoss:
    def __init__(self, channel_weights_path: str = CHANNEL_WEIGHTS):
        self.channel_weights = torch.load(channel_weights_path, map_location="cpu")["W"].float()

    def _project_rois(self, latent: Tensor, atlas: Tensor) -> Tensor:
        batch, channels, time = latent.shape[:3]
        voxels = latent.permute(0, 2, 1, 3, 4, 5).reshape(batch, time, channels, -1)
        per_channel = torch.einsum("btcv,bvr->btrc", voxels, atlas)
        weights = self.channel_weights.to(latent.device, latent.dtype)
        return torch.einsum("btrc,rc->btr", per_channel, weights)

    @staticmethod
    def _correlation_loss(prediction: Tensor, target: Tensor) -> Tensor:
        prediction = prediction - prediction.mean(dim=1, keepdim=True)
        target = target - target.mean(dim=1, keepdim=True)
        correlation = (prediction * target).sum(dim=1)
        correlation /= prediction.norm(dim=1) * target.norm(dim=1) + 1e-06
        return 1.0 - correlation.mean()

    @staticmethod
    def _temporal_gram(values: Tensor) -> Tensor:
        values = values - values.mean(dim=2, keepdim=True)
        values = values / (values.norm(dim=2, keepdim=True) + 1e-06)
        return values @ values.transpose(1, 2)

    def _gram_loss(self, prediction: Tensor, target: Tensor) -> Tensor:
        pred_gram = self._temporal_gram(prediction)
        target_gram = self._temporal_gram(target)
        time = pred_gram.shape[1]
        off_diagonal = ~torch.eye(time, dtype=torch.bool, device=pred_gram.device)
        pred_values = pred_gram[:, off_diagonal]
        target_values = target_gram[:, off_diagonal]
        pred_values -= pred_values.mean(dim=1, keepdim=True)
        target_values -= target_values.mean(dim=1, keepdim=True)
        correlation = (pred_values * target_values).sum(dim=1)
        correlation /= pred_values.norm(dim=1) * target_values.norm(dim=1) + 1e-06
        return 1.0 - correlation.mean()

    def __call__(self, model, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        target, smri = batch["target"], batch["smri"]
        prediction = model(smri.unsqueeze(2).expand_as(target), img=smri, eeg=batch["eeg"])
        predicted_rois = self._project_rois(prediction, batch["atlas"])
        target_rois = self._project_rois(target, batch["atlas"])
        corr_loss = self._correlation_loss(predicted_rois, target_rois)
        mse_loss = (prediction - target).pow(2).mean()
        gram_loss = self._gram_loss(predicted_rois, target_rois)
        loss = corr_loss + MSE_WEIGHT * mse_loss + GRAM_WEIGHT * gram_loss
        logs = dict(corr_loss=corr_loss.detach(), mse=mse_loss.detach(), gram_loss=gram_loss.detach())
        return loss, logs
