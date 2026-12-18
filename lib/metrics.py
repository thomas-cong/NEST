"""Sequence metrics against measured fMRI: ROI time courses, FC and masked voxel errors."""

import numpy as np
import torch
from torch.nn import functional as F

METRICS = ("roi_tc_mean", "masked_mse", "masked_psnr", "masked_ssim", "fc_edge_r", "fc_edge_rmse", "fc_edge_mse")


def correlation(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    x, y = x - x.mean(), y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.sum(x * y) / denom) if denom > 1e-12 else float("nan")


def roi_signals(volumes, atlas):
    """Atlas-weighted mean of each (time, x, y, z) frame over each ROI of an (x, y, z, ROI) atlas."""
    volumes, atlas = np.asarray(volumes), np.asarray(atlas)
    if atlas.ndim != 4 or tuple(volumes.shape[1:]) != tuple(atlas.shape[:3]):
        raise ValueError("Volume/atlas geometry mismatch")
    if not np.isfinite(atlas).all() or np.any(atlas < 0):
        raise ValueError("Atlas must be finite and nonnegative")
    weights = atlas.reshape(-1, atlas.shape[-1])
    sums = weights.sum(0)
    values = volumes.reshape(len(volumes), -1) @ weights
    return np.divide(values, sums, out=np.full_like(values, np.nan), where=sums > 0)


def temporal_scores(target, prediction):
    """Mean ROI temporal correlation and FC edge agreement for (time, ROI) arrays.

    A finite prediction with undefined correlation for a valid target ROI scores zero. FC is
    left undefined unless every valid target ROI has a valid predicted time course.
    """
    target, prediction = np.asarray(target, np.float64), np.asarray(prediction, np.float64)
    if target.shape != prediction.shape or target.ndim != 2 or len(target) < 3:
        raise ValueError("Expected matching (time, ROI) arrays with >=3 frames")
    target_ok = np.isfinite(target).all(0) & (np.nanstd(target, axis=0) > 1e-12)
    pred_ok = np.isfinite(prediction).all(0) & (np.nanstd(prediction, axis=0) > 1e-12)
    scores = np.full(target.shape[1], np.nan)
    for roi in np.flatnonzero(target_ok):
        if not np.isfinite(prediction[:, roi]).all():
            raise ValueError("Nonfinite predicted ROI signal")
        value = correlation(target[:, roi], prediction[:, roi])
        scores[roi] = value if np.isfinite(value) else 0.0
    result = dict(roi_tc_mean=float(np.nanmean(scores)) if target_ok.any() else float("nan"),
                  roi_tc=scores.tolist(), fc_edge_r=float("nan"), fc_edge_rmse=float("nan"))
    common = target_ok & pred_ok
    if common.sum() == target_ok.sum() >= 3:
        idx = np.triu_indices(int(common.sum()), k=1)
        a = np.corrcoef(target[:, common].T)[idx]
        b = np.corrcoef(prediction[:, common].T)[idx]
        result.update(fc_edge_r=correlation(a, b), fc_edge_rmse=float(np.sqrt(np.mean((a - b) ** 2))))
    return result


def masked_errors(target, prediction, mask):
    """Per-frame MSE and PSNR (unit range) inside a boolean voxel mask."""
    if target.shape != prediction.shape or target.shape[1:] != mask.shape or not mask.any():
        raise ValueError("Matching volumes and a nonempty atlas mask required")
    delta = (target[:, mask] - prediction[:, mask]).astype(np.float64)
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite volumes")
    mse = np.mean(delta ** 2, axis=1)
    return mse, -10 * np.log10(np.maximum(mse, 1e-30))


def masked_ssim(truth, prediction, mask):
    """7x7x7 uniform-window SSIM at data range 1 for (time, x, y, z) tensors, averaged over the mask."""
    def window(x):
        return F.avg_pool3d(F.pad(x, (3,) * 6, mode="reflect"), 7, 1)

    x, y = truth[:, None], prediction[:, None]
    mx, my = window(x), window(y)
    unbiased = 343.0 / 342.0
    vx = (window(x * x) - mx * mx) * unbiased
    vy = (window(y * y) - my * my) * unbiased
    cov = (window(x * y) - mx * my) * unbiased
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return ssim[:, 0, torch.as_tensor(mask, device=ssim.device)].mean(1)


def sequence_scores(target_roi, predicted_roi, frame_mse=None):
    """Scores of one assembled (time, ROI) sequence, plus voxel MSE/PSNR if per-frame MSE is given."""
    result = dict(frames=len(target_roi), **temporal_scores(target_roi, predicted_roi),
                  masked_mse=float("nan"), masked_psnr=float("nan"))
    if frame_mse is not None:
        mse = np.asarray(frame_mse, float)
        if mse.shape != (len(target_roi),) or not np.isfinite(mse).all() or np.any(mse < 0):
            raise ValueError("One finite nonnegative voxel MSE per frame required")
        result.update(masked_mse=float(mse.mean()),
                      masked_psnr=float(np.mean(-10 * np.log10(np.maximum(mse, 1e-30)))))
    result["fc_edge_mse"] = result["fc_edge_rmse"] ** 2
    return result


def subject_average(rows, metric):
    """Average rows within each subject, then over subjects; undefined subjects are counted."""
    subjects = sorted({row["subject"] for row in rows})
    if not subjects:
        raise ValueError("No scored subjects")
    values = [np.mean([r[metric] for r in rows if r["subject"] == sid]) for sid in subjects]
    return dict(mean=float(np.mean(values)), subjects=len(subjects),
                defined_subjects=int(np.isfinite(values).sum()),
                per_subject=dict(zip(subjects, map(float, values))))


def summarize(rows, metrics=METRICS):
    """Subject-averaged metrics over all subjects and over subjects with mean run FD < 0.2 mm."""
    groups = (("all_fd", rows), ("fd_lt_0_2", [r for r in rows if r["run_mean_fd"] < 0.2]))
    return {label: dict(subjects=len({r["subject"] for r in selected}),
                        metrics={k: subject_average(selected, k) for k in metrics} if selected else {})
            for label, selected in groups}
