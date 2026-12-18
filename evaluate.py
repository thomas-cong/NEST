"""Evaluate a NEST checkpoint on whole movie sequences.

    python evaluate.py --task movieDM --split val --checkpoint runs/nest_dm/model_epoch_1.pth --data DATA

For each subject, predict 120-frame windows every 10 frames, decode every frame with the
frozen MAISI decoder, average overlapping decoded volumes and score the assembled
sequence against the measured fMRI (DM frames 0-199, TP 0-239). Scores are also reported
from frame 20 on (`common`), the span of the 16-s-history baselines. Select the epoch on
--split val; score the selected checkpoint once on --split test. --checkpoint also accepts
the released weights/<movie>/nestor.pt.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import zarr

from lib.data.movie import EEG_MOVIE, FRAMES, WINDOW, cohort_subjects, eeg_window, latents_path
from lib.metrics import masked_ssim, roi_signals, sequence_scores, summarize
from lib.nestor import FMRIRegressor, load_vae

STRIDE, COMMON_START = 10, 20


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=sorted(FRAMES), required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Feature folder with paired/ (see README)")
    parser.add_argument("--output", type=Path, help="Default: <checkpoint without suffix>_<split>")
    parser.add_argument("--maisi", type=Path, help="MAISI autoencoder.pt (default: $NEST_MAISI_CKPT)")
    parser.add_argument("--raw", action="store_true", help="Use raw instead of EMA weights")
    parser.add_argument("--shards", type=int, default=1, help="Split subjects over this many jobs")
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args(argv)
    if not 0 <= args.shard < args.shards:
        parser.error("--shard must lie in [0, --shards)")
    args.output = args.output or args.checkpoint.with_name(f"{args.checkpoint.stem}_{args.split}")
    return args


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 23), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def load_model(path, task, raw=False):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = FMRIRegressor()
    if "ema_state_dict" in state:  # train.py checkpoint
        trained = state["args"].get("task") or state["args"].get("task_pairs")
        if trained != task:
            raise ValueError(f"Checkpoint was trained on {trained}, not {task}")
        model.load_state_dict(state["model_state_dict" if raw else "ema_state_dict"], strict=True)
    else:  # released weights: the frozen REVE encoder is omitted
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or not all(k.startswith("reve_frontend.reve.") for k in missing):
            raise ValueError(f"{path} is not a NEST state dict")
    return model.cuda().eval(), state.get("epoch")


@torch.inference_mode()
def score_subject(sid, args, model, vae, latents, measured):
    task, frames = args.task, FRAMES[args.task]
    atlas = np.asarray(nib.load(args.data / "paired/atlas_eval" / sid / "difumo64_evaluation.nii.gz").dataobj,
                       np.float32)
    mask = atlas.sum(-1) > 0
    smri = torch.from_numpy(np.asarray(latents[f"smri_enc/T1w/{sid}"][:], np.float32))[None].cuda()
    eeg = np.load(args.data / "eeg" / EEG_MOVIE[task] / f"{sid}.npy", mmap_mode="r")

    counts = np.zeros(frames, np.int32)
    total = np.zeros((frames, *mask.shape), np.float32)
    for start in range(0, frames - WINDOW + 1, STRIDE):
        x = torch.from_numpy(eeg_window(eeg, start))[None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            latent = model(smri.unsqueeze(2).expand(-1, -1, WINDOW, -1, -1, -1), img=smri, eeg=x)
        latent = latent[0].float().permute(1, 0, 2, 3, 4)
        decoded = [vae.decode(latent[i:i + 2]).float().squeeze(1).cpu().numpy() for i in range(0, WINDOW, 2)]
        total[start:start + WINDOW] += np.concatenate(decoded)
        counts[start:start + WINDOW] += 1
    total /= counts[:, None, None, None]

    target = measured[f"fmri_fmriprep/{task}/{sid}"]
    lo, hi = target.attrs["norm_lo"], target.attrs["norm_hi"]
    truth_roi, pred_roi, frame_mse, frame_ssim = [], [], [], []
    for start in range(0, frames, 5):
        truth = (np.asarray(target[start:start + 5], np.float32) - lo) / (hi - lo)
        prediction = total[start:start + 5]
        truth_roi.append(roi_signals(truth, atlas))
        pred_roi.append(roi_signals(prediction, atlas))
        frame_mse.extend(np.square(truth[:, mask].astype(float) - prediction[:, mask]).mean(1))
        frame_ssim.extend(masked_ssim(torch.from_numpy(truth).cuda(),
                                      torch.from_numpy(prediction.copy()).cuda(), mask).cpu().tolist())
    truth_roi, pred_roi = np.concatenate(truth_roi), np.concatenate(pred_roi)
    frame_mse, frame_ssim = np.asarray(frame_mse), np.asarray(frame_ssim)

    fd = np.asarray(measured[f"fd/{task}/{sid}"][:], float)
    fd = fd[np.isfinite(fd)]
    mean_fd = float(fd.mean()) if len(fd) else float("nan")
    return {name: dict(subject=sid, run_mean_fd=mean_fd,
                       **sequence_scores(truth_roi[span], pred_roi[span], frame_mse[span]),
                       masked_ssim=float(frame_ssim[span].mean()))
            for name, span in (("native", slice(0, None)), ("common", slice(COMMON_START, None)))}


def main(argv=None):
    args = parse_args(argv)
    if args.maisi:
        os.environ["NEST_MAISI_CKPT"] = str(args.maisi.resolve())
    subjects = cohort_subjects(args.task, args.split)
    checkpoint_sha = digest(args.checkpoint)
    model, epoch = load_model(args.checkpoint, args.task, args.raw)
    vae = load_vae("maisi", "cuda").eval().requires_grad_(False)
    latents = zarr.open_group(str(latents_path(args.data, args.task)), mode="r")
    measured = zarr.open_group(str(args.data / "paired/nest_fmriprep.zarr"), mode="r")

    subject_dir = args.output / "subjects"
    for sid in subjects[args.shard::args.shards]:
        path = subject_dir / f"{sid}.json"
        if path.exists() and json.loads(path.read_text())["checkpoint_sha256"] == checkpoint_sha:
            continue
        result = score_subject(sid, args, model, vae, latents, measured)
        result["checkpoint_sha256"] = checkpoint_sha
        save_json(path, result)
        print(sid, f"roi_tc={result['native']['roi_tc_mean']:.4f}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "merge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        paths = [subject_dir / f"{sid}.json" for sid in subjects]
        if not all(p.exists() for p in paths):
            print(f"{sum(p.exists() for p in paths)}/{len(paths)} subjects scored; report pending", flush=True)
            return
        results = [json.loads(p.read_text()) for p in paths]
        if any(r["checkpoint_sha256"] != checkpoint_sha for r in results):
            raise ValueError("Subject results come from different checkpoints")
        native, common = [r["native"] for r in results], [r["common"] for r in results]
        report = dict(task=args.task, split=args.split, epoch=epoch, weights="raw" if args.raw else "ema",
                      checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint_sha,
                      subjects=subjects, native_rows=native, native_summary=summarize(native),
                      common_rows=common, common_summary=summarize(common))
        save_json(args.output / "report.json", report)
        print(json.dumps({k: v["mean"] for k, v in report["native_summary"]["all_fd"]["metrics"].items()}))


if __name__ == "__main__":
    main()
