"""Shared data for the EEG-only baselines: cohort inventory, input caches and frame datasets.

Each baseline predicts one fMRI frame from the 16 s of EEG before it, so frames 20 onward
are used. Files live under WORK (default runs/baselines):

    WORK/assets/{egi_to_vu.npy, labram-base-tensors.pt}   prepare.py
    WORK/<movie>/{manifest.json, cache/}                   prepare.py
    WORK/<movie>/<model>/                                  train_*.py, evaluate.py
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.fft import fft
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lib.data.movie import EEG_MOVIE, FRAMES, cohort_file  # noqa: E402

UPSTREAM = {"unebolt": ("external/UnEBOLT", "09a382897b85820854ddd4e47a1f851fa43d32d9"),
            "e2fnet": ("external/E2fNet", "867704cd32933a6c2208dd03818fe570e09a5eba")}
HISTORY = 20  # frames of EEG before each target (16 s at TR 0.8 s)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def use_upstream(model, path=None):
    """Check the pinned upstream checkout and put it on the import path."""
    path = Path(path or ROOT / UPSTREAM[model][0]).resolve()
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM[model][1]:
        raise ValueError(f"{model} requires upstream commit {UPSTREAM[model][1]}, found {revision} in {path}")
    sys.path.insert(0, str(path))
    return path


def inventory(data, task):
    """One row per cohort subject with its EEG, ROI targets, measured volumes and atlas."""
    data, movie, length = Path(data).resolve(), EEG_MOVIE[task], FRAMES[task]
    split = json.loads((ROOT / "configs/replication_split.json").read_text())
    owners = {s: k for k in ("train", "val", "test") for s in split[k + "_subjects"]}
    rows = []
    for member in sorted(json.loads(cohort_file(task).read_text())["subjects"], key=lambda r: r["subject"]):
        sid = member["subject"].removeprefix("sub-")
        if owners[sid] != member["split"]:
            raise ValueError(f"Split mismatch: {sid}")
        raw = data / "paired/nest_fmriprep.zarr" / f"fmri_fmriprep/{task}/{sid}"
        header = json.loads((raw / "zarr.json").read_text())
        attrs = header["attributes"]
        eeg = data / "eeg" / movie / f"{sid}.npy"
        if np.load(eeg, mmap_mode="r").shape[1] < length * 160:
            raise ValueError(f"EEG too short: {sid}")
        if header["shape"][0] < length or header["shape"][1:] != [72, 88, 72] or not attrs["complete"]:
            raise ValueError(f"Unexpected fMRI: {sid}")
        rows.append(dict(subject=sid, split=member["split"], task=task, length=length, eeg=str(eeg),
                         roi=str(data / "paired/roi" / f"{sid}_{task}.npz"), raw=str(raw),
                         atlas=str(data / "paired/atlas_eval" / sid / "difumo64_evaluation.nii.gz"),
                         norm_lo=attrs["norm_lo"], norm_hi=attrs["norm_hi"]))
    return rows


def spectra(eeg):
    """Per-frame (0.8 s) FFT magnitudes, z-scored over channels: (frames, 129, 79)."""
    length = eeg.shape[1] // 160
    blocks = eeg[:, :length * 160].reshape(129, length, 160)
    power = np.abs(fft(blocks, axis=-1)[..., 1:80])
    mean, std = power.mean(axis=0, keepdims=True), power.std(axis=0, keepdims=True)
    return np.divide(power - mean, std, out=np.zeros_like(power), where=std > 0).transpose(1, 0, 2)


def build_manifest(data, task, montage, output):
    """Cache montaged EEG (UnEBOLT), spectra (E2fNet) and ROI targets; spectral bounds from TRAIN."""
    rows, cache = inventory(data, task), output.parent / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    lower, upper = float("inf"), float("-inf")
    for row in rows:
        sid = row["subject"]
        eeg = np.asarray(np.load(row["eeg"], mmap_mode="r")[:, :row["length"] * 160], np.float32)
        eeg = np.clip(np.nan_to_num(eeg, nan=0, posinf=500, neginf=-500), -500, 500)
        spec = spectra(eeg).astype("f4")
        np.save(cache / f"{sid}_spectrum.npy", spec)
        np.save(cache / f"{sid}_montage.npy", (montage @ eeg).astype("f4"))
        with np.load(row["roi"]) as source:
            target = np.asarray(source["roi"][:row["length"]], np.float32)
        if target.shape != (row["length"], 64) or not np.isfinite(target).all():
            raise ValueError(f"Invalid ROI target: {sid}")
        np.save(cache / f"{sid}_roi.npy", target)
        if row["split"] == "train":
            lower, upper = min(lower, float(spec.min())), max(upper, float(spec.max()))
    save(output, dict(task=task, cache=str(cache.resolve()), spectrum_train_range=[lower, upper],
                      rows=rows, complete=True))


class RunBatchSampler(Sampler):
    """Shuffled batches of consecutive frames from one run (UnEBOLT's temporal correlation loss)."""

    def __init__(self, frames, batch_size=64, seed=12345):
        self.seed, self.epoch, self.batches, offset = seed, 0, [], 0
        for run in frames:
            run = np.asarray(run)
            for segment in np.split(np.arange(len(run)), np.where(np.diff(run) != 1)[0] + 1):
                count = min(int(np.ceil(len(segment) / batch_size)), len(segment) // 2)
                self.batches.extend((block + offset).tolist() for block in np.array_split(segment, count))
            offset += len(run)

    def __len__(self):
        return len(self.batches)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        order = np.arange(len(self))
        np.random.default_rng(self.seed + self.epoch).shuffle(order)
        return iter([self.batches[i] for i in order])


class MatchedFrames(Dataset):
    """(EEG input, target) per frame 20.. of each run: UnEBOLT gets 16 s of montaged EEG and
    run-normalized ROI signals, E2fNet gets 20 frame spectra and the measured volume."""

    def __init__(self, manifest, split, model):
        meta = json.loads(Path(manifest).read_text())
        self.runs = [r for r in meta["rows"] if r["split"] == split]
        self.frames = [np.arange(HISTORY, r["length"]) for r in self.runs]
        self.offsets = np.cumsum([0] + [len(f) for f in self.frames])
        self.cache, self.model = Path(meta["cache"]), model
        self.spectrum_range = meta["spectrum_train_range"]
        self.inputs, self.targets, self.raw = {}, {}, {}
        if model == "unebolt":
            from dataset_maker.preproc import normalize_data
            for r in self.runs:
                roi = np.load(self.cache / f"{r['subject']}_roi.npy")
                self.targets[r["subject"]] = normalize_data(roi.T, mode="absmax")[0].T.astype("f4")

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, index):
        i = int(np.searchsorted(self.offsets, index, side="right") - 1)
        row = self.runs[i]
        sid = row["subject"]
        frame = int(self.frames[i][index - self.offsets[i]])
        if sid not in self.inputs:
            suffix = "montage" if self.model == "unebolt" else "spectrum"
            self.inputs[sid] = np.load(self.cache / f"{sid}_{suffix}.npy", mmap_mode="r")
        if self.model == "unebolt":
            eeg = self.inputs[sid][:, (frame - HISTORY) * 160:frame * 160].copy()
            eeg -= eeg.mean(axis=1, keepdims=True)
            target = self.targets[sid][frame]
        else:
            import zarr
            if sid not in self.raw:
                self.raw[sid] = zarr.open_array(row["raw"], mode="r")
            lo, hi = self.spectrum_range
            eeg = (self.inputs[sid][frame - HISTORY:frame] - lo) / (hi - lo + 1e-10)
            target = np.asarray(self.raw[sid][frame], np.float32)
            target = ((target - row["norm_lo"]) / (row["norm_hi"] - row["norm_lo"])).transpose(2, 0, 1)
        return torch.from_numpy(np.asarray(eeg, np.float32)), torch.from_numpy(target.copy())


def build_e2fnet(shape=(72, 88, 72)):
    """Released E2fNet layers on NEST's rectangular grid (encoder output resized to 72x88)."""
    from models import EEGEncoder, EEG2fMRINet, fMRIDecoder, create_unet

    class RectangularEEGEncoder(EEGEncoder):
        def forward(self, x):
            x = self.conv4(self.conv3(self.conv2(self.conv1(x))))
            if tuple(x.shape[-2:]) != tuple(shape[:2]):
                x = F.interpolate(x, size=shape[:2], mode="bicubic")
            return x

    return EEG2fMRINet(RectangularEEGEncoder(in_channels=20, img_size=shape[0]),
                       create_unet(in_channels=256, out_channels=256),
                       fMRIDecoder(in_channels=256, out_channels=shape[2]))
