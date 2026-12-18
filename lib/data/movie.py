"""120-frame HBN movie windows: encoded sMRI/fMRI, raw EEG and the pooled ROI atlas.

Data folder layout (the released features, plus `paired/` from preprocessing for evaluation):

    DATA/{movieDM,movieTP}/latents.zarr   (or one DATA/latents.zarr for both movies)
    DATA/atlas/<subject>.npy
    DATA/eeg/{DespicableMe,ThePresent}/<subject>.npy
    DATA/paired/                          measured targets, ROI series, evaluation atlases
"""

import json
from pathlib import Path

import numpy as np
import torch
import zarr
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
WINDOW = 120
FRAMES = dict(movieDM=200, movieTP=240)
EEG_MOVIE = dict(movieDM="DespicableMe", movieTP="ThePresent")
EEG_SAMPLES_PER_FRAME = 160
EEG_CLIP_UV = 500.0
LATENT_SHAPE = (4, 18, 22, 18)


def cohort_file(task):
    return ROOT / f"configs/{task[-2:].lower()}_cohort.json"


def cohort_subjects(task, split):
    rows = json.loads(cohort_file(task).read_text())["subjects"]
    return sorted(r["subject"].removeprefix("sub-") for r in rows if r["split"] == split)


def latents_path(data, task):
    path = Path(data) / task / "latents.zarr"
    return path if path.exists() else Path(data) / "latents.zarr"


def eeg_window(eeg, start):
    """Raw 200-Hz EEG covering frames [start, start + 120), clipped at +-500 microvolts."""
    value = np.asarray(
        eeg[:, start * EEG_SAMPLES_PER_FRAME:(start + WINDOW) * EEG_SAMPLES_PER_FRAME], np.float32
    )
    if value.shape != (129, WINDOW * EEG_SAMPLES_PER_FRAME):
        raise ValueError("EEG does not cover the full window")
    value = np.nan_to_num(value, nan=0.0, posinf=EEG_CLIP_UV, neginf=-EEG_CLIP_UV)
    return np.clip(value, -EEG_CLIP_UV, EEG_CLIP_UV)


class MovieWindows(Dataset):
    def __init__(self, data, task, split, stride):
        self.task, self.latents_path = task, str(latents_path(data, task))
        self.atlas_dir, self.eeg_dir = Path(data) / "atlas", Path(data) / "eeg" / EEG_MOVIE[task]
        self.subjects = cohort_subjects(task, split)
        starts = range(0, FRAMES[task] - WINDOW + 1, stride)
        self.entries = [(sid, start) for sid in self.subjects for start in starts]
        self._latents = None

    @property
    def latents(self):
        if self._latents is None:
            self._latents = zarr.open_group(self.latents_path, mode="r")
        return self._latents

    def check(self):
        for sid in self.subjects:
            smri = self.latents[f"smri_enc/T1w/{sid}"]
            fmri = self.latents[f"fmri_enc_fmriprep/{self.task}/{sid}"]
            assert smri.attrs["complete"] and fmri.attrs["complete"], sid
            assert smri.shape == LATENT_SHAPE and fmri.shape[1:] == LATENT_SHAPE, sid
            assert fmri.shape[0] >= FRAMES[self.task], sid
            assert smri.attrs["scale_applied"] == fmri.attrs["scale_applied"] == 1.0, sid
            np.testing.assert_allclose(smri.attrs["input_affine"], fmri.attrs["input_affine"], atol=1e-6)
            eeg = np.load(self.eeg_dir / f"{sid}.npy", mmap_mode="r")
            assert eeg.shape[0] == 129 and eeg.shape[1] >= FRAMES[self.task] * EEG_SAMPLES_PER_FRAME, sid
            assert (self.atlas_dir / f"{sid}.npy").exists(), sid

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        sid, start = self.entries[index]
        fmri = self.latents[f"fmri_enc_fmriprep/{self.task}/{sid}"][start:start + WINDOW]
        eeg = np.load(self.eeg_dir / f"{sid}.npy", mmap_mode="r")
        return dict(
            smri=torch.from_numpy(np.asarray(self.latents[f"smri_enc/T1w/{sid}"][:], np.float32)),
            target=torch.from_numpy(np.asarray(fmri, np.float32)).permute(1, 0, 2, 3, 4),
            eeg=torch.from_numpy(eeg_window(eeg, start)),
            atlas=torch.from_numpy(np.load(self.atlas_dir / f"{sid}.npy").astype(np.float32)),
        )
