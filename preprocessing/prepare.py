"""Filter one subject's fMRIPrep BOLD and movie EEG into NEST's paired targets.

    python preprocessing/prepare.py --subject sub-X --hbn HBN --out DATA

BOLD  full-run linear detrend + 0.008-Hz high-pass (temporal mean restored), resampled to a
      72x88x72, 2.4-mm box centred on the brain, keeping the frames covered by movie EEG.
EEG   cropped to the video markers, common average reference, 0.3-Hz high-pass, 60-Hz
      notch, microvolts, 500 -> 200 Hz; channels E1..E128 (lexicographic) then Cz.
Also warps DiFuMo-64 into the box and saves each run's ROI time series and FD.

Writes DATA/eeg/<movie>/<sid>.npy, DATA/paired/nest_fmriprep.zarr, DATA/paired/roi/ and
DATA/paired/atlas_eval/<sid>/. Reads fMRIPrep output from DATA/fmriprep/<subject>/.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.metrics import roi_signals  # noqa: E402

MOVIES = {"movieDM": "DespicableMe", "movieTP": "ThePresent"}
CHANNELS = sorted(f"E{i}" for i in range(1, 129)) + ["Cz"]
SHAPE, RESOLUTION = (72, 88, 72), 2.4
TR = 0.8


def box(mask_path):
    """72x88x72 2.4-mm grid centred on the brain mask's centroid."""
    mask = nib.load(mask_path)
    centre = nib.affines.apply_affine(mask.affine, np.argwhere(np.asarray(mask.dataobj) > 0)).mean(0)
    affine = np.diag([RESOLUTION] * 3 + [1.0])
    affine[:3, 3] = centre - (np.array(SHAPE) - 1) * RESOLUTION / 2
    return SHAPE, affine


def regrid(volume, affine, grid):
    return np.asarray(resample_from_to(nib.Nifti1Image(volume, affine), grid, order=1).dataobj, np.float32)


def warp_atlas(grid, xfm, hbn, out):
    """DiFuMo-64 (MNI152NLin6Asym) -> MNI152NLin2009cAsym -> subject T1w box, with fMRIPrep's ANTs."""
    out.mkdir(parents=True, exist_ok=True)
    reference, target = out / "reference.nii.gz", out / "difumo64_evaluation.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros(grid[0], np.float32), grid[1]), reference)
    bridge = hbn / "templateflow/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_from-MNI152NLin6Asym_mode-image_xfm.h5"
    difumo, bridge, xfm, reference = (p.resolve() for p in (hbn / "difumo64_2mm_maps.nii.gz", bridge, xfm, reference))
    target = target.resolve()
    binds = sorted({str(p.parent) for p in (difumo, bridge, xfm, target)})
    subprocess.run(["apptainer", "exec", "--cleanenv", *[a for b in binds for a in ("-B", b)],
                    os.environ["FMRIPREP_SIF"], "antsApplyTransforms", "-d", "3", "-e", "3", "--float", "1",
                    "-i", str(difumo), "-r", str(reference), "-o", str(target),
                    "-n", "Linear", "-t", str(xfm), "-t", str(bridge)], check=True)
    return np.maximum(np.asarray(nib.load(target).dataobj, np.float32), 0)


def movie_eeg(subject, movie, hbn):
    """Movie segment of the HBN-EEG recording, filtered to 200 Hz; also the onset rounding (s)."""
    import mne
    from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

    recordings = sorted(hbn.glob(f"cmi_bids_R*/{subject}/eeg/*task-{movie}_eeg.set"))
    if len(recordings) != 1:
        raise FileNotFoundError(f"{subject}: {len(recordings)} {movie} EEG recordings")
    with open(str(recordings[0]).replace("_eeg.set", "_events.tsv")) as handle:
        events = list(csv.DictReader(handle, delimiter="\t"))
    onset = {name: [float(e["onset"]) for e in events if name in (e.get("value"), e.get("event_code"))]
             for name in ("video_start", "video_stop")}
    if len(onset["video_start"]) != 1 or len(onset["video_stop"]) != 1:
        raise ValueError(f"{subject}: expected one video_start and one video_stop marker")
    start, stop = int(onset["video_start"][0] * 500), int(onset["video_stop"][0] * 500)
    raw = mne.io.read_raw_eeglab(recordings[0], preload=True, verbose=False).reorder_channels(CHANNELS)
    if raw.info["sfreq"] != 500 or stop > raw.n_times:
        raise ValueError(f"{subject}: unexpected EEG sampling or length")
    x = raw.get_data(start=start, stop=stop).astype(np.float64)
    x = x - x.mean(0, keepdims=True)
    x = sosfiltfilt(butter(2, 0.3 / 250, btype="highpass", output="sos"), x, axis=1)
    x = filtfilt(*iirnotch(60, 30, fs=500), x, axis=1) * 1e6
    x = resample_poly(x, 200, 500, axis=1)[:, :(stop - start) * 2 // 5]
    return x.astype(np.float32), start / 500 - onset["video_start"][0]


def clean(data):
    """Full-run linear detrend + 0.008-Hz high-pass of a (x, y, z, t) run, keeping the voxel means."""
    from nilearn.signal import clean as nilearn_clean

    series = data.reshape(-1, data.shape[-1]).T
    filtered = nilearn_clean(series, detrend=True, high_pass=0.008, t_r=TR, standardize=False)
    filtered = filtered.astype(np.float32) + series.mean(0, keepdims=True)
    return filtered.T.reshape(data.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subject", required=True, help="sub-NDAR...")
    parser.add_argument("--hbn", type=Path, required=True, help="download.sh output")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import zarr

    subject, sid = args.subject, args.subject.removeprefix("sub-")
    derivatives = args.out / "fmriprep" / subject / subject
    t1 = next(p for p in sorted(derivatives.glob("**/anat/*desc-preproc_T1w.nii.gz")) if "space-" not in p.name)
    grid = box(str(t1).replace("desc-preproc_T1w", "desc-brain_mask"))
    xfm = Path(str(t1).replace("desc-preproc_T1w.nii.gz", "from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5"))
    atlas = warp_atlas(grid, xfm, args.hbn, args.out / "paired/atlas_eval" / sid)
    store = zarr.open_group(str(args.out / "paired/nest_fmriprep.zarr"), mode="a")
    (args.out / "paired/roi").mkdir(parents=True, exist_ok=True)

    for task, movie in MOVIES.items():
        bold = sorted(derivatives.glob(f"**/func/*task-{task}_space-T1w_desc-preproc_bold.nii.gz"))
        key = f"fmri_fmriprep/{task}/{sid}"
        if not bold or (key in store and store[key].attrs.get("complete")):
            continue
        try:
            eeg, onset_rounding = movie_eeg(subject, movie, args.hbn)
        except (FileNotFoundError, ValueError) as error:
            print("skip", task, error, flush=True)
            continue
        (args.out / "eeg" / movie).mkdir(parents=True, exist_ok=True)
        np.save(args.out / "eeg" / movie / f"{sid}.npy", eeg)

        image = nib.load(bold[0])
        meta = json.loads(bold[0].with_name(bold[0].name.replace(".nii.gz", ".json")).read_text())
        start_time = float(meta.get("StartTime", 0.0))  # slice-timing reference within each TR
        frames = min(image.shape[-1], int(np.floor((eeg.shape[1] / 200 + onset_rounding - start_time) / TR)) + 1)
        filtered = clean(np.asarray(image.dataobj, np.float32))
        lo, hi = float(filtered.min()), float(filtered.max())  # one [0, 1] scaling per run
        array = store.require_group(f"fmri_fmriprep/{task}").create_array(
            sid, shape=(frames, *grid[0]), chunks=(4, *grid[0]), dtype="f4", overwrite=True)
        array.attrs.update(affine=grid[1].tolist(), norm_lo=lo, norm_hi=hi, StartTime=start_time,
                           RepetitionTime=TR, t1=str(t1), complete=False)
        roi = []
        for begin in range(0, frames, 4):
            chunk = np.stack([regrid(filtered[..., i], image.affine, grid) for i in range(begin, min(begin + 4, frames))])
            array[begin:begin + len(chunk)] = chunk
            roi.append(roi_signals((chunk - lo) / (hi - lo), atlas))
        confounds = str(bold[0]).replace("_space-T1w_desc-preproc_bold.nii.gz", "_desc-confounds_timeseries.tsv")
        with open(confounds) as handle:
            fd = np.array([float(r["framewise_displacement"]) if r["framewise_displacement"] != "n/a" else np.nan
                           for r in csv.DictReader(handle, delimiter="\t")][:frames], np.float32)
        store.require_group(f"fd/{task}").create_array(sid, data=fd, overwrite=True)
        np.savez_compressed(args.out / "paired/roi" / f"{sid}_{task}.npz", roi=np.concatenate(roi), fd=fd)
        array.attrs["complete"] = True
        print(subject, task, frames, "frames", flush=True)


if __name__ == "__main__":
    main()
