"""Encode one subject with the frozen MAISI autoencoder and pool its atlas onto the latent grid.

    python preprocessing/encode.py --subject sub-X --out DATA

The fMRIPrep T1w and every paired BOLD frame (prepare.py) are scaled to [0, 1] by their
full-scan/full-run bounds and encoded to (4, 18, 22, 18) posterior means in
DATA/latents.zarr. The DiFuMo-64 box atlas is averaged over the 4x4x4 MAISI downsampling
and normalized per ROI: DATA/atlas/<sid>.npy, (7128, 64) float16.
"""

import argparse
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.nestor import load_vae  # noqa: E402
from prepare import MOVIES, regrid  # noqa: E402

POOL = 4


@torch.inference_mode()
def encode(vae, volume, lo, hi):
    x = torch.from_numpy((volume - lo) / (hi - lo))[None, None].to(next(vae.parameters()).device)
    return vae.encode(x)[0][0].float().cpu().numpy()


def pool_atlas(maps):
    x, y, z, rois = maps.shape
    pooled = maps.reshape(x // POOL, POOL, y // POOL, POOL, z // POOL, POOL, rois).mean(axis=(1, 3, 5))
    pooled = pooled.reshape(-1, rois)
    return (pooled / (pooled.sum(0) + 1e-8)).astype(np.float16)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subject", required=True, help="sub-NDAR...")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sid = args.subject.removeprefix("sub-")
    paired = zarr.open_group(str(args.out / "paired/nest_fmriprep.zarr"), mode="r")
    runs = {task: paired[f"fmri_fmriprep/{task}/{sid}"] for task in MOVIES
            if f"fmri_fmriprep/{task}/{sid}" in paired and paired[f"fmri_fmriprep/{task}/{sid}"].attrs["complete"]}
    if not runs:
        raise ValueError(f"{args.subject}: no paired runs; run prepare.py first")
    first = next(iter(runs.values())).attrs
    grid = ((72, 88, 72), np.array(first["affine"]))
    vae = load_vae("maisi", "cuda" if torch.cuda.is_available() else "cpu").requires_grad_(False)
    store = zarr.open_group(str(args.out / "latents.zarr"), mode="a")
    common = dict(input_affine=first["affine"], scale_applied=1.0, complete=True)

    if sid not in store.require_group("smri_enc/T1w"):
        image = nib.load(first["t1"])
        data = np.asarray(image.dataobj, np.float32)
        lo, hi = float(data.min()), float(data.max())
        array = store["smri_enc/T1w"].create_array(sid, data=encode(vae, regrid(data, image.affine, grid), lo, hi))
        array.attrs.update(common, norm_lo=lo, norm_hi=hi)
    for task, target in runs.items():
        key = f"fmri_enc_fmriprep/{task}/{sid}"
        if key in store and store[key].attrs.get("complete"):
            continue
        lo, hi = target.attrs["norm_lo"], target.attrs["norm_hi"]
        latents = np.stack([encode(vae, np.asarray(target[i], np.float32), lo, hi) for i in range(target.shape[0])])
        array = store.require_group(f"fmri_enc_fmriprep/{task}").create_array(
            sid, data=latents, chunks=(1, *latents.shape[1:]), overwrite=True)
        array.attrs.update(common, norm_lo=lo, norm_hi=hi)
        print(args.subject, task, latents.shape, flush=True)

    maps = np.asarray(nib.load(args.out / "paired/atlas_eval" / sid / "difumo64_evaluation.nii.gz").dataobj, np.float32)
    (args.out / "atlas").mkdir(parents=True, exist_ok=True)
    np.save(args.out / "atlas" / f"{sid}.npy", pool_atlas(maps))


if __name__ == "__main__":
    main()
