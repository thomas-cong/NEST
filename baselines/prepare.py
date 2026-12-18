"""Prepare the baselines: LaBraM weights, the EGI-to-10-20 montage and per-movie input caches.

    python baselines/prepare.py --data DATA --labram labram-base.pth
"""

import argparse
import ast
from pathlib import Path
import sys

import mne
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.data import ROOT, UPSTREAM, build_manifest, digest  # noqa: E402

LABRAM_SHA256 = "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c"
EGI_CHANNELS = sorted(f"E{i}" for i in range(1, 129)) + ["Cz"]


def unebolt_channels(upstream):
    """The 26 channel names UnEBOLT was released with (VU_CH_NAMES in its main.py)."""
    for node in ast.parse((Path(upstream) / "main.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "VU_CH_NAMES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Cannot find VU_CH_NAMES in UnEBOLT main.py")


def make_montage(target):
    """Spherical-spline interpolation matrix (26, 129) from the EGI net to 10-20 positions."""
    positions = mne.channels.make_standard_montage("standard_1020").get_positions()
    lookup = {name.upper(): value for name, value in positions["ch_pos"].items()}
    montage = mne.channels.make_dig_montage(
        ch_pos={name: lookup[name] for name in target}, nasion=positions["nasion"],
        lpa=positions["lpa"], rpa=positions["rpa"], coord_frame=positions["coord_frame"])
    basis = mne.io.RawArray(np.eye(129), mne.create_info(EGI_CHANNELS, 200, "eeg"), verbose=False)
    basis.set_montage("GSN-HydroCel-129")
    mapped = basis.interpolate_to(montage, method="spline", reg=1e-5)
    matrix = mapped.get_data().astype("f4")
    if mapped.ch_names != target or matrix.shape != (26, 129):
        raise ValueError("Invalid montage interpolation")
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="Feature folder with paired/ (see README)")
    parser.add_argument("--labram", type=Path, required=True, help="Official labram-base.pth")
    parser.add_argument("--work", type=Path, default=Path("runs/baselines"))
    args = parser.parse_args()
    assets = args.work / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    if not (assets / "labram-base-tensors.pt").exists():
        if digest(args.labram) != LABRAM_SHA256:
            raise ValueError("Not the official labram-base.pth")
        with torch.serialization.safe_globals([  # the archive stores argparse/numpy metadata
            argparse.Namespace, np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType,
            (np._core.multiarray.scalar, "numpy.core.multiarray.scalar")]):
            checkpoint = torch.load(args.labram, map_location="cpu", weights_only=True)
        torch.save({"model": checkpoint.get("model", checkpoint)}, assets / "labram-base-tensors.pt")
    if not (assets / "egi_to_vu.npy").exists():
        np.save(assets / "egi_to_vu.npy", make_montage(unebolt_channels(ROOT / UPSTREAM["unebolt"][0])))
    montage = np.load(assets / "egi_to_vu.npy")
    for task in ("movieDM", "movieTP"):
        manifest = args.work / task / "manifest.json"
        if not manifest.exists():
            build_manifest(args.data, task, montage, manifest)
        print(task, manifest, flush=True)


if __name__ == "__main__":
    main()
