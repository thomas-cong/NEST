"""Score a trained baseline on whole TEST sequences (frame 20 on), with NEST's metrics.

    python baselines/evaluate.py --model unebolt --task movieDM

--checkpoint defaults to the VAL-selected WORK/<movie>/<model>/best.pt and also accepts the
released weights/<movie>/<model>.pt. UnEBOLT predicts the 64 ROI signals (no voxel metrics);
E2fNet volumes are scored inside the DiFuMo mask like NEST.
"""

import argparse
import contextlib
import io
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.data import MatchedFrames, build_e2fnet, save, use_upstream  # noqa: E402
from lib.metrics import masked_errors, roi_signals, sequence_scores, summarize  # noqa: E402

METRICS = ("roi_tc_mean", "fc_edge_r", "fc_edge_rmse", "masked_mse", "masked_psnr")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["unebolt", "e2fnet"], required=True)
    parser.add_argument("--task", choices=["movieDM", "movieTP"], required=True)
    parser.add_argument("--work", type=Path, default=Path("runs/baselines"))
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    run = args.work / args.task / args.model
    use_upstream(args.model)
    channels = None
    if args.model == "unebolt":
        import main as upstream
        from utils import get_input_chans
        sys.argv = [sys.argv[0]]
        with contextlib.redirect_stdout(io.StringIO()):
            model = upstream.get_models(upstream.get_args())
        channels = get_input_chans(upstream.VU_CH_NAMES)
    else:
        model = build_e2fnet()
    state = torch.load(args.checkpoint or run / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state))
    model.cuda().eval()
    torch.set_num_threads(4)

    dataset = MatchedFrames(args.work / args.task / "manifest.json", "test", args.model)
    rows = []
    for i, row in enumerate(dataset.runs):
        predictions, mse = [], []
        atlas = np.asarray(nib.load(row["atlas"]).dataobj, np.float32) if channels is None else None
        indices = range(int(dataset.offsets[i]), int(dataset.offsets[i + 1]))
        for x, y in DataLoader(Subset(dataset, indices), batch_size=16, num_workers=0):
            x = x.cuda()
            if channels is not None:
                predictions.append(model(x.reshape(-1, 26, 16, 200) / 100, input_chans=channels).cpu().numpy())
            else:
                volume = model(x).cpu().numpy().transpose(0, 2, 3, 1)
                mse.extend(masked_errors(y.numpy().transpose(0, 2, 3, 1), volume, atlas.sum(-1) > 0)[0])
                predictions.append(roi_signals(volume, atlas))
        target = np.load(dataset.cache / f"{row['subject']}_roi.npy")[dataset.frames[i]]
        with np.load(row["roi"]) as source:
            fd = source["fd"][np.isfinite(source["fd"])]
        rows.append(dict(subject=row["subject"], run_mean_fd=float(fd.mean()) if len(fd) else float("nan"),
                         **sequence_scores(target, np.concatenate(predictions), mse or None)))
    save(run / "test/report.json", dict(task=args.task, model=args.model, first_frame=20, rows=rows,
                                        summary=summarize(rows, METRICS)))
    print({k: v["mean"] for k, v in summarize(rows, METRICS)["all_fd"]["metrics"].items()})


if __name__ == "__main__":
    main()
