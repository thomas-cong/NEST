"""Train the released UnEBOLT (LaBraM-initialized, 64 ROI outputs) on one movie.

    python baselines/train_unebolt.py --task movieDM

Released architecture, objective (0.8 MSE + 0.1 temporal + 0.1 ROI correlation) and
optimizer (AdamW 3e-4, layer decay 0.65, 5 warmup epochs, cosine). Batches are runs of
consecutive frames. Selects the epoch with the lowest VAL loss; rerunning resumes.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.data import MatchedFrames, RunBatchSampler, digest, save, use_upstream  # noqa: E402
from lib.metrics import temporal_scores  # noqa: E402


def correlation_logging(upstream_utils):
    """UnEBOLT's training log computes FC too, which fails on constant ROIs; log ROI correlation only."""
    original = upstream_utils.get_metrics

    def get_metrics(output, target, metrics, is_binary):
        if not is_binary and list(metrics) == ["corr"] and output.ndim == 2:
            return {"corr": float(np.mean([upstream_utils.corr_metric(output[:, roi], target[:, roi])
                                           for roi in range(output.shape[1])]))}
        return original(output, target, metrics, is_binary)

    return get_metrics


@torch.inference_mode()
def evaluate(dataset, model, criterion, channels):
    model.eval()
    rows = []
    for i, run in enumerate(dataset.runs):
        indices = range(int(dataset.offsets[i]), int(dataset.offsets[i + 1]))
        predictions, targets = [], []
        for x, y in DataLoader(Subset(dataset, indices), batch_size=64, num_workers=0):
            predictions.append(model(x.cuda().reshape(-1, 26, 16, 200) / 100, input_chans=channels).cpu())
            targets.append(y)
        pred, target = torch.cat(predictions), torch.cat(targets)
        windows = [temporal_scores(target[s:s + 120].numpy(), pred[s:s + 120].numpy())
                   for s in range(0, len(pred) - 119, 10)]
        rows.append(dict(subject=run["subject"], loss=float(criterion(pred, target)),
                         **{k: float(np.mean([w[k] for w in windows])) for k in ("roi_tc_mean", "fc_edge_r")}))
    result = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "subject"}
    if not np.isfinite(result["loss"]):
        raise ValueError("Nonfinite evaluation loss")
    return dict(metrics=result, subjects=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["movieDM", "movieTP"], required=True)
    parser.add_argument("--work", type=Path, default=Path("runs/baselines"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args()
    use_upstream("unebolt")
    import main as upstream
    from engine import train_one_epoch
    from optim_factory import LayerDecayValueAssigner, create_optimizer
    from utils import NativeScalerWithGradNormCount, cosine_scheduler, get_input_chans
    import utils as upstream_utils

    upstream_utils.get_metrics = correlation_logging(upstream_utils)
    sys.argv = [sys.argv[0]]
    args = upstream.get_args()
    args.epochs, args.seed = options.epochs, options.seed
    args.pretrained_weights = str(options.work / "assets/labram-base-tensors.pt")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    manifest, output = options.work / options.task / "manifest.json", options.work / options.task / "unebolt"
    config = dict(manifest_sha256=digest(manifest), epochs=args.epochs, args=vars(args))
    output.mkdir(parents=True, exist_ok=True)
    if (output / "config.json").exists() and json.loads((output / "config.json").read_text()) != config:
        raise ValueError(f"{output} holds a run with a different configuration")
    save(output / "config.json", config)

    train = MatchedFrames(manifest, "train", "unebolt")
    val = MatchedFrames(manifest, "val", "unebolt")
    sampler = RunBatchSampler(train.frames, args.batch_size, args.seed)
    loader = DataLoader(train, batch_sampler=sampler, num_workers=options.workers, pin_memory=True)
    with contextlib.redirect_stdout(io.StringIO()):
        model = upstream.get_models(args).cuda()
        upstream.initialize_encoder(model, args)
        depth = model.get_num_layers()
        assigner = LayerDecayValueAssigner([args.layer_decay ** (depth + 1 - i) for i in range(depth + 2)])
        optimizer = create_optimizer(args, model, skip_list=model.no_weight_decay(),
                                     get_num_layer=assigner.get_layer_id, get_layer_scale=assigner.get_scale)
    criterion = upstream.CustomMSECorrLoss(dict(mse=.8, temporal=.1, roi=.1))
    scaler = NativeScalerWithGradNormCount()
    channels = get_input_chans(upstream.VU_CH_NAMES)
    lr = cosine_scheduler(args.lr, args.min_lr, args.epochs, len(loader),
                          warmup_epochs=min(args.warmup_epochs, args.epochs - 1))
    wd = np.full(len(lr), args.weight_decay)

    start, best, latest = 0, float("inf"), output / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        start, best = state["epoch"] + 1, state["best"]
        del state
    for epoch in range(start, args.epochs):
        started = time.monotonic()
        sampler.set_epoch(epoch)
        train_one_epoch(model, criterion, loader, optimizer, torch.device("cuda"), epoch, scaler,
                        max_norm=args.clip_grad, start_steps=epoch * len(loader), lr_schedule_values=lr,
                        wd_schedule_values=wd, num_training_steps_per_epoch=len(loader), update_freq=1,
                        ch_names=upstream.VU_CH_NAMES, is_binary=False)
        val_eval = evaluate(val, model, criterion, channels)
        value = val_eval["metrics"]["loss"]
        improved, best = value < best, min(best, value)
        save(output / f"epoch_{epoch + 1:03d}.json",
             dict(epoch=epoch + 1, seconds=time.monotonic() - started, val=val_eval))
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                     epoch=epoch, best=best, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
        torch.save(state, latest.with_suffix(".tmp"))
        latest.with_suffix(".tmp").replace(latest)
        if improved:
            torch.save(dict(model=state["model"], epoch=epoch + 1, validation_loss=value), output / "best.pt")
        print(json.dumps(dict(epoch=epoch + 1, val=val_eval["metrics"])), flush=True)


if __name__ == "__main__":
    main()
