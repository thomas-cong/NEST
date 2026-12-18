"""Train the released E2fNet (EEG spectra -> fMRI volume) on one movie.

    python baselines/train_e2fnet.py --task movieDM

Released modules and objective (0.5 MSE + 0.5 SSIM) on 72x88 slices with 72 output
channels; AdamW 1e-3, 50 warmup updates, five cosine restart cycles, clipping at 1.
Selects the epoch with the highest VAL SSIM; rerunning resumes.
"""

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.data import MatchedFrames, build_e2fnet, digest, save, use_upstream  # noqa: E402


@torch.inference_mode()
def evaluate(loader, model, criterion, metric):
    model.eval()
    loss_sum, score_sum, samples = 0., 0., 0
    for x, y in loader:
        prediction, y = model(x.cuda()), y.cuda()
        loss_sum += float(criterion(prediction, y)) * len(y)
        score_sum += float(metric(prediction, y)) * len(y)
        criterion.ssim.reset()
        metric.reset()
        samples += len(y)
    return dict(loss=loss_sum / samples, ssim=score_sum / samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["movieDM", "movieTP"], required=True)
    parser.add_argument("--work", type=Path, default=Path("runs/baselines"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    use_upstream("e2fnet")
    from losses import ssim_mse_loss
    from diffusers.optimization import get_cosine_with_hard_restarts_schedule_with_warmup
    from torchmetrics.image import StructuralSimilarityIndexMeasure

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    manifest, output = args.work / args.task / "manifest.json", args.work / args.task / "e2fnet"
    config = dict(manifest_sha256=digest(manifest), epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "config.json").exists() and json.loads((output / "config.json").read_text()) != config:
        raise ValueError(f"{output} holds a run with a different configuration")
    save(output / "config.json", config)

    train = MatchedFrames(manifest, "train", "e2fnet")
    val = MatchedFrames(manifest, "val", "e2fnet")
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=True)
    val_loader = DataLoader(val, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    model = build_e2fnet().cuda()
    criterion = ssim_mse_loss(lambda_ssim=.5, lambda_mes=.5).cuda()
    metric = StructuralSimilarityIndexMeasure(data_range=1.).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = get_cosine_with_hard_restarts_schedule_with_warmup(
        optimizer, num_warmup_steps=min(50, len(train_loader) * args.epochs - 1),
        num_training_steps=len(train_loader) * args.epochs, num_cycles=max(1, args.epochs // 10))

    start, best, latest = 0, -float("inf"), output / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        start, best = state["epoch"] + 1, state["best"]
        del state
    for epoch in range(start, args.epochs):
        model.train()
        started, total, count = time.monotonic(), 0., 0
        for step, (x, y) in enumerate(train_loader):
            x, y = x.cuda(), y.cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            criterion.ssim.reset()
            total, count = total + float(loss.detach()) * len(y), count + len(y)
            if step % 100 == 0:
                print(json.dumps(dict(epoch=epoch + 1, step=step, steps=len(train_loader),
                                      loss=float(loss.detach()))), flush=True)
        validation = evaluate(val_loader, model, criterion, metric)
        improved, best = validation["ssim"] > best, max(best, validation["ssim"])
        row = dict(epoch=epoch + 1, train_loss=total / count, seconds=time.monotonic() - started, val=validation)
        save(output / f"epoch_{epoch + 1:03d}.json", row)
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     epoch=epoch, best=best, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
        torch.save(state, latest.with_suffix(".tmp"))
        latest.with_suffix(".tmp").replace(latest)
        if improved:
            torch.save(dict(model=state["model"], epoch=epoch + 1, validation_ssim=best), output / "best.pt")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
