"""Train NEST on one HBN movie: EEG + sMRI -> 120 frames of fMRI latents.

    python train.py --task movieDM --data DATA --output runs/nest_dm

Hyperparameters are fixed to the published configuration. A checkpoint is written after
every epoch; rerunning the same command continues from the latest one.
"""

import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
import tqdm

from lib.data.movie import MovieWindows
from lib.nestor import FMRIRegressionLoss, FMRIRegressor

EPOCHS = 20
BATCH_SIZE = 2
TRAIN_STRIDE = 5
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
EMA_DECAY = 0.999
NUM_WORKERS = 6


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["movieDM", "movieTP"], required=True)
    parser.add_argument("--data", type=Path, required=True, help="Feature folder (see README)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true", help="Check the cohort and data on CPU, then exit")
    return parser.parse_args(argv)


class EMA:
    def __init__(self, model):
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            self.shadow[k].lerp_(v, 1 - EMA_DECAY)


def loader(dataset, shuffle):
    return torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=shuffle, drop_last=shuffle,
        num_workers=NUM_WORKERS, persistent_workers=True, pin_memory=True, prefetch_factor=4,
    )


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True).float() for k, v in batch.items()}


@torch.no_grad()
def validate(model, data, loss_fn, device):
    model.eval()
    total, count = 0.0, 0
    for batch in data:
        batch = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = loss_fn(model, batch)
        total += loss.item() * len(batch["target"])
        count += len(batch["target"])
    model.train()
    return total / count


def main(argv=None):
    args = parse_args(argv)
    train = MovieWindows(args.data, args.task, "train", TRAIN_STRIDE)
    val = MovieWindows(args.data, args.task, "val", 120)
    for name, dataset in (("train", train), ("val", val)):
        dataset.check()
        print(f"{name}: {len(dataset.subjects)} subjects, {len(dataset)} windows", flush=True)
    if args.check:
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    model = FMRIRegressor().to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = len(train) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS * steps_per_epoch)
    ema = EMA(model)
    loss_fn = FMRIRegressionLoss()
    config = dict(task=args.task, seed=args.seed, data=str(args.data))

    start_epoch = 0
    checkpoints = sorted(args.output.glob("model_epoch_*.pth"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    if checkpoints:
        state = torch.load(checkpoints[-1], map_location=device, weights_only=False)
        if (state["args"]["task"], state["args"]["seed"]) != (args.task, args.seed):
            raise ValueError(f"{args.output} holds a run with a different task or seed")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        ema.shadow = {k: v.to(device) for k, v in state["ema_state_dict"].items()}
        start_epoch = state["epoch"]
        print(f"Resuming after epoch {start_epoch} from {checkpoints[-1]}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)

    train_data, val_data = loader(train, shuffle=True), loader(val, shuffle=False)
    for epoch in range(start_epoch, EPOCHS):
        total, count = 0.0, 0
        progress = tqdm.tqdm(train_data, desc=f"Epoch {epoch + 1}/{EPOCHS}")
        for batch in progress:
            batch = to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, logs = loss_fn(model, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            ema.update(model)
            scheduler.step()
            if math.isfinite(loss.item()):
                total, count = total + loss.item() * BATCH_SIZE, count + BATCH_SIZE
            progress.set_postfix(loss=loss.item(), **{k: v.item() for k, v in logs.items()})
        path = args.output / f"model_epoch_{epoch + 1}.pth"
        torch.save(dict(model_state_dict=model.state_dict(), ema_state_dict=ema.shadow,
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        epoch=epoch + 1, args=config), path)
        val_loss = validate(model, val_data, loss_fn, device)
        print(json.dumps(dict(epoch=epoch + 1, train_loss=total / max(count, 1), val_loss=val_loss,
                              checkpoint=str(path))), flush=True)


if __name__ == "__main__":
    main()
