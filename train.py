"""
Train one of the two DocScanner modules independently on Doc3D (paper Sec. 4.3).

    python train.py seg
    python train.py rec

Each command reads its settings from seg.json or rec.json. Seg uses BCE, Adam at
1e-4, batch size 32, and 45 epochs with a 10x learning-rate drop after epoch 30.
Rec uses AdamW, batch size 12, peak learning rate 1e-4, lambda=0.85, and alpha=0.5.
The paper runs Rec for 560,000 steps with 27,000 warm-up steps; this local config
uses 2,000 steps and 50 warm-up steps. Weight decay, gradient clipping, and the
linear OneCycle tail are local choices informed by RAFT; the released repository
does not include a trainer.

Add --check to run one update at the configured batch size, or --resume to continue
from last.pth or best.pth in the configured output directory. Rec validation selects
the best checkpoint using the full weighted loss over all flow predictions.
"""

import argparse
import csv
import json
import random
import signal
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import Doc3D
from loss import rec_loss, seg_loss
from model import Rec, U2NetP


ROOT = Path(__file__).resolve().parent
stop_requested = False


def ignore_sigint_in_worker(_):
    # Ctrl+C reaches the whole process group; let the trainer finish and save.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def make_loaders(cfg, mode):
    """Build the seeded train/validation split; only the training set is augmented."""
    data = cfg["data"]
    root = Path(data["root"])
    if not root.is_absolute():
        root = ROOT / root

    train_set = Doc3D(root, mode, "train", augment=True, val=data["val"], seed=data["seed"])
    val_set = Doc3D(root, mode, "val", augment=False, val=data["val"], seed=data["seed"])
    batch_size = cfg["train"]["batch_size"]
    workers = data["workers"]
    generator = torch.Generator().manual_seed(data["seed"]) if mode == "seg" else None
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=workers,
        worker_init_fn=ignore_sigint_in_worker, generator=generator,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=workers,
        worker_init_fn=ignore_sigint_in_worker,
    )
    return train_loader, val_loader


def make_output(cfg, resume=False):
    out = Path(cfg["train"]["out"])
    if not out.is_absolute():
        out = ROOT / out
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError(f"{out} is not empty; choose a new train.out to keep previous run files")
    out.mkdir(parents=True, exist_ok=True)
    return out


def training_log_path(out, resume):
    """Use a new CSV for each resumed segment so existing rows are preserved."""
    if not resume:
        return out / "train.csv"
    path = out / "train_resume.csv"
    suffix = 2
    while path.exists():
        path = out / f"train_resume_{suffix}.csv"
        suffix += 1
    return path


def save_checkpoint(path, state):
    """Write a temporary sibling first, then replace the named checkpoint."""
    temp_path = path.with_suffix(".tmp")
    torch.save(state, temp_path)
    temp_path.replace(path)


def checkpoint_state(model, optimizer, scheduler, **progress):
    """Save the model and optimizer/scheduler state together with the progress fields."""
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        **progress,
    }


def load_resume(out, mode, model, optimizer, scheduler, total_steps):
    """Load last.pth, falling back to best.pth, and restore the run's progress.

    New checkpoints restore optimizer and scheduler state. Older inference
    checkpoints contain only model weights, so the scheduler is advanced to the
    saved step and the optimizer starts with fresh moments. Seg checkpoints with
    a nonzero batch field resume within that epoch; older ones are treated as epoch-boundary checkpoints
    because their batch progress is unavailable.
    """
    path = out / "last.pth"
    if not path.is_file():
        path = out / "best.pth"
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint to resume in {out}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    progress_key = "step" if mode == "rec" else "epoch"
    progress = checkpoint.get(progress_key, 0)
    if progress > total_steps:
        raise ValueError(f"checkpoint {progress_key} {progress} exceeds configured total {total_steps}")

    if "optimizer" in checkpoint and "scheduler" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
    else:
        # Legacy best checkpoints lack optimizer state, so reset moments and advance the
        # schedule to this progress. Keep Rec's scheduler on its last usable step if complete.
        schedule_steps = min(progress, total_steps - 1) if mode == "rec" else progress
        for _ in range(schedule_steps):
            optimizer.step()
            scheduler.step()
        print(f"{path.name} has no optimizer state; restarting optimizer at {progress_key} {progress}")

    print(f"resumed from {path} at {progress_key} {progress}")
    return checkpoint, progress


@torch.no_grad()
def validate_seg(model, loader, device, threshold):
    """Compute dataset-wide pixel IoU for the fused mask output."""
    model.eval()
    intersection = union = 0
    for batch in loader:
        image = batch["I"].to(device)
        target = batch["M"].to(device) > 0.5
        prediction = model(image)[0] > threshold
        intersection += (prediction & target).sum().item()
        union += (prediction | target).sum().item()
    return intersection / union


def train_seg(cfg, resume=False):
    settings = cfg["train"]
    device = torch.device(settings["device"])
    train_loader, val_loader = make_loaders(cfg, "seg")
    model = U2NetP(cfg["model"]).to(device)
    # Paper Sec. 4.3 gives Adam and the 10x decay after epoch 30. Betas and
    # epsilon are left at PyTorch's defaults; the paper does not state them.
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=settings["decay_epoch"], gamma=0.1)
    out = make_output(cfg, resume)
    best_iou = -1
    start_epoch = 0
    start_batch = 0
    resume_loss = 0.0
    resume_batches = 0
    resume_epoch_seed = None
    if resume:
        checkpoint, start_epoch = load_resume(
            out, "seg", model, optimizer, scheduler, settings["epochs"]
        )
        best_iou = checkpoint.get("best_iou", checkpoint.get("val_iou", -1))
        start_batch = checkpoint.get("batch", 0)
        if start_batch < 0 or start_batch > len(train_loader):
            raise ValueError(f"checkpoint batch {start_batch} is outside this epoch")
        if start_batch:
            if checkpoint.get("batch_size", settings["batch_size"]) != settings["batch_size"]:
                raise ValueError("cannot resume an interrupted epoch with a different batch size")
            if checkpoint.get("train_size", len(train_loader.dataset)) != len(train_loader.dataset):
                raise ValueError("cannot resume an interrupted epoch with a different training set")
            resume_loss = checkpoint.get("epoch_loss", 0.0)
            resume_batches = checkpoint.get("epoch_batches", start_batch)
            resume_epoch_seed = checkpoint.get("epoch_seed", cfg["data"]["seed"] + start_epoch)
            print(f"resuming epoch {start_epoch + 1} at batch {start_batch + 1}/{len(train_loader)}")
        elif "batch" not in checkpoint and start_epoch:
            print("checkpoint has no batch position; treating its saved epoch as complete")
        if start_epoch == settings["epochs"] and start_batch == 0:
            print("Seg training is already complete")
            return
    else:
        save_checkpoint(out / "last.pth", checkpoint_state(
            model, optimizer, scheduler, epoch=0, batch=0,
            batch_size=settings["batch_size"], train_size=len(train_loader.dataset),
            best_iou=best_iou,
        ))

    log_path = training_log_path(out, resume)
    print(f"training log: {log_path}")
    with log_path.open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "loss", "val_iou", "lr"])
        for epoch in range(start_epoch, settings["epochs"]):
            epoch_seed = (
                resume_epoch_seed
                if epoch == start_epoch and resume_epoch_seed is not None
                else cfg["data"]["seed"] + epoch
            )
            train_loader.generator.manual_seed(epoch_seed)
            model.train()
            lr = optimizer.param_groups[0]["lr"]
            skip_batches = start_batch if epoch == start_epoch else 0
            loss_sum = resume_loss if epoch == start_epoch else 0.0
            batches = resume_batches if epoch == start_epoch else 0
            for batch_index, batch in enumerate(train_loader):
                # `batch` in checkpoints is the number of batches already completed.
                if batch_index < skip_batches:
                    continue
                image = batch["I"].to(device)
                mask = batch["M"].to(device)
                loss = seg_loss(model(image), mask)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item()
                batches += 1
                if settings["print_every"] and batches % settings["print_every"] == 0:
                    print(f"epoch {epoch + 1} batch {batches}: loss {loss.item():.4f}")
                if stop_requested:
                    break

            if stop_requested:
                next_batch = batch_index + 1
                val_iou = validate_seg(model, val_loader, device, cfg["model"]["tau"])
                is_best = val_iou > best_iou
                if is_best:
                    best_iou = val_iou
                state = checkpoint_state(
                    model, optimizer, scheduler,
                    epoch=epoch, batch=next_batch, batch_size=settings["batch_size"],
                    train_size=len(train_loader.dataset), epoch_seed=epoch_seed,
                    epoch_loss=loss_sum, epoch_batches=batches,
                    val_iou=val_iou, best_iou=best_iou,
                )
                if is_best:
                    save_checkpoint(out / "best.pth", state)
                save_checkpoint(out / "last.pth", state)
                print(
                    f"stopped at epoch {epoch + 1}, batch {next_batch}/{len(train_loader)}; "
                    f"partial loss {loss_sum / batches:.4f}, val IoU {val_iou:.4f}; "
                    f"checkpoint saved to {out}"
                )
                break

            val_iou = validate_seg(model, val_loader, device, cfg["model"]["tau"])
            scheduler.step()
            mean_loss = loss_sum / batches
            print(f"epoch {epoch + 1}/{settings['epochs']} loss {mean_loss:.4f} val IoU {val_iou:.4f}")
            log.writerow([epoch + 1, mean_loss, val_iou, lr])
            f.flush()
            is_best = val_iou > best_iou
            if is_best:
                best_iou = val_iou
            state = checkpoint_state(
                model, optimizer, scheduler,
                epoch=epoch + 1, batch=0, batch_size=settings["batch_size"],
                train_size=len(train_loader.dataset),
                val_iou=val_iou, best_iou=best_iou,
            )
            if is_best:
                save_checkpoint(out / "best.pth", state)
            save_checkpoint(out / "last.pth", state)
            if stop_requested:
                print(f"stopped after epoch {epoch + 1}; checkpoint saved to {out}")
                break
            start_batch = 0
            resume_loss = 0.0
            resume_batches = 0
            resume_epoch_seed = None


@torch.no_grad()
def validate_rec(model, loader, device, lam, alpha):
    """Average the full weighted Rec objective and final-flow metrics by sample count."""
    model.eval()
    loss_sum = l1_sum = line_sum = count = 0
    for batch in loader:
        image = batch["I"].to(device)
        bm = batch["bm"].to(device)
        g = batch["g"].to(device)
        loss, metrics = rec_loss(model(image), bm, g, lam, alpha)
        n = image.shape[0]
        loss_sum += loss.item() * n
        l1_sum += metrics["l1"] * n
        line_sum += metrics["line"] * n
        count += n
    model.train()
    return loss_sum / count, l1_sum / count, line_sum / count


def train_rec(cfg, resume=False):
    settings = cfg["train"]
    device = torch.device(settings["device"])
    train_loader, val_loader = make_loaders(cfg, "rec")
    model = Rec(cfg["model"]).to(device)
    # Paper Sec. 4.3 gives AdamW, warm-up, lambda, and alpha. Weight decay, gradient
    # clipping, and the linear OneCycle tail are our local choices, informed by RAFT;
    # the released repository does not include a trainer. Betas and epsilon use the
    # installed PyTorch version's AdamW defaults.
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    # OneCycleLR defaults div_factor=25 and final_div_factor=10000. With these settings
    # that starts at peak_lr/25 and finishes at peak_lr/250000; warmup/iters sets pct_start.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        settings["lr"],
        total_steps=settings["iters"],
        pct_start=settings["warmup"] / settings["iters"],
        cycle_momentum=False,
        anneal_strategy="linear",
    )
    out = make_output(cfg, resume)
    best_loss = float("inf")
    step = 0
    window = np.zeros(3)
    if resume:
        checkpoint, step = load_resume(out, "rec", model, optimizer, scheduler, settings["iters"])
        best_loss = checkpoint.get("best_loss", checkpoint.get("val_loss", float("inf")))
        if step == settings["iters"]:
            print("Rec training is already complete")
            return
    else:
        save_checkpoint(out / "last.pth", checkpoint_state(
            model, optimizer, scheduler, step=0, best_loss=best_loss
        ))

    log_path = training_log_path(out, resume)
    print(f"training log: {log_path}")
    with log_path.open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "loss", "l1", "line", "lr"])
        while step < settings["iters"]:
            for batch in train_loader:
                image = batch["I"].to(device)
                bm = batch["bm"].to(device)
                g = batch["g"].to(device)
                loss, metrics = rec_loss(model(image), bm, g, settings["lam"], settings["alpha"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip_grad"])
                lr = optimizer.param_groups[0]["lr"]
                optimizer.step()
                step += 1
                if step < settings["iters"]:
                    scheduler.step()
                window += (loss.item(), metrics["l1"], metrics["line"])

                if step % settings["log_every"] == 0 or step == settings["iters"]:
                    values = window / min(settings["log_every"], step % settings["log_every"] or settings["log_every"])
                    print(f"step {step}: loss {values[0]:.3f}, L1 {values[1]:.3f}, line {values[2]:.3f}, lr {lr:.2e}")
                    log.writerow([step, *values, lr])
                    f.flush()
                    window[:] = 0

                if step % settings["val_every"] == 0 or step == settings["iters"] or stop_requested:
                    val_loss, val_l1, val_line = validate_rec(
                        model, val_loader, device, settings["lam"], settings["alpha"]
                    )
                    print(f"  validation: loss {val_loss:.3f}, L1 {val_l1:.3f}, line {val_line:.3f}")
                    is_best = val_loss < best_loss
                    if is_best:
                        best_loss = val_loss
                    state = checkpoint_state(
                        model, optimizer, scheduler,
                        step=step, val_loss=val_loss, best_loss=best_loss,
                    )
                    if is_best:
                        save_checkpoint(out / "best.pth", state)
                    save_checkpoint(out / "last.pth", state)
                if stop_requested:
                    print(f"stopped at step {step}; checkpoint saved to {out}")
                    break
                if step == settings["iters"]:
                    break
            if stop_requested:
                break


def check_batch(cfg, mode):
    """Run one configured-batch optimizer update without writing a run or checkpoint."""
    settings = cfg["train"]
    device = torch.device(settings["device"])
    train_loader, _ = make_loaders(cfg, mode)
    model = U2NetP(cfg["model"]) if mode == "seg" else Rec(cfg["model"])
    model = model.to(device)

    if mode == "seg":
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
        )

    batch = next(iter(train_loader))
    image = batch["I"].to(device)
    if mode == "seg":
        loss = seg_loss(model(image), batch["M"].to(device))
    else:
        loss, _ = rec_loss(
            model(image), batch["bm"].to(device), batch["g"].to(device),
            settings["lam"], settings["alpha"],
        )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if mode == "rec":
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip_grad"])
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"{mode} batch check passed on {device}: batch size {image.shape[0]}, loss {loss.item():.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("seg", "rec"))
    parser.add_argument("--check", action="store_true", help="run one update at the configured batch size")
    parser.add_argument("--resume", action="store_true", help="resume from last.pth or best.pth in train.out")
    args = parser.parse_args()
    mode = args.mode
    with (ROOT / f"{mode}.json").open() as f:
        cfg = json.load(f)

    seed = cfg["data"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if args.check and args.resume:
        parser.error("--check and --resume cannot be used together")
    if args.check:
        check_batch(cfg, mode)
    else:
        global stop_requested
        stop_requested = False
        old_handler = signal.getsignal(signal.SIGINT)

        def on_sigint(*_):
            global stop_requested
            stop_requested = True
            print("\ninterrupt received: finishing the current update, then validating and saving")

        signal.signal(signal.SIGINT, on_sigint)
        try:
            if mode == "seg":
                train_seg(cfg, args.resume)
            else:
                train_rec(cfg, args.resume)
        finally:
            signal.signal(signal.SIGINT, old_handler)


if __name__ == "__main__":
    main()
