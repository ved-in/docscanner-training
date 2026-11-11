"""Train the segmentation or rectification model using its JSON settings."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import Doc3D
from loss import rec_loss, seg_loss
from model import Rec, U2NetP


ROOT = Path(__file__).resolve().parent


def make_loaders(cfg, mode):
    data = cfg["data"]
    root = Path(data["root"])
    if not root.is_absolute():
        root = ROOT / root

    train_set = Doc3D(root, mode, "train", augment=True, val=data["val"], seed=data["seed"])
    val_set = Doc3D(root, mode, "val", augment=False, val=data["val"], seed=data["seed"])
    batch_size = cfg["train"]["batch_size"]
    workers = data["workers"]
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=workers)
    return train_loader, val_loader


def make_output(cfg):
    out = Path(cfg["train"]["out"])
    if not out.is_absolute():
        out = ROOT / out
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose a new train.out to keep previous run files")
    out.mkdir(parents=True, exist_ok=True)
    return out


@torch.no_grad()
def validate_seg(model, loader, device, threshold):
    model.eval()
    intersection = union = 0
    for batch in loader:
        image = batch["I"].to(device)
        target = batch["M"].to(device) > 0.5
        prediction = model(image)[0] > threshold
        intersection += (prediction & target).sum().item()
        union += (prediction | target).sum().item()
    return intersection / union


def train_seg(cfg):
    settings = cfg["train"]
    device = torch.device(settings["device"])
    train_loader, val_loader = make_loaders(cfg, "seg")
    model = U2NetP(cfg["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=settings["decay_epoch"], gamma=0.1)
    out = make_output(cfg)
    best_iou = -1

    with (out / "train.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "loss", "val_iou", "lr"])
        for epoch in range(settings["epochs"]):
            model.train()
            lr = optimizer.param_groups[0]["lr"]
            loss_sum = 0
            batches = 0
            for batch in train_loader:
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

            val_iou = validate_seg(model, val_loader, device, cfg["model"]["tau"])
            scheduler.step()
            mean_loss = loss_sum / batches
            print(f"epoch {epoch + 1}/{settings['epochs']} loss {mean_loss:.4f} val IoU {val_iou:.4f}")
            log.writerow([epoch + 1, mean_loss, val_iou, lr])
            f.flush()
            if val_iou > best_iou:
                best_iou = val_iou
                torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val_iou": val_iou}, out / "best.pth")


@torch.no_grad()
def validate_rec(model, loader, device, lam, alpha):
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


def train_rec(cfg):
    settings = cfg["train"]
    device = torch.device(settings["device"])
    train_loader, val_loader = make_loaders(cfg, "rec")
    model = Rec(cfg["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        settings["lr"],
        total_steps=settings["iters"],
        pct_start=settings["warmup"] / settings["iters"],
        cycle_momentum=False,
        anneal_strategy="linear",
    )
    out = make_output(cfg)
    best_loss = float("inf")
    step = 0
    window = np.zeros(3)

    with (out / "train.csv").open("w", newline="") as f:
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

                if step % settings["val_every"] == 0 or step == settings["iters"]:
                    val_loss, val_l1, val_line = validate_rec(
                        model, val_loader, device, settings["lam"], settings["alpha"]
                    )
                    print(f"  validation: loss {val_loss:.3f}, L1 {val_l1:.3f}, line {val_line:.3f}")
                    if val_loss < best_loss:
                        best_loss = val_loss
                        torch.save({"model": model.state_dict(), "step": step, "val_loss": val_loss}, out / "best.pth")
                if step == settings["iters"]:
                    break


def check_batch(cfg, mode):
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
    args = parser.parse_args()
    mode = args.mode
    with (ROOT / f"{mode}.json").open() as f:
        cfg = json.load(f)

    seed = cfg["data"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if args.check:
        check_batch(cfg, mode)
    elif mode == "seg":
        train_seg(cfg)
    else:
        train_rec(cfg)


if __name__ == "__main__":
    main()
