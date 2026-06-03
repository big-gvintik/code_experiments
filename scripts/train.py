from __future__ import annotations

import argparse
import csv
import ssl
import sys
import time
from pathlib import Path

ssl._create_default_https_context = ssl._create_unverified_context

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import DistortionDataset
from model import (
    DistortionLoss,
    DistortionRegressor,
    count_parameters,
    get_image_transform,
    normalize_params,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train distortion-parameter regressor")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints"))
    parser.add_argument("--log-path", default=str(ROOT / "results" / "train_log.csv"))
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--unfreeze-at", type=int, default=3)
    parser.add_argument("--early-stop", type=int, default=12)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--backbone",
        choices=["resnet18", "resnet34", "mobilenet_v3_small", "efficientnet_b0"],
        default="resnet18",
    )
    parser.add_argument("--norm-mode", choices=["scale", "standard"], default="scale")
    parser.add_argument("--loss", choices=["mse", "smooth_l1"], default="mse")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--multi-head", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Initialize backbone from scratch instead of torchvision pretrained weights.")
    parser.add_argument("--bounded-output", action="store_true",
                        help="Use tanh output. Usually off for standard normalization.")
    parser.set_defaults(bounded_output=True)
    parser.add_argument("--unbounded-output", dest="bounded_output", action="store_false",
                        help="Disable tanh output, useful for standard normalization experiments.")
    parser.add_argument("--no-freeze", action="store_true")
    parser.add_argument("--max-train", type=int, default=0,
                        help="Limit train samples for quick experiments; 0 means all.")
    parser.add_argument("--max-val", type=int, default=0,
                        help="Limit val samples for quick experiments; 0 means all.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def maybe_subset(dataset, max_items: int):
    if max_items and max_items > 0 and max_items < len(dataset):
        return Subset(dataset, list(range(max_items)))
    return dataset


def checkpoint_config(args: argparse.Namespace) -> dict:
    return {
        "backbone": args.backbone,
        "norm_mode": args.norm_mode,
        "loss": args.loss,
        "dropout": args.dropout,
        "hidden_dim": args.hidden_dim,
        "multi_head": bool(args.multi_head),
        "pretrained": not bool(args.no_pretrained),
        "bounded_output": bool(args.bounded_output),
        "img_size": args.img_size,
    }


def make_model(config: dict, pretrained: bool, freeze_backbone: bool) -> DistortionRegressor:
    return DistortionRegressor(
        pretrained=pretrained,
        dropout=float(config.get("dropout", 0.2)),
        hidden_dim=int(config.get("hidden_dim", 384)),
        freeze_backbone=freeze_backbone,
        backbone_name=config.get("backbone", "resnet18"),
        multi_head=bool(config.get("multi_head", False)),
        bounded_output=bool(config.get("bounded_output", False)),
    )


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = build_device(args.device)
    print(f"Device: {device}")

    train_tfm = get_image_transform(args.img_size, augment=True)
    val_tfm = get_image_transform(args.img_size, augment=False)
    train_ds = DistortionDataset(args.data_dir, split="train", transform=train_tfm)
    val_ds = DistortionDataset(args.data_dir, split="val", transform=val_tfm)
    train_ds = maybe_subset(train_ds, args.max_train)
    val_ds = maybe_subset(val_ds, args.max_val)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    config = checkpoint_config(args)
    model = make_model(config, pretrained=not args.no_pretrained, freeze_backbone=not args.no_freeze).to(device)
    print(f"Config: {config}")
    print(f"Params: {count_parameters(model)}")

    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        config = ckpt.get("config", config)
        model = make_model(config, pretrained=False, freeze_backbone=False).to(device)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"Resumed from {args.resume}, epoch {start_epoch - 1}")

    criterion = DistortionLoss(args.loss).to(device)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=4, factor=0.5, min_lr=1e-6
    )

    log_path = Path(args.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    write_header = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        if write_header:
            writer.writerow(["epoch", "train_loss", "val_loss", "lr", "elapsed_s"])

        best_val = float("inf")
        no_improve = 0
        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.time()
            if epoch == args.unfreeze_at:
                model.unfreeze_backbone()
                optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr / 10, weight_decay=1e-4)
                print(f"[epoch {epoch}] backbone unfrozen, lr={args.lr / 10:.2e}")

            train_loss = run_epoch(
                model, train_loader, criterion, optimizer, device, args.norm_mode, training=True
            )
            val_loss = run_epoch(
                model, val_loader, criterion, None, device, args.norm_mode, training=False
            )
            scheduler.step(val_loss)

            elapsed = time.time() - t0
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch:3d}/{args.epochs} "
                f"train={train_loss:.5f} val={val_loss:.5f} lr={lr:.2e} {elapsed:.1f}s"
            )
            writer.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{lr:.2e}", f"{elapsed:.1f}"])
            log_file.flush()

            if val_loss < best_val:
                best_val = val_loss
                no_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "val_loss": val_loss,
                        "config": config,
                    },
                    ckpt_dir / "best.pt",
                )
                print(f"  saved best.pt (val={best_val:.5f})")
            else:
                no_improve += 1
                if no_improve >= args.early_stop:
                    print(f"Early stopping at epoch {epoch}.")
                    break

    print(f"Done. Best val={best_val:.5f}")
    print(f"Checkpoint: {ckpt_dir / 'best.pt'}")
    print(f"Log: {log_path}")


def run_epoch(model, loader, criterion, optimizer, device, norm_mode: str, training: bool) -> float:
    model.train(training)
    total = 0.0
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for dist_imgs, _, params in tqdm(loader, leave=False, desc="train" if training else "val"):
            dist_imgs = dist_imgs.to(device)
            target = normalize_params(params.to(device), norm_mode)
            pred = model(dist_imgs)
            loss = criterion(pred, target)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(dist_imgs)
    return total / len(loader.dataset)


if __name__ == "__main__":
    main()
