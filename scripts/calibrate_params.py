from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import DistortionDataset
from model import DistortionRegressor, denormalize_params, get_image_transform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit affine calibration for predicted distortion params")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "best.pt"))
    parser.add_argument("--output", default=str(ROOT / "checkpoints" / "param_calibration.npz"))
    parser.add_argument("--split", choices=["val", "test", "train"], default="val")
    parser.add_argument("--max-samples", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def build_device(name: str | None) -> str:
    if name:
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_config() -> dict:
    return {
        "backbone": "resnet18",
        "norm_mode": "scale",
        "dropout": 0.3,
        "hidden_dim": 256,
        "multi_head": False,
        "bounded_output": True,
        "img_size": 512,
    }


def make_model(config: dict) -> DistortionRegressor:
    return DistortionRegressor(
        pretrained=False,
        dropout=float(config.get("dropout", 0.3)),
        hidden_dim=int(config.get("hidden_dim", 256)),
        freeze_backbone=False,
        backbone_name=config.get("backbone", "resnet18"),
        multi_head=bool(config.get("multi_head", False)),
        bounded_output=bool(config.get("bounded_output", True)),
    )


def fit_affine(pred: np.ndarray, true: np.ndarray, ridge: float):
    x = np.concatenate([pred, np.ones((len(pred), 1), dtype=pred.dtype)], axis=1)
    eye = np.eye(x.shape[1], dtype=pred.dtype)
    eye[-1, -1] = 0.0
    coef = np.linalg.solve(x.T @ x + ridge * eye, x.T @ true)
    return coef[:-1], coef[-1]


def main() -> None:
    args = parse_args()
    device = build_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    config = default_config() | ckpt.get("config", {})
    img_size = int(config.get("img_size", 512))
    norm_mode = config.get("norm_mode", "scale")

    transform = get_image_transform(img_size, augment=False)
    ds = DistortionDataset(args.data_dir, split=args.split, transform=transform)
    if args.max_samples and args.max_samples < len(ds):
        ds.clean_paths = ds.clean_paths[:args.max_samples]
        ds.dist_paths = ds.dist_paths[:args.max_samples]
        ds.params = ds.params[:args.max_samples]

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=(device == "cuda"))
    model = make_model(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    pred_all = []
    true_all = []
    with torch.no_grad():
        for dist_imgs, _, params in tqdm(loader, desc=f"calibrate:{args.split}", leave=False):
            dist_imgs = dist_imgs.to(device)
            pred_norm = model(dist_imgs)
            pred_phys = denormalize_params(pred_norm, norm_mode).cpu().numpy()
            pred_all.append(pred_phys)
            true_all.append(params.numpy())

    pred = np.concatenate(pred_all, axis=0).astype(np.float64)
    true = np.concatenate(true_all, axis=0).astype(np.float64)
    w, b = fit_affine(pred, true, args.ridge)
    calibrated = pred @ w + b

    before = np.abs(pred - true)
    after = np.abs(calibrated - true)
    print("Calibration fitted")
    print("Before MAE:", np.round(before.mean(axis=0), 5).tolist())
    print("After  MAE:", np.round(after.mean(axis=0), 5).tolist())
    print("Before tilt MAE:", round(float(before[:, 5:7].mean()), 4))
    print("After  tilt MAE:", round(float(after[:, 5:7].mean()), 4))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, w=w, b=b, config=config, split=args.split, ridge=args.ridge)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
