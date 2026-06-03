from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
import torch

from distortion import DistortionParams, build_camera_matrix, correct_distortion
from evaluate import compute_image_metrics, compute_param_metrics, summarize_metrics
from model import DistortionRegressor, denormalize_params, get_image_transform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate distortion correction")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "best.pt"))
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--n-test", type=int, default=100)
    parser.add_argument("--device", default=None)
    parser.add_argument("--calibration", default=None,
                        help="Optional .npz affine calibration for predicted physical params.")
    parser.add_argument("--clip-params", action="store_true",
                        help="Clip predicted physical params to training-data ranges.")
    return parser.parse_args()


def load_test_data(data_dir: Path, n: int):
    params = np.load(data_dir / "params.npy")
    clean_paths = sorted((data_dir / "raw").glob("*.jpg"))
    dist_paths = sorted((data_dir / "distorted").glob("*.jpg"))
    indices = list(range(len(clean_paths)))
    random.Random(42).shuffle(indices)
    test_idx = indices[: int(len(indices) * 0.1)][:n]
    clean_imgs = [cv2.imread(str(clean_paths[i])) for i in test_idx]
    dist_imgs = [cv2.imread(str(dist_paths[i])) for i in test_idx]
    return clean_imgs, dist_imgs, params[test_idx]


def build_device(name: str | None) -> str:
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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


def eval_oracle(dist_imgs, clean_imgs, params_arr):
    metrics = []
    corrected = []
    for dist, clean, param_arr in zip(dist_imgs, clean_imgs, params_arr):
        h, w = dist.shape[:2]
        params = DistortionParams.from_array(param_arr)
        k = build_camera_matrix(h, w)
        t0 = time.perf_counter()
        corrected_img = correct_distortion(dist, params, k)
        elapsed = time.perf_counter() - t0
        metrics.append(compute_image_metrics(corrected_img, clean, elapsed))
        corrected.append(corrected_img)
    return metrics, corrected


def load_calibration(path: str | None):
    if not path:
        return None
    data = np.load(path)
    return {"w": data["w"], "b": data["b"]}


def apply_calibration(pred_phys: np.ndarray, calibration):
    if calibration is None:
        return pred_phys
    return pred_phys @ calibration["w"] + calibration["b"]


PARAM_MIN = np.array([-0.60, -0.15, -0.075, -0.05, -0.05, -15.0, -15.0], dtype=np.float32)
PARAM_MAX = np.array([0.30, 0.075, 0.0375, 0.05, 0.05, 15.0, 15.0], dtype=np.float32)


def maybe_clip_params(pred_phys: np.ndarray, enabled: bool):
    if not enabled:
        return pred_phys
    return np.clip(pred_phys, PARAM_MIN, PARAM_MAX)


def eval_dl(model, dist_imgs, clean_imgs, params_arr, device: str, img_size: int,
            norm_mode: str, calibration=None, clip_params: bool = False):
    transform = get_image_transform(img_size, augment=False)
    dev = torch.device(device)
    model.eval()

    img_metrics = []
    param_metrics = []
    corrected = []
    with torch.no_grad():
        for dist, clean, true_param in zip(dist_imgs, clean_imgs, params_arr):
            h, w = dist.shape[:2]
            k = build_camera_matrix(h, w)
            rgb = cv2.cvtColor(dist, cv2.COLOR_BGR2RGB)
            tensor = transform(rgb).unsqueeze(0).to(dev)

            t0 = time.perf_counter()
            pred_norm = model(tensor)
            pred_phys = denormalize_params(pred_norm, norm_mode).squeeze(0).cpu().numpy()
            pred_phys = apply_calibration(pred_phys, calibration)
            pred_phys = maybe_clip_params(pred_phys, clip_params)
            pred_params = DistortionParams.from_array(pred_phys)
            corrected_img = correct_distortion(dist, pred_params, k)
            elapsed = time.perf_counter() - t0

            img_metrics.append(compute_image_metrics(corrected_img, clean, elapsed))
            param_metrics.append(compute_param_metrics(pred_phys, true_param))
            corrected.append(corrected_img)
    return img_metrics, param_metrics, corrected


def print_param_accuracy(param_metrics) -> None:
    mae_k = np.mean([m.mae_k for m in param_metrics])
    mae_p = np.mean([m.mae_p for m in param_metrics])
    mae_tilt = np.mean([m.mae_tilt for m in param_metrics])
    epe = np.mean([m.epe for m in param_metrics])
    print("\nParameter accuracy (DL):")
    print(f"  MAE k:     {mae_k:.5f}")
    print(f"  MAE p:     {mae_p:.5f}")
    print(f"  MAE tilt:  {mae_tilt:.3f} deg")
    print(f"  EPE:       {epe:.5f}")


def save_csv(summaries: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    print(f"\nSaved: {path}")


def main() -> None:
    args = parse_args()
    device = build_device(args.device)
    print(f"Device: {device}")

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    clean_imgs, dist_imgs, params_arr = load_test_data(data_dir, args.n_test)
    print(f"Loaded test samples: {len(clean_imgs)}")

    raw_metrics = [compute_image_metrics(dist, clean) for dist, clean in zip(dist_imgs, clean_imgs)]
    raw_summary = summarize_metrics(raw_metrics, "No correction")

    oracle_metrics, _ = eval_oracle(dist_imgs, clean_imgs, params_arr)
    oracle_summary = summarize_metrics(oracle_metrics, "Classical Oracle")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"[WARN] checkpoint not found: {ckpt_path}")
        summaries = [raw_summary, oracle_summary]
    else:
        ckpt = torch.load(ckpt_path, map_location=device)
        config = default_config() | ckpt.get("config", {})
        img_size = args.img_size or int(config.get("img_size", 512))
        norm_mode = config.get("norm_mode", "scale")
        calibration = load_calibration(args.calibration)
        model = make_model(config).to(device)
        model.load_state_dict(ckpt["model_state"])
        dl_metrics, param_metrics, _ = eval_dl(
            model, dist_imgs, clean_imgs, params_arr, device, img_size, norm_mode,
            calibration=calibration, clip_params=args.clip_params
        )
        label = f"DL ({config.get('backbone', 'resnet18')})"
        if config.get("multi_head", False):
            label += " multi-head"
        if calibration is not None:
            label += " calibrated"
        if args.clip_params:
            label += " clipped"
        dl_summary = summarize_metrics(dl_metrics, label)
        print_param_accuracy(param_metrics)
        print(f"\nCheckpoint config: {config}")
        summaries = [raw_summary, oracle_summary, dl_summary]

    print("\n" + "=" * 72)
    print(f"{'Method':<28} {'PSNR':>9} {'SSIM':>9} {'MAE':>9} {'t, ms':>9}")
    print("-" * 72)
    for row in summaries:
        print(
            f"{row['method']:<28} "
            f"{row['PSNR_mean']:>9.3f} "
            f"{row['SSIM_mean']:>9.4f} "
            f"{row['MAE_mean']:>9.3f} "
            f"{row['time_ms_mean']:>9.2f}"
        )
    print("=" * 72)

    results_dir.mkdir(parents=True, exist_ok=True)
    save_csv(summaries, results_dir / "evaluation.csv")


if __name__ == "__main__":
    main()
