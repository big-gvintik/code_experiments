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
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from distortion import DistortionParams, _tilt_homography, build_camera_matrix, correct_distortion
from model import DistortionRegressor, denormalize_params, get_image_transform


def load_test_data(data_dir: Path, n: int):
    params = np.load(data_dir / "params.npy")
    clean_paths = sorted((data_dir / "raw").glob("*.jpg"))
    dist_paths = sorted((data_dir / "distorted").glob("*.jpg"))
    indices = list(range(len(clean_paths)))
    random.Random(42).shuffle(indices)
    test_idx = indices[: int(len(indices) * 0.1)][:n]
    clean = [cv2.imread(str(clean_paths[i])) for i in test_idx]
    dist = [cv2.imread(str(dist_paths[i])) for i in test_idx]
    return clean, dist, params[test_idx]


def center_crop_pair(a: np.ndarray, b: np.ndarray, ratio: float):
    if ratio >= 0.999:
        return a, b
    h, w = a.shape[:2]
    ch, cw = int(h * ratio), int(w * ratio)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return a[y0:y0 + ch, x0:x0 + cw], b[y0:y0 + ch, x0:x0 + cw]


def resize_for_metric(a: np.ndarray, b: np.ndarray, max_side: int):
    if max(a.shape[:2]) <= max_side:
        return a, b
    h, w = a.shape[:2]
    scale = max_side / float(max(h, w))
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return cv2.resize(a, size, interpolation=cv2.INTER_AREA), cv2.resize(b, size, interpolation=cv2.INTER_AREA)


def metric(corrected: np.ndarray, reference: np.ndarray, crop: float = 1.0, max_size: int = 640):
    corrected, reference = center_crop_pair(corrected, reference, crop)
    corrected, reference = resize_for_metric(corrected, reference, max_size)
    return {
        "psnr": float(peak_signal_noise_ratio(reference, corrected, data_range=255)),
        "ssim": float(structural_similarity(reference, corrected, channel_axis=2, data_range=255)),
        "mae": float(np.mean(np.abs(corrected.astype(np.float32) - reference.astype(np.float32)))),
    }


def summarize(rows, method: str, crop: float, elapsed_ms: list[float] | None = None):
    psnr = [r["psnr"] for r in rows]
    ssim = [r["ssim"] for r in rows]
    mae = [r["mae"] for r in rows]
    return {
        "method": method,
        "crop": crop,
        "PSNR_mean": round(float(np.mean(psnr)), 3),
        "SSIM_mean": round(float(np.mean(ssim)), 4),
        "MAE_mean": round(float(np.mean(mae)), 3),
        "time_ms_mean": round(float(np.mean(elapsed_ms)), 2) if elapsed_ms else 0.0,
    }


def correct_variant(image: np.ndarray, params: DistortionParams, mode: str):
    h, w = image.shape[:2]
    k = build_camera_matrix(h, w)
    img = image
    if abs(params.tilt_x) > 0.01 or abs(params.tilt_y) > 0.01:
        h_mat = _tilt_homography(h, w, params.tilt_x, params.tilt_y, k)
        h_inv = np.linalg.inv(h_mat)
        h_inv = h_inv / h_inv[2, 2]
        border = cv2.BORDER_REFLECT_101 if "reflect" in mode else cv2.BORDER_CONSTANT
        img = cv2.warpPerspective(img, h_inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=border)
    dist = params.dist_coeffs()
    if mode == "current":
        return correct_distortion(image, params, k)
    if "alpha1" in mode:
        new_k, _ = cv2.getOptimalNewCameraMatrix(k, dist, (w, h), alpha=1)
        return cv2.undistort(img, k, dist, None, new_k)
    if "sameK" in mode:
        return cv2.undistort(img, k, dist, None, k)
    return correct_distortion(image, params, k)


def predict_dl(model, dist_img: np.ndarray, device: str, img_size: int):
    transform = get_image_transform(img_size, augment=False)
    rgb = cv2.cvtColor(dist_img, cv2.COLOR_BGR2RGB)
    tensor = transform(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        pred_norm = model(tensor)
        pred_phys = denormalize_params(pred_norm).squeeze(0).cpu().numpy()
    return DistortionParams.from_array(pred_phys), pred_phys


def run(args):
    clean_imgs, dist_imgs, params_arr = load_test_data(Path(args.data_dir), args.n_test)
    crops = [1.0, 0.9, 0.8, 0.7]
    summaries = []

    methods = ["raw", "oracle_current", "oracle_sameK", "oracle_alpha1", "oracle_sameK_reflect"]
    corrected_by_method = {m: [] for m in methods}
    times_by_method = {m: [] for m in methods}

    for clean, dist, p in zip(clean_imgs, dist_imgs, params_arr):
        params = DistortionParams.from_array(p)
        corrected_by_method["raw"].append(dist)
        times_by_method["raw"].append(0.0)
        for name, mode in [
            ("oracle_current", "current"),
            ("oracle_sameK", "sameK"),
            ("oracle_alpha1", "alpha1"),
            ("oracle_sameK_reflect", "sameK_reflect"),
        ]:
            t0 = time.perf_counter()
            corrected_by_method[name].append(correct_variant(dist, params, mode))
            times_by_method[name].append((time.perf_counter() - t0) * 1000)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DistortionRegressor(pretrained=False)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device).eval()

    param_errors = {}
    for img_size in args.img_sizes:
        name = f"dl_resnet18_{img_size}"
        corrected_by_method[name] = []
        times_by_method[name] = []
        diffs = []
        for clean, dist, true_p in zip(clean_imgs, dist_imgs, params_arr):
            t0 = time.perf_counter()
            pred_params, pred = predict_dl(model, dist, device, img_size)
            corrected_by_method[name].append(correct_variant(dist, pred_params, args.dl_correct_mode))
            times_by_method[name].append((time.perf_counter() - t0) * 1000)
            diffs.append(np.abs(pred - true_p))
        diffs = np.array(diffs)
        param_errors[name] = {
            "mae_k": float(diffs[:, :3].mean()),
            "mae_p": float(diffs[:, 3:5].mean()),
            "mae_tilt": float(diffs[:, 5:7].mean()),
            "epe": float(np.mean(np.linalg.norm(diffs, axis=1))),
        }

    for method, corrected_list in corrected_by_method.items():
        for crop in crops:
            rows = [metric(cor, clean, crop, args.metric_max_size) for cor, clean in zip(corrected_list, clean_imgs)]
            summaries.append(summarize(rows, method, crop, times_by_method[method]))

    out = Path(args.results_dir) / "quick_experiments.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)

    print(f"Saved: {out}")
    for row in summaries:
        if row["crop"] in (1.0, 0.8):
            print(row)
    print("Param errors:")
    for name, vals in param_errors.items():
        print(name, {k: round(v, 5) for k, v in vals.items()})


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "best.pt"))
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--n-test", type=int, default=50)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--img-sizes", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--metric-max-size", type=int, default=640)
    parser.add_argument("--dl-correct-mode", default="current",
                        choices=["current", "sameK", "alpha1", "sameK_reflect"])
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
