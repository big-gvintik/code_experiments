from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

from distortion import DistortionParams, build_camera_matrix, correct_distortion
from model import DistortionRegressor, denormalize_params, get_image_transform


PARAM_NAMES = ["k1", "k2", "k3", "p1", "p2", "tilt_x", "tilt_y"]
PARAM_MIN = np.array([-0.60, -0.15, -0.075, -0.05, -0.05, -15.0, -15.0], dtype=np.float32)
PARAM_MAX = np.array([0.30, 0.075, 0.0375, 0.05, 0.05, 15.0, 15.0], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create extended result analysis for the diploma")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "best_r18_fixed_50" / "best.pt"))
    parser.add_argument("--results-dir", default=str(ROOT / "results" / "advanced_analysis"))
    parser.add_argument("--n-test", type=int, default=120)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--crop-ratio", type=float, default=0.8)
    parser.add_argument("--metric-max-size", type=int, default=640)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clip-params", action="store_true")
    return parser.parse_args()


def build_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_test_data(data_dir: Path, n: int, seed: int):
    params = np.load(data_dir / "params.npy")
    clean_paths = sorted((data_dir / "raw").glob("*.jpg"))
    dist_paths = sorted((data_dir / "distorted").glob("*.jpg"))
    indices = list(range(len(clean_paths)))
    random.Random(seed).shuffle(indices)
    test_idx = indices[: int(len(indices) * 0.1)][:n]
    clean_imgs = [cv2.imread(str(clean_paths[i])) for i in test_idx]
    dist_imgs = [cv2.imread(str(dist_paths[i])) for i in test_idx]
    return test_idx, clean_imgs, dist_imgs, params[test_idx]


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


def center_crop(img: np.ndarray, ratio: float) -> np.ndarray:
    if ratio >= 0.999:
        return img
    h, w = img.shape[:2]
    ch, cw = max(1, int(h * ratio)), max(1, int(w * ratio))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return img[y0:y0 + ch, x0:x0 + cw]


def resize_for_metric(a: np.ndarray, b: np.ndarray, max_side: int):
    if max(a.shape[:2]) <= max_side:
        return a, b
    h, w = a.shape[:2]
    scale = max_side / float(max(h, w))
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return (
        cv2.resize(a, size, interpolation=cv2.INTER_AREA),
        cv2.resize(b, size, interpolation=cv2.INTER_AREA),
    )


def image_metrics(candidate: np.ndarray, reference: np.ndarray, crop_ratio: float, max_side: int):
    candidate = center_crop(candidate, crop_ratio)
    reference = center_crop(reference, crop_ratio)
    candidate, reference = resize_for_metric(candidate, reference, max_side)
    return {
        "PSNR": float(psnr_fn(reference, candidate, data_range=255)),
        "SSIM": float(ssim_fn(reference, candidate, channel_axis=2, data_range=255)),
        "MAE": float(np.mean(np.abs(candidate.astype(np.float32) - reference.astype(np.float32)))),
    }


def summarize(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for group_values, group in df.groupby(keys, dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        row = dict(zip(keys, group_values))
        for metric in ["PSNR_full", "SSIM_full", "MAE_full", "PSNR_crop", "SSIM_crop", "MAE_crop", "time_ms"]:
            row[f"{metric}_mean"] = round(float(group[metric].mean()), 4)
            row[f"{metric}_std"] = round(float(group[metric].std(ddof=0)), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def distortion_strength(params: np.ndarray) -> tuple[float, str, str]:
    radial = float(np.linalg.norm(params[:3]) / np.linalg.norm([0.60, 0.15, 0.075]))
    tangential = float(np.linalg.norm(params[3:5]) / np.linalg.norm([0.05, 0.05]))
    tilt = float(np.linalg.norm(params[5:7]) / np.linalg.norm([15.0, 15.0]))
    values = {"radial": radial, "tangential": tangential, "tilt": tilt}
    dominant = max(values, key=values.get)
    total = float(np.clip(0.50 * radial + 0.20 * tangential + 0.30 * tilt, 0.0, 1.5))
    if total < 0.35:
        bin_name = "weak"
    elif total < 0.70:
        bin_name = "medium"
    else:
        bin_name = "strong"
    return total, bin_name, dominant


def subset_params(params: np.ndarray, mode: str) -> np.ndarray:
    out = np.zeros_like(params)
    if mode in {"oracle_radial", "oracle_radtan", "oracle_full"}:
        out[:3] = params[:3]
    if mode in {"oracle_radtan", "oracle_full"}:
        out[3:5] = params[3:5]
    if mode in {"oracle_tilt", "oracle_full"}:
        out[5:7] = params[5:7]
    return out


def predict_dl(model, transform, image: np.ndarray, device: str, norm_mode: str, clip_params: bool) -> np.ndarray:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = transform(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        pred_norm = model(tensor)
    pred = denormalize_params(pred_norm, norm_mode).squeeze(0).cpu().numpy()
    if clip_params:
        pred = np.clip(pred, PARAM_MIN, PARAM_MAX)
    return pred.astype(np.float32)


def to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def add_metric_row(rows: list[dict], sample_meta: dict, method: str, img: np.ndarray,
                   clean: np.ndarray, elapsed_ms: float, crop_ratio: float, max_side: int):
    full = image_metrics(img, clean, 1.0, max_side)
    crop = image_metrics(img, clean, crop_ratio, max_side)
    rows.append({
        **sample_meta,
        "method": method,
        "PSNR_full": full["PSNR"],
        "SSIM_full": full["SSIM"],
        "MAE_full": full["MAE"],
        "PSNR_crop": crop["PSNR"],
        "SSIM_crop": crop["SSIM"],
        "MAE_crop": crop["MAE"],
        "time_ms": elapsed_ms,
    })


def plot_crop_metrics(summary: pd.DataFrame, out: Path):
    methods = ["No correction", "Classical Oracle", "DL"]
    data = summary[summary["method"].isin(methods)].set_index("method").loc[methods]
    metrics = [("PSNR_full_mean", "PSNR_crop_mean", "PSNR"), ("SSIM_full_mean", "SSIM_crop_mean", "SSIM"), ("MAE_full_mean", "MAE_crop_mean", "MAE")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (full_col, crop_col, title) in zip(axes, metrics):
        x = np.arange(len(methods))
        ax.bar(x - 0.18, data[full_col], width=0.36, label="full")
        ax.bar(x + 0.18, data[crop_col], width=0.36, label="center crop")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_group_summary(group_df: pd.DataFrame, out: Path):
    focus = group_df[group_df["method"] == "DL"].copy()
    if focus.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    order = ["weak", "medium", "strong"]
    by_strength = (
        focus.groupby("strength_bin", as_index=True)["SSIM_crop_mean"]
        .mean()
        .reindex(order)
    )
    axes[0].bar(order, by_strength.values, color="#3b82f6")
    axes[0].set_title("DL SSIM by distortion strength")
    axes[0].set_ylabel("SSIM crop")
    axes[0].grid(axis="y", alpha=0.25)
    by_type = focus.groupby("dominant_type", as_index=True)["MAE_crop_mean"].mean()
    axes[1].bar(by_type.index, by_type.values, color="#ef4444")
    axes[1].set_title("DL MAE by dominant distortion")
    axes[1].set_ylabel("MAE crop")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_param_errors(param_df: pd.DataFrame, out: Path):
    means = [param_df[f"abs_err_{name}"].mean() for name in PARAM_NAMES]
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ["#2563eb"] * 3 + ["#16a34a"] * 2 + ["#f97316"] * 2
    ax.bar(PARAM_NAMES, means, color=colors)
    ax.set_title("Mean absolute error by predicted parameter")
    ax.set_ylabel("MAE")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_ablation(ablation_summary: pd.DataFrame, out: Path):
    methods = ["No correction", "oracle_tilt", "oracle_radial", "oracle_radtan", "oracle_full"]
    names = ["No correction", "Tilt only", "Radial only", "Radial+tangential", "Full Oracle"]
    data = ablation_summary.set_index("method").reindex(methods)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(names, data["SSIM_crop_mean"], color="#0ea5e9")
    axes[0].set_title("Ablation: SSIM center crop")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(names, data["MAE_crop_mean"], color="#f97316")
    axes[1].set_title("Ablation: MAE center crop")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_best_worst(per_sample: pd.DataFrame, images: dict[int, dict[str, np.ndarray]], out: Path, top_k: int):
    dl = per_sample[per_sample["method"] == "DL"].copy()
    raw = per_sample[per_sample["method"] == "No correction"][["sample_idx", "SSIM_crop"]].rename(columns={"SSIM_crop": "SSIM_raw"})
    dl = dl.merge(raw, on="sample_idx")
    dl["improvement"] = dl["SSIM_crop"] - dl["SSIM_raw"]
    chosen = pd.concat([dl.nlargest(top_k, "improvement"), dl.nsmallest(top_k, "improvement")])
    labels = ["distorted", "dl", "oracle", "clean"]
    fig, axes = plt.subplots(len(chosen), len(labels), figsize=(12, 2.7 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)
    for row_id, (_, row) in enumerate(chosen.iterrows()):
        sample_idx = int(row["sample_idx"])
        pack = images[sample_idx]
        for col_id, label in enumerate(labels):
            axes[row_id, col_id].imshow(to_rgb(pack[label]))
            axes[row_id, col_id].axis("off")
            if row_id == 0:
                axes[row_id, col_id].set_title(label)
        axes[row_id, 0].set_ylabel(f"#{sample_idx}\nΔSSIM={row['improvement']:+.3f}", rotation=0, labelpad=44, va="center")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def plot_error_heatmaps(per_sample: pd.DataFrame, images: dict[int, dict[str, np.ndarray]], out: Path, top_k: int):
    dl = per_sample[per_sample["method"] == "DL"].copy()
    raw = per_sample[per_sample["method"] == "No correction"][["sample_idx", "MAE_crop"]].rename(columns={"MAE_crop": "MAE_raw"})
    dl = dl.merge(raw, on="sample_idx")
    dl["mae_reduction"] = dl["MAE_raw"] - dl["MAE_crop"]
    chosen = pd.concat([dl.nlargest(top_k, "mae_reduction"), dl.nsmallest(top_k, "mae_reduction")])
    columns = [("distorted", "raw error"), ("dl", "DL error"), ("oracle", "Oracle error")]
    fig, axes = plt.subplots(len(chosen), len(columns), figsize=(10, 2.7 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)
    for row_id, (_, row) in enumerate(chosen.iterrows()):
        sample_idx = int(row["sample_idx"])
        pack = images[sample_idx]
        clean = pack["clean"].astype(np.float32)
        for col_id, (key, title) in enumerate(columns):
            err = np.mean(np.abs(pack[key].astype(np.float32) - clean), axis=2)
            axes[row_id, col_id].imshow(err, cmap="magma", vmin=0, vmax=100)
            axes[row_id, col_id].axis("off")
            if row_id == 0:
                axes[row_id, col_id].set_title(title)
        axes[row_id, 0].set_ylabel(f"#{sample_idx}\nMAE↓={row['mae_reduction']:+.1f}", rotation=0, labelpad=42, va="center")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def save_csv(rows: list[dict] | pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(rows, pd.DataFrame):
        rows.to_csv(path, index=False)
    else:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Saved: {path}")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = build_device(args.device)
    print(f"Device: {device}")

    indices, clean_imgs, dist_imgs, params_arr = load_test_data(Path(args.data_dir), args.n_test, args.seed)
    print(f"Loaded test samples: {len(indices)}")

    ckpt = torch.load(args.checkpoint, map_location=device)
    config = default_config() | ckpt.get("config", {})
    img_size = args.img_size or int(config.get("img_size", 512))
    norm_mode = str(config.get("norm_mode", "scale"))
    model = make_model(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    transform = get_image_transform(img_size, augment=False)
    print(f"Checkpoint config: {config}")

    rows: list[dict] = []
    param_rows: list[dict] = []
    images_for_plots: dict[int, dict[str, np.ndarray]] = {}

    for idx, clean, dist, true_params in zip(indices, clean_imgs, dist_imgs, params_arr):
        h, w = dist.shape[:2]
        k = build_camera_matrix(h, w)
        strength, strength_bin, dominant = distortion_strength(true_params)
        sample_meta = {
            "sample_idx": int(idx),
            "strength": strength,
            "strength_bin": strength_bin,
            "dominant_type": dominant,
            **{f"true_{name}": float(value) for name, value in zip(PARAM_NAMES, true_params)},
        }

        add_metric_row(rows, sample_meta, "No correction", dist, clean, 0.0, args.crop_ratio, args.metric_max_size)

        corrected_ablation: dict[str, np.ndarray] = {}
        for method in ["oracle_tilt", "oracle_radial", "oracle_radtan", "oracle_full"]:
            t0 = time.perf_counter()
            part = subset_params(true_params, method)
            corrected = correct_distortion(dist, DistortionParams.from_array(part), k)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            corrected_ablation[method] = corrected
            label = "Classical Oracle" if method == "oracle_full" else method
            add_metric_row(rows, sample_meta, label, corrected, clean, elapsed_ms, args.crop_ratio, args.metric_max_size)

        t0 = time.perf_counter()
        pred_params = predict_dl(model, transform, dist, device, norm_mode, args.clip_params)
        dl_corrected = correct_distortion(dist, DistortionParams.from_array(pred_params), k)
        dl_elapsed = (time.perf_counter() - t0) * 1000
        add_metric_row(rows, sample_meta, "DL", dl_corrected, clean, dl_elapsed, args.crop_ratio, args.metric_max_size)

        diff = np.abs(pred_params - true_params)
        param_rows.append({
            "sample_idx": int(idx),
            "strength": strength,
            "strength_bin": strength_bin,
            "dominant_type": dominant,
            **{f"true_{name}": float(value) for name, value in zip(PARAM_NAMES, true_params)},
            **{f"pred_{name}": float(value) for name, value in zip(PARAM_NAMES, pred_params)},
            **{f"abs_err_{name}": float(value) for name, value in zip(PARAM_NAMES, diff)},
            "epe": float(np.linalg.norm(pred_params - true_params)),
        })

        images_for_plots[int(idx)] = {
            "clean": clean,
            "distorted": dist,
            "oracle": corrected_ablation["oracle_full"],
            "dl": dl_corrected,
        }

    per_sample = pd.DataFrame(rows)
    param_df = pd.DataFrame(param_rows)
    summary = summarize(per_sample, ["method"])
    group_summary = summarize(per_sample, ["method", "strength_bin", "dominant_type"])
    ablation_summary = summary[summary["method"].isin(["No correction", "oracle_tilt", "oracle_radial", "oracle_radtan", "Classical Oracle"])].copy()
    ablation_summary["method"] = ablation_summary["method"].replace({"Classical Oracle": "oracle_full"})

    save_csv(per_sample, out_dir / "per_sample_metrics.csv")
    save_csv(param_df, out_dir / "parameter_errors.csv")
    save_csv(summary, out_dir / "summary_metrics.csv")
    save_csv(group_summary, out_dir / "distortion_group_summary.csv")
    save_csv(ablation_summary, out_dir / "ablation_summary.csv")

    plot_crop_metrics(summary, out_dir / "crop_metrics_barplot.png")
    plot_group_summary(group_summary, out_dir / "distortion_group_barplot.png")
    plot_param_errors(param_df, out_dir / "parameter_error_barplot.png")
    plot_ablation(ablation_summary, out_dir / "ablation_barplot.png")
    plot_best_worst(per_sample, images_for_plots, out_dir / "best_worst_visual_grid.png", args.top_k)
    plot_error_heatmaps(per_sample, images_for_plots, out_dir / "error_heatmaps.png", args.top_k)

    print("\nMain summary:")
    print(summary[["method", "PSNR_full_mean", "SSIM_full_mean", "MAE_full_mean", "PSNR_crop_mean", "SSIM_crop_mean", "MAE_crop_mean", "time_ms_mean"]])
    print(f"\nAdvanced analysis saved to: {out_dir}")


if __name__ == "__main__":
    main()
