from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from skimage.metrics import structural_similarity as ssim_fn

from distortion import DistortionParams, build_camera_matrix, correct_distortion
from model import DistortionRegressor, denormalize_params, get_image_transform


PARAM_NAMES = ["k1", "k2", "k3", "p1", "p2", "tilt_x", "tilt_y"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create same-sample visual grids for all trained distortion models."
    )
    parser.add_argument("--suite-dir", default=str(ROOT / "results" / "suites" / "final_reuse_resnet18_50ep_v4"))
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--models", nargs="+", default=["resnet18", "mobilenet_v3_small", "efficientnet_b0"])
    parser.add_argument("--n-test", type=int, default=300)
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--metric-max-side", type=int, default=640)
    parser.add_argument("--crop-ratio", type=float, default=0.72)
    parser.add_argument("--indices", nargs="*", type=int, default=None)
    return parser.parse_args()


def build_device(name: str) -> str:
    if name != "auto":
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


def load_global_data(data_dir: Path) -> tuple[list[Path], list[Path], np.ndarray]:
    clean_paths = sorted((data_dir / "raw").glob("*.jpg"))
    dist_paths = sorted((data_dir / "distorted").glob("*.jpg"))
    params = np.load(data_dir / "params.npy")
    if not clean_paths or not dist_paths:
        raise FileNotFoundError(f"Expected raw/distorted images under {data_dir}")
    if len(clean_paths) != len(dist_paths) or len(clean_paths) != len(params):
        raise ValueError(
            f"Data length mismatch: raw={len(clean_paths)}, distorted={len(dist_paths)}, params={len(params)}"
        )
    return clean_paths, dist_paths, params


def test_indices(total: int, n_test: int, seed: int) -> list[int]:
    indices = list(range(total))
    random.Random(seed).shuffle(indices)
    return indices[: int(total * 0.1)][:n_test]


def model_label(model_name: str) -> str:
    return {
        "resnet18": "ResNet-18",
        "mobilenet_v3_small": "MobileNetV3-S",
        "efficientnet_b0": "EfficientNet-B0",
    }.get(model_name, model_name)


def load_models(suite_dir: Path, names: list[str], device: str, img_size_override: int | None):
    loaded = []
    for name in names:
        ckpt_path = suite_dir / name / "checkpoints" / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found for {name}: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        config = default_config() | ckpt.get("config", {})
        img_size = img_size_override or int(config.get("img_size", 512))
        model = make_model(config).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        loaded.append(
            {
                "name": name,
                "label": model_label(name),
                "model": model,
                "transform": get_image_transform(img_size, augment=False),
                "norm_mode": str(config.get("norm_mode", "scale")),
                "img_size": img_size,
            }
        )
        print(f"Loaded {name}: {ckpt_path}")
    return loaded


def to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def center_crop(img: np.ndarray, ratio: float) -> np.ndarray:
    if ratio >= 0.999:
        return img
    h, w = img.shape[:2]
    ch, cw = max(1, int(h * ratio)), max(1, int(w * ratio))
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    return img[y0:y0 + ch, x0:x0 + cw]


def resize_for_metric(a: np.ndarray, b: np.ndarray, max_side: int) -> tuple[np.ndarray, np.ndarray]:
    if max(a.shape[:2]) <= max_side:
        return a, b
    h, w = a.shape[:2]
    scale = max_side / float(max(h, w))
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return (
        cv2.resize(a, size, interpolation=cv2.INTER_AREA),
        cv2.resize(b, size, interpolation=cv2.INTER_AREA),
    )


def tile_metrics(img: np.ndarray, clean: np.ndarray, max_side: int) -> tuple[float, float]:
    a, b = resize_for_metric(img, clean, max_side)
    ssim = float(ssim_fn(b, a, channel_axis=2, data_range=255))
    mae = float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))
    return ssim, mae


def predict_corrected(model_pack: dict, dist: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    h, w = dist.shape[:2]
    k = build_camera_matrix(h, w)
    rgb = cv2.cvtColor(dist, cv2.COLOR_BGR2RGB)
    tensor = model_pack["transform"](rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        pred_norm = model_pack["model"](tensor)
    pred_phys = denormalize_params(pred_norm, model_pack["norm_mode"]).squeeze(0).cpu().numpy()
    corrected = correct_distortion(dist, DistortionParams.from_array(pred_phys), k)
    return corrected, pred_phys


def distortion_strength(params: np.ndarray) -> float:
    radial = float(np.linalg.norm(params[:3]) / np.linalg.norm([0.60, 0.15, 0.075]))
    tangential = float(np.linalg.norm(params[3:5]) / np.linalg.norm([0.05, 0.05]))
    tilt = float(np.linalg.norm(params[5:7]) / np.linalg.norm([15.0, 15.0]))
    return float(np.clip(0.50 * radial + 0.20 * tangential + 0.30 * tilt, 0.0, 1.5))


def choose_samples_from_existing_metrics(
    suite_dir: Path,
    models: list[str],
    fallback_test_idx: list[int],
    params: np.ndarray,
    num_samples: int,
) -> list[int]:
    frames = []
    for name in models:
        path = suite_dir / name / "advanced" / "per_sample_metrics.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        dl = df[df["method"] == "DL"][["sample_idx", "SSIM_crop", "MAE_crop"]].copy()
        dl = dl.rename(columns={"SSIM_crop": f"ssim_{name}", "MAE_crop": f"mae_{name}"})
        frames.append(dl)

    raw_path = suite_dir / models[0] / "advanced" / "per_sample_metrics.csv"
    if not frames or not raw_path.exists():
        ranked = sorted(fallback_test_idx, key=lambda idx: distortion_strength(params[idx]), reverse=True)
        return ranked[:num_samples]

    base = pd.read_csv(raw_path)
    raw = base[base["method"] == "No correction"][["sample_idx", "SSIM_crop"]].rename(columns={"SSIM_crop": "ssim_raw"})
    oracle = base[base["method"] == "Classical Oracle"][["sample_idx", "SSIM_crop"]].rename(columns={"SSIM_crop": "ssim_oracle"})
    merged = raw.merge(oracle, on="sample_idx")
    for frame in frames:
        merged = merged.merge(frame, on="sample_idx")

    model_ssim_cols = [f"ssim_{name}" for name in models if f"ssim_{name}" in merged.columns]
    merged["oracle_gain"] = merged["ssim_oracle"] - merged["ssim_raw"]
    merged["model_spread"] = merged[model_ssim_cols].max(axis=1) - merged[model_ssim_cols].min(axis=1)
    merged["strength"] = merged["sample_idx"].map(lambda idx: distortion_strength(params[int(idx)]))
    merged["score"] = 0.60 * merged["oracle_gain"] + 0.25 * merged["model_spread"] + 0.15 * merged["strength"]
    merged = merged.sort_values("score", ascending=False)

    chosen: list[int] = []
    for idx in merged["sample_idx"].astype(int):
        if idx not in chosen:
            chosen.append(idx)
        if len(chosen) >= num_samples:
            break
    return chosen


def collect_visuals(
    sample_indices: list[int],
    clean_paths: list[Path],
    dist_paths: list[Path],
    params: np.ndarray,
    models: list[dict],
    device: str,
    metric_max_side: int,
) -> tuple[dict[int, dict[str, np.ndarray]], list[dict]]:
    rows = []
    visuals: dict[int, dict[str, np.ndarray]] = {}
    for sample_idx in sample_indices:
        clean = cv2.imread(str(clean_paths[sample_idx]))
        dist = cv2.imread(str(dist_paths[sample_idx]))
        if clean is None or dist is None:
            raise FileNotFoundError(f"Could not read sample {sample_idx}")
        h, w = dist.shape[:2]
        k = build_camera_matrix(h, w)
        oracle = correct_distortion(dist, DistortionParams.from_array(params[sample_idx]), k)
        pack = {
            "Original": clean,
            "Distorted": dist,
            "Oracle": oracle,
        }

        for label, img in [("Distorted", dist), ("Oracle", oracle)]:
            ssim, mae = tile_metrics(img, clean, metric_max_side)
            rows.append({"sample_idx": sample_idx, "method": label, "ssim": ssim, "mae": mae})

        for model_pack in models:
            corrected, pred_params = predict_corrected(model_pack, dist, device)
            pack[model_pack["label"]] = corrected
            ssim, mae = tile_metrics(corrected, clean, metric_max_side)
            row = {"sample_idx": sample_idx, "method": model_pack["label"], "ssim": ssim, "mae": mae}
            row.update({f"pred_{name}": float(value) for name, value in zip(PARAM_NAMES, pred_params)})
            rows.append(row)

        visuals[sample_idx] = pack
        print(f"Prepared visual sample #{sample_idx}")
    return visuals, rows


def draw_grid(
    visuals: dict[int, dict[str, np.ndarray]],
    rows: list[dict],
    out_path: Path,
    crop_ratio: float = 1.0,
) -> None:
    metric_lookup = {
        (int(row["sample_idx"]), row["method"]): (float(row["ssim"]), float(row["mae"]))
        for row in rows
    }
    sample_indices = list(visuals.keys())
    columns = list(next(iter(visuals.values())).keys())
    fig_w = max(14, 3.2 * len(columns))
    fig_h = max(8, 2.75 * len(sample_indices))
    fig, axes = plt.subplots(len(sample_indices), len(columns), figsize=(fig_w, fig_h))
    if len(sample_indices) == 1:
        axes = np.expand_dims(axes, axis=0)
    if len(columns) == 1:
        axes = np.expand_dims(axes, axis=1)

    for row_id, sample_idx in enumerate(sample_indices):
        for col_id, col in enumerate(columns):
            ax = axes[row_id, col_id]
            img = center_crop(visuals[sample_idx][col], crop_ratio)
            ax.imshow(to_rgb(img))
            ax.axis("off")
            if row_id == 0:
                ax.set_title(col, fontsize=11, pad=8)
            if col == "Original":
                label = f"sample #{sample_idx}\nreference"
            else:
                ssim, mae = metric_lookup[(sample_idx, col)]
                label = f"sample #{sample_idx}\nSSIM {ssim:.3f} | MAE {mae:.1f}" if col_id == 0 else f"SSIM {ssim:.3f} | MAE {mae:.1f}"
            ax.text(
                0.5,
                -0.065,
                label,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.5,
            )

    fig.tight_layout(pad=1.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def draw_error_grid(
    visuals: dict[int, dict[str, np.ndarray]],
    rows: list[dict],
    out_path: Path,
) -> None:
    sample_indices = list(visuals.keys())
    columns = [col for col in next(iter(visuals.values())).keys() if col != "Original"]
    fig_w = max(13, 3.0 * len(columns))
    fig_h = max(8, 2.6 * len(sample_indices))
    fig, axes = plt.subplots(len(sample_indices), len(columns), figsize=(fig_w, fig_h))
    if len(sample_indices) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_id, sample_idx in enumerate(sample_indices):
        clean = visuals[sample_idx]["Original"].astype(np.float32)
        for col_id, col in enumerate(columns):
            ax = axes[row_id, col_id]
            err = np.mean(np.abs(visuals[sample_idx][col].astype(np.float32) - clean), axis=2)
            ax.imshow(err, cmap="magma", vmin=0, vmax=100)
            ax.axis("off")
            if row_id == 0:
                ax.set_title(f"{col} error", fontsize=10, pad=8)
            if col_id == 0:
                ax.text(
                    -0.05,
                    0.5,
                    f"#{sample_idx}",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=9,
                )

    fig.tight_layout(pad=1.1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def draw_individual_grids(
    visuals: dict[int, dict[str, np.ndarray]],
    rows: list[dict],
    out_dir: Path,
    crop_ratio: float,
) -> None:
    metric_lookup = {
        (int(row["sample_idx"]), row["method"]): (float(row["ssim"]), float(row["mae"]))
        for row in rows
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for sample_idx, pack in visuals.items():
        columns = list(pack.keys())
        fig, axes = plt.subplots(1, len(columns), figsize=(3.4 * len(columns), 3.0))
        if len(columns) == 1:
            axes = np.array([axes])
        for col_id, col in enumerate(columns):
            ax = axes[col_id]
            ax.imshow(to_rgb(center_crop(pack[col], crop_ratio)))
            ax.axis("off")
            ax.set_title(col, fontsize=11, pad=8)
            if col == "Original":
                label = "reference"
            else:
                ssim, mae = metric_lookup[(sample_idx, col)]
                label = f"SSIM {ssim:.3f} | MAE {mae:.1f}"
            ax.text(
                0.5,
                -0.09,
                label,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.5,
            )
        fig.suptitle(f"Sample #{sample_idx}", fontsize=12, y=1.04)
        fig.tight_layout(pad=1.1)
        out_path = out_dir / f"sample_{sample_idx}_model_comparison.png"
        fig.savefig(out_path, dpi=190, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")


def save_rows(rows: list[dict], out_path: Path) -> None:
    keys = sorted({key for row in rows for key in row.keys()})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out_path}")


def main() -> None:
    args = parse_args()
    suite_dir = Path(args.suite_dir)
    out_dir = Path(args.out_dir) if args.out_dir else suite_dir / "visual_model_comparison"
    device = build_device(args.device)
    print(f"Device: {device}")
    print(f"Suite: {suite_dir}")

    clean_paths, dist_paths, params = load_global_data(Path(args.data_dir))
    test_idx = test_indices(len(clean_paths), args.n_test, args.seed)
    models = load_models(suite_dir, args.models, device, args.img_size)

    if args.indices:
        sample_indices = args.indices[: args.num_samples]
    else:
        sample_indices = choose_samples_from_existing_metrics(
            suite_dir=suite_dir,
            models=args.models,
            fallback_test_idx=test_idx,
            params=params,
            num_samples=args.num_samples,
        )
    print(f"Selected samples: {sample_indices}")

    visuals, rows = collect_visuals(
        sample_indices=sample_indices,
        clean_paths=clean_paths,
        dist_paths=dist_paths,
        params=params,
        models=models,
        device=device,
        metric_max_side=args.metric_max_side,
    )

    save_rows(rows, out_dir / "same_sample_visual_metrics.csv")
    draw_grid(visuals, rows, out_dir / "same_samples_model_grid_full.png", crop_ratio=1.0)
    draw_grid(visuals, rows, out_dir / "same_samples_model_grid_center_crop.png", crop_ratio=args.crop_ratio)
    draw_error_grid(visuals, rows, out_dir / "same_samples_error_heatmaps.png")
    draw_individual_grids(visuals, rows, out_dir / "individual_samples", crop_ratio=args.crop_ratio)

    print(f"\nVisual comparison saved to: {out_dir}")


if __name__ == "__main__":
    main()
