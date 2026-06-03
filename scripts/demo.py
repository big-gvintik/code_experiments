"""
Візуалізація результатів корекції геометричних спотворень.

Зберігає PNG-графіки у results/:
  - distortion_types.png   — типи спотворень на сітці та реальному знімку
  - visual_comparison.png  — порівняння методів (рядки = зразки)
  - metrics_barplot.png    — стовпчиковий графік PSNR/SSIM/MAE
  - metrics_boxplot.png    — boxplot розподілу метрик
  - scatter_k1.png         — scatter predicted vs true для k1

Використання:
    python scripts/demo.py
    python scripts/demo.py --checkpoint checkpoints/best.pt --n-samples 6
    python scripts/demo.py --no-dl        (тільки класика, без DL)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")   # без GUI — зберігаємо у файли
import matplotlib.pyplot as plt

import torch

from distortion import (DistortionParams, apply_distortion, correct_distortion,
                         build_camera_matrix)
from dataset import generate_grid, generate_checkerboard
from model import DistortionRegressor, get_image_transform, denormalize_params
from evaluate import compute_image_metrics

plt.rcParams.update({"figure.dpi": 120, "font.size": 10})


# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Візуалізація корекції спотворень")
    p.add_argument("--data-dir",    default=str(ROOT / "data"))
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--checkpoint",  default=str(ROOT / "checkpoints" / "best.pt"))
    p.add_argument("--img-size",    type=int, default=None)
    p.add_argument("--n-samples",   type=int, default=6,
                   help="Кількість прикладів у visual_comparison")
    p.add_argument("--n-test",      type=int, default=100,
                   help="Кількість тестових зразків для графіків і метрик")
    p.add_argument("--no-dl",       action="store_true",
                   help="Пропустити DL-метод")
    p.add_argument("--device",      default=None)
    return p.parse_args()


def _bgr2rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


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


# ---------------------------------------------------------------------------
# 1. Типи спотворень
# ---------------------------------------------------------------------------

def plot_distortion_types(results_dir: Path, img_size: int,
                           real_img: np.ndarray | None) -> None:
    print("  → distortion_types.png")
    K = build_camera_matrix(img_size, img_size)
    grid = generate_grid(img_size, img_size, step=24)

    cases = [
        ("Оригінал",           grid,                                          None),
        ("Barrel\n(k1<0)",     apply_distortion(grid, DistortionParams(k1=-0.4, k2=-0.1), K), None),
        ("Pincushion\n(k1>0)", apply_distortion(grid, DistortionParams(k1=0.4,  k2=0.1),  K), None),
        ("Тангенціальне",      apply_distortion(grid, DistortionParams(p1=0.04, p2=0.04), K), None),
        ("Перспективне\n(нахил)", apply_distortion(grid, DistortionParams(tilt_x=12., tilt_y=8.), K), None),
        ("Комбіноване",        apply_distortion(grid, DistortionParams(k1=-0.3,k2=0.08,p1=0.02,p2=-0.02,tilt_x=8.,tilt_y=-5.), K), None),
    ]

    rows = 1 if real_img is None else 2
    fig, axes = plt.subplots(rows, len(cases), figsize=(3.5 * len(cases), 3.5 * rows))
    if rows == 1:
        axes = axes[np.newaxis, :]

    for col, (title, img, _) in enumerate(cases):
        axes[0, col].imshow(_bgr2rgb(img))
        axes[0, col].set_title(title, fontsize=9)
        axes[0, col].axis("off")

    if real_img is not None:
        p_comb = DistortionParams(k1=-0.3, k2=0.08, p1=0.02, p2=-0.02,
                                   tilt_x=8., tilt_y=-5.)
        K_r = build_camera_matrix(*real_img.shape[:2])
        cases_real = [
            real_img,
            apply_distortion(real_img, DistortionParams(k1=-0.4, k2=-0.1), K_r),
            apply_distortion(real_img, DistortionParams(k1=0.4, k2=0.1), K_r),
            apply_distortion(real_img, DistortionParams(p1=0.04, p2=0.04), K_r),
            apply_distortion(real_img, DistortionParams(tilt_x=12., tilt_y=8.), K_r),
            apply_distortion(real_img, p_comb, K_r),
        ]
        for col, img in enumerate(cases_real):
            axes[1, col].imshow(_bgr2rgb(img))
            axes[1, col].axis("off")
        axes[1, 0].set_ylabel("VisDrone", fontsize=9)

    axes[0, 0].set_ylabel("Сітка", fontsize=9)
    plt.suptitle("Типи геометричних спотворень", fontweight="bold")
    plt.tight_layout()
    plt.savefig(results_dir / "distortion_types.png", bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 2. Порівняння методів — рядки зразків
# ---------------------------------------------------------------------------

def plot_visual_comparison(results_dir: Path, samples: list[dict]) -> None:
    print("  → visual_comparison.png")
    n = len(samples)
    has_dl = "dl" in samples[0]
    cols = 4 if has_dl else 3
    col_titles = (["Спотворене", "Oracle (класичний)", "DL (ResNet-18)", "Оригінал"]
                  if has_dl else
                  ["Спотворене", "Oracle (класичний)", "Оригінал"])

    fig, axes = plt.subplots(n, cols, figsize=(4 * cols, 3.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for row, s in enumerate(samples):
        row_imgs = [s["dist"], s["oracle"], *([s["dl"]] if has_dl else []), s["clean"]]
        for col, img in enumerate(row_imgs):
            ax = axes[row, col]
            ax.imshow(_bgr2rgb(img))
            ax.axis("off")
            if row == 0:
                ax.set_title(col_titles[col], fontweight="bold", fontsize=10)

        m_or = compute_image_metrics(s["oracle"], s["clean"])
        axes[row, 1].set_xlabel(
            f"PSNR {m_or.psnr:.1f} dB | SSIM {m_or.ssim:.3f}", fontsize=8)

        if has_dl:
            m_dl = compute_image_metrics(s["dl"], s["clean"])
            axes[row, 2].set_xlabel(
                f"PSNR {m_dl.psnr:.1f} dB | SSIM {m_dl.ssim:.3f}", fontsize=8)

    plt.suptitle("Візуальне порівняння методів корекції",
                 fontweight="bold", fontsize=13)
    plt.tight_layout()
    plt.savefig(results_dir / "visual_comparison.png", bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 3. Стовпчиковий графік метрик
# ---------------------------------------------------------------------------

def plot_metrics_bar(results_dir: Path, summaries: list[dict]) -> None:
    print("  → metrics_barplot.png")
    labels = [s["method"] for s in summaries]
    colors = ["#d62728", "#2ca02c", "#1f77b4", "#ff7f0e"][:len(summaries)]

    metrics = {
        "PSNR (дБ)":  [s["PSNR_mean"] for s in summaries],
        "SSIM":       [s["SSIM_mean"] for s in summaries],
        "MAE (пікс)": [s["MAE_mean"]  for s in summaries],
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (name, vals) in zip(axes, metrics.items()):
        bars = ax.bar(labels, vals, color=colors, edgecolor="white", linewidth=1.2)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.02, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_title(name, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=9)

    plt.suptitle("Порівняльний аналіз методів корекції (тестовий набір)",
                 fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(results_dir / "metrics_barplot.png", bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 4. Boxplot
# ---------------------------------------------------------------------------

def plot_metrics_box(results_dir: Path,
                     raw_metrics, oracle_metrics,
                     dl_metrics=None) -> None:
    print("  → metrics_boxplot.png")
    groups = [("Без корекції", raw_metrics, "#d62728"),
              ("Oracle",       oracle_metrics, "#2ca02c")]
    if dl_metrics:
        groups.append(("DL", dl_metrics, "#1f77b4"))

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, metric, ylabel in [
        (axes[0], "psnr", "PSNR (дБ)"),
        (axes[1], "ssim", "SSIM"),
    ]:
        data   = [[getattr(m, metric) for m in g[1]] for g in groups]
        labels = [g[0] for g in groups]
        colors = [g[2] for g in groups]
        bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=False)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.6)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Розподіл метрик на тестовому наборі",
                 fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(results_dir / "metrics_boxplot.png", bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 5. Scatter k1
# ---------------------------------------------------------------------------

def plot_scatter_k1(results_dir: Path, model, dist_imgs, params_arr,
                    device, img_size, norm_mode: str = "scale") -> None:
    print("  → scatter_k1.png")
    transform = get_image_transform(img_size, augment=False)
    dev = torch.device(device)
    pred_k1, true_k1 = [], []

    model.eval()
    with torch.no_grad():
        for dist, true_p in zip(dist_imgs[:60], params_arr[:60]):
            rgb    = cv2.cvtColor(dist, cv2.COLOR_BGR2RGB)
            tensor = transform(rgb).unsqueeze(0).to(dev)
            pred   = denormalize_params(model(tensor), norm_mode).squeeze(0).cpu().numpy()
            pred_k1.append(pred[0])
            true_k1.append(true_p[0])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(true_k1, pred_k1, alpha=0.65, color="royalblue", s=45,
               edgecolors="white", linewidths=0.5)
    lim = [min(true_k1 + pred_k1) - 0.05, max(true_k1 + pred_k1) + 0.05]
    ax.plot(lim, lim, "r--", lw=1.5, label="ідеальна відповідність")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Справжнє k₁", fontsize=11)
    ax.set_ylabel("Передбачене k₁", fontsize=11)
    ax.set_title("Scatter: CNN vs Ground Truth (k₁)", fontsize=11)
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "scatter_k1.png", bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 6. Крива навчання
# ---------------------------------------------------------------------------

def plot_train_log(results_dir: Path) -> None:
    log_path = results_dir / "train_log.csv"
    if not log_path.exists():
        return
    import csv as _csv
    epochs, train_l, val_l = [], [], []
    with open(log_path) as f:
        for row in _csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            train_l.append(float(row["train_loss"]))
            val_l.append(float(row["val_loss"]))

    print("  → train_log.png")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(epochs, train_l, label="Train loss", color="royalblue")
    ax.plot(epochs, val_l,   label="Val loss",   color="tomato")
    ax.set_xlabel("Епоха"); ax.set_ylabel("Weighted MSE")
    ax.set_title("Крива навчання CNN-регресора")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "train_log.png", bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    data_dir    = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    # --- Завантаження даних ---
    all_params  = np.load(data_dir / "params.npy")
    clean_paths = sorted((data_dir / "raw").glob("*.jpg"))
    dist_paths  = sorted((data_dir / "distorted").glob("*.jpg"))

    if not clean_paths:
        print("[ERROR] Дані не знайдено. Запустіть: "
              "python scripts/prepare_data.py --step all")
        return

    import random as _r
    indices = list(range(len(clean_paths)))
    _r.Random(42).shuffle(indices)
    test_idx = indices[:int(len(indices) * 0.1)]
    test_idx = test_idx[:args.n_test]

    clean_imgs = [cv2.imread(str(clean_paths[i])) for i in test_idx]
    dist_imgs  = [cv2.imread(str(dist_paths[i]))  for i in test_idx]
    params_arr = all_params[test_idx]

    print(f"Тестових зразків: {len(clean_imgs)}")
    print(f"Генерація графіків → {results_dir}\n")

    # --- DL модель ---
    model = None
    config = default_config()
    norm_mode = config["norm_mode"]
    img_size = args.img_size or int(config["img_size"])
    if not args.no_dl and Path(args.checkpoint).exists():
        ckpt  = torch.load(args.checkpoint, map_location=device)
        config = default_config() | ckpt.get("config", {})
        norm_mode = config.get("norm_mode", "scale")
        img_size = args.img_size or int(config.get("img_size", 512))
        model = make_model(config)
        model.load_state_dict(ckpt["model_state"])
        model = model.to(device).eval()
        print(f"Модель завантажена: {args.checkpoint}")
        print(f"Config: {config}")
    elif not args.no_dl:
        print(f"[WARN] Checkpoint не знайдено: {args.checkpoint}")
        print("  Запустіть python scripts/train.py, або додайте --no-dl")

    # --- 1. Типи спотворень ---
    real_sample = clean_imgs[0] if clean_imgs else None
    plot_distortion_types(results_dir, img_size, real_sample)

    # --- Oracle-корекція ---
    oracle_corrected = []
    oracle_metrics   = []
    for dist, clean, p in zip(dist_imgs, clean_imgs, params_arr):
        K = build_camera_matrix(*dist.shape[:2])
        params = DistortionParams.from_array(p)
        t0 = time.perf_counter()
        cor = correct_distortion(dist, params, K)
        el = time.perf_counter() - t0
        oracle_corrected.append(cor)
        oracle_metrics.append(compute_image_metrics(cor, clean, el))

    # --- DL-корекція ---
    dl_corrected = []
    dl_metrics   = []
    if model is not None:
        transform = get_image_transform(img_size, augment=False)
        dev = torch.device(device)
        with torch.no_grad():
            for dist, clean in zip(dist_imgs, clean_imgs):
                K   = build_camera_matrix(*dist.shape[:2])
                rgb = cv2.cvtColor(dist, cv2.COLOR_BGR2RGB)
                t   = transform(rgb).unsqueeze(0).to(dev)
                t0  = time.perf_counter()
                pred_phys = denormalize_params(model(t), norm_mode).squeeze(0).cpu().numpy()
                cor = correct_distortion(dist, DistortionParams.from_array(pred_phys), K)
                el  = time.perf_counter() - t0
                dl_corrected.append(cor)
                dl_metrics.append(compute_image_metrics(cor, clean, el))

    # --- 2. Visual comparison ---
    vis_idx = np.random.default_rng(0).choice(
        len(clean_imgs), size=min(args.n_samples, len(clean_imgs)), replace=False
    )
    samples = []
    for i in vis_idx:
        s = {"dist": dist_imgs[i], "clean": clean_imgs[i],
             "oracle": oracle_corrected[i]}
        if dl_corrected:
            s["dl"] = dl_corrected[i]
        samples.append(s)
    plot_visual_comparison(results_dir, samples)

    # --- 3–4. Метрики ---
    raw_metrics = [compute_image_metrics(d, c)
                   for d, c in zip(dist_imgs, clean_imgs)]

    from evaluate import summarize_metrics
    raw_summary    = summarize_metrics(raw_metrics,    "Без корекції")
    oracle_summary = summarize_metrics(oracle_metrics, "Oracle")
    summaries = [raw_summary, oracle_summary]

    if dl_metrics:
        dl_summary = summarize_metrics(dl_metrics, "DL (ResNet-18)")
        summaries.append(dl_summary)

    plot_metrics_bar(results_dir, summaries)
    plot_metrics_box(results_dir, raw_metrics, oracle_metrics,
                     dl_metrics if dl_metrics else None)

    # --- 5. Scatter k1 ---
    if model is not None:
        plot_scatter_k1(results_dir, model, dist_imgs, params_arr,
                        device, img_size, norm_mode)

    # --- 6. Крива навчання ---
    plot_train_log(results_dir)

    print(f"\nГотово. Усі графіки збережено у: {results_dir}")
    for f in sorted(results_dir.glob("*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
