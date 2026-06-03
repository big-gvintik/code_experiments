"""
Метрики оцінки якості корекції геометричних спотворень.

Метрики:
  - PSNR  (Peak Signal-to-Noise Ratio)   — у дБ, вище = краще
  - SSIM  (Structural Similarity Index)  — [0, 1], вище = краще
  - MAE   (Mean Absolute Error)          — пікселі, нижче = краще
  - EPE   (End-Point Error параметрів)   — середній L2 між true/pred params
"""

from __future__ import annotations

import time
from dataclasses import dataclass, fields, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

from distortion import DistortionParams, build_camera_matrix, correct_distortion


# ---------------------------------------------------------------------------
# Dataclass для збереження результатів
# ---------------------------------------------------------------------------

@dataclass
class ImageMetrics:
    psnr: float = 0.0   # дБ
    ssim: float = 0.0   # [0, 1]
    mae: float = 0.0    # [0, 255]
    time_ms: float = 0.0  # час корекції, мс

    def __repr__(self) -> str:
        return (f"PSNR={self.psnr:.2f}dB | SSIM={self.ssim:.4f} | "
                f"MAE={self.mae:.2f} | t={self.time_ms:.1f}ms")


@dataclass
class ParamMetrics:
    mae_k: float = 0.0    # MAE радіальних коефіцієнтів
    mae_p: float = 0.0    # MAE тангенціальних коефіцієнтів
    mae_tilt: float = 0.0 # MAE кутів нахилу (градуси)
    epe: float = 0.0      # End-Point Error усього вектора


# ---------------------------------------------------------------------------
# Обчислення метрик зображення
# ---------------------------------------------------------------------------

def compute_image_metrics(
    corrected: np.ndarray,
    reference: np.ndarray,
    elapsed_s: float = 0.0,
) -> ImageMetrics:
    """
    Args:
        corrected:  скориговане зображення BGR uint8
        reference:  еталонне (clean) зображення BGR uint8
        elapsed_s:  час виконання корекції у секундах
    """
    assert corrected.shape == reference.shape, \
        f"Розміри не збігаються: {corrected.shape} vs {reference.shape}"

    psnr_val = psnr_fn(reference, corrected, data_range=255)
    ssim_val = ssim_fn(reference, corrected,
                       channel_axis=2 if corrected.ndim == 3 else None,
                       data_range=255)
    mae_val = float(np.mean(np.abs(corrected.astype(float)
                                    - reference.astype(float))))
    return ImageMetrics(
        psnr=float(psnr_val),
        ssim=float(ssim_val),
        mae=mae_val,
        time_ms=elapsed_s * 1000,
    )


def compute_param_metrics(
    pred: np.ndarray,
    true: np.ndarray,
) -> ParamMetrics:
    """
    Args:
        pred: (7,) float — передбачені [k1, k2, k3, p1, p2, tilt_x, tilt_y]
        true: (7,) float — справжні параметри
    """
    diff = np.abs(pred - true)
    return ParamMetrics(
        mae_k=float(diff[:3].mean()),
        mae_p=float(diff[3:5].mean()),
        mae_tilt=float(diff[5:7].mean()),
        epe=float(np.linalg.norm(pred - true)),
    )


# ---------------------------------------------------------------------------
# Оцінка на тестовому наборі
# ---------------------------------------------------------------------------

def evaluate_classical(
    dist_images: List[np.ndarray],
    clean_images: List[np.ndarray],
    true_params_list: List[DistortionParams],
    mode: str = "oracle",
) -> Tuple[List[ImageMetrics], List[np.ndarray]]:
    """
    Оцінює класичний підхід.

    Args:
        mode: 'oracle' — корекція з відомими параметрами.
    Returns:
        (metrics_list, corrected_images)
    """
    from distortion import correct_distortion, build_camera_matrix

    metrics_list = []
    corrected_list = []

    for dist, clean, params in zip(dist_images, clean_images, true_params_list):
        h, w = dist.shape[:2]
        K = build_camera_matrix(h, w)
        t0 = time.perf_counter()
        corrected = correct_distortion(dist, params, K)
        elapsed = time.perf_counter() - t0
        m = compute_image_metrics(corrected, clean, elapsed)
        metrics_list.append(m)
        corrected_list.append(corrected)

    return metrics_list, corrected_list


def evaluate_dl(
    model: torch.nn.Module,
    dist_images: List[np.ndarray],
    clean_images: List[np.ndarray],
    true_params_list: List[np.ndarray],
    device: str = "cpu",
    img_size: int = 512,
) -> Tuple[List[ImageMetrics], List[ParamMetrics], List[np.ndarray]]:
    """
    Оцінює DL-підхід: модель передбачає параметри → OpenCV undistort.

    Returns:
        (img_metrics, param_metrics, corrected_images)
    """
    from model import get_image_transform, denormalize_params
    from distortion import DistortionParams, correct_distortion, build_camera_matrix

    transform = get_image_transform(img_size, augment=False)
    dev = torch.device(device)
    model.eval()

    img_metrics_list = []
    param_metrics_list = []
    corrected_list = []

    with torch.no_grad():
        for dist, clean, true_p in zip(dist_images, clean_images,
                                        true_params_list):
            h, w = dist.shape[:2]
            K = build_camera_matrix(h, w)

            # Підготовка тензора
            rgb = cv2.cvtColor(dist, cv2.COLOR_BGR2RGB)
            tensor = transform(rgb).unsqueeze(0).to(dev)

            t0 = time.perf_counter()
            pred_norm = model(tensor)
            pred_phys = denormalize_params(pred_norm).squeeze(0).cpu().numpy()
            pred_params = DistortionParams.from_array(pred_phys)
            corrected = correct_distortion(dist, pred_params, K)
            elapsed = time.perf_counter() - t0

            img_m = compute_image_metrics(corrected, clean, elapsed)
            param_m = compute_param_metrics(pred_phys, true_p)

            img_metrics_list.append(img_m)
            param_metrics_list.append(param_m)
            corrected_list.append(corrected)

    return img_metrics_list, param_metrics_list, corrected_list


# ---------------------------------------------------------------------------
# Зведена таблиця результатів
# ---------------------------------------------------------------------------

def summarize_metrics(metrics: List[ImageMetrics], label: str = "") -> Dict:
    psnrs = [m.psnr for m in metrics]
    ssims = [m.ssim for m in metrics]
    maes = [m.mae for m in metrics]
    times = [m.time_ms for m in metrics]
    summary = {
        "method": label,
        "PSNR_mean": round(np.mean(psnrs), 3),
        "PSNR_std": round(np.std(psnrs), 3),
        "SSIM_mean": round(np.mean(ssims), 4),
        "SSIM_std": round(np.std(ssims), 4),
        "MAE_mean": round(np.mean(maes), 3),
        "time_ms_mean": round(np.mean(times), 2),
    }
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    for k, v in summary.items():
        if k != "method":
            print(f"  {k:<20} {v}")
    return summary
