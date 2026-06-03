"""
Класичний метод корекції геометричних спотворень на основі OpenCV.

Підтримує два сценарії:
  1. Відомі параметри (oracle) — ідеальна корекція синтетичних даних.
  2. Калібрування по шаховій дошці — реалістичний сценарій.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from distortion import (DistortionParams, build_camera_matrix,
                         correct_distortion, generate_checkerboard)


# ---------------------------------------------------------------------------
# Сценарій 1: Oracle — відомі параметри
# ---------------------------------------------------------------------------

def oracle_correction(image: np.ndarray, params: DistortionParams,
                      K: np.ndarray | None = None) -> np.ndarray:
    """
    Корекція при відомих параметрах спотворення (верхня межа якості).
    Використовується для оцінки максимально можливого результату.
    """
    h, w = image.shape[:2]
    if K is None:
        K = build_camera_matrix(h, w)
    return correct_distortion(image, params, K)


# ---------------------------------------------------------------------------
# Сценарій 2: Калібрування по шаховій дошці
# ---------------------------------------------------------------------------

class CheckerboardCalibrator:
    """
    Калібрування камери методом Чжана (Zhang's method) з шаховими дошками.

    Приклад використання:
        cal = CheckerboardCalibrator(pattern=(9, 6), square_mm=25.0)
        for img in calibration_images:
            cal.add_image(img)
        K, dist = cal.calibrate()
        corrected = cal.undistort(test_image)
    """

    def __init__(self, pattern: Tuple[int, int] = (9, 6),
                 square_mm: float = 25.0) -> None:
        """
        Args:
            pattern:   кількість внутрішніх кутів (cols, rows)
            square_mm: розмір клітинки шахової дошки у мм
        """
        self.pattern = pattern
        self.square_mm = square_mm

        self._obj_points: List[np.ndarray] = []
        self._img_points: List[np.ndarray] = []
        self._image_size: Tuple[int, int] | None = None

        self.K: np.ndarray | None = None
        self.dist_coeffs: np.ndarray | None = None
        self.new_K: np.ndarray | None = None
        self.rms_error: float = float("inf")

        # 3D точки шахової дошки у системі координат дошки
        cols, rows = pattern
        obj = np.zeros((cols * rows, 3), dtype=np.float32)
        obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
        self._obj_template = obj

    def add_image(self, image: np.ndarray) -> bool:
        """
        Намагається знайти кути шахової дошки на зображенні та додати їх.

        Returns:
            True якщо кути знайдено, False — інакше.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) \
               if image.ndim == 3 else image
        h, w = gray.shape
        self._image_size = (w, h)

        flags = (cv2.CALIB_CB_ADAPTIVE_THRESH
                 | cv2.CALIB_CB_NORMALIZE_IMAGE
                 | cv2.CALIB_CB_FAST_CHECK)
        found, corners = cv2.findChessboardCorners(gray, self.pattern, flags)

        if not found:
            return False

        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
        self._obj_points.append(self._obj_template.copy())
        self._img_points.append(corners)
        return True

    def calibrate(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Запускає калібрування та зберігає K, dist_coeffs.

        Returns:
            (K, dist_coeffs) — матриця камери та вектор коефіцієнтів.
        Raises:
            RuntimeError: якщо знайдено менше 3 зображень із кутами.
        """
        if len(self._obj_points) < 3:
            raise RuntimeError(
                f"Замало зображень: {len(self._obj_points)} (потрібно ≥ 3)."
            )
        w, h = self._image_size
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            self._obj_points, self._img_points, (w, h), None, None
        )
        self.K = K
        self.dist_coeffs = dist
        self.new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=0)
        self.rms_error = rms
        return K, dist

    def undistort(self, image: np.ndarray) -> np.ndarray:
        """
        Корегує спотворення з використанням знайдених параметрів.
        Потрібно спочатку викликати calibrate().
        """
        if self.K is None:
            raise RuntimeError("Спочатку виконайте calibrate().")
        return cv2.undistort(image, self.K, self.dist_coeffs,
                             None, self.new_K)

    @property
    def n_images(self) -> int:
        return len(self._obj_points)

    def estimated_params(self) -> DistortionParams:
        """Повертає оцінені параметри у форматі DistortionParams."""
        if self.dist_coeffs is None:
            raise RuntimeError("Спочатку виконайте calibrate().")
        d = self.dist_coeffs.ravel()
        return DistortionParams(
            k1=float(d[0]), k2=float(d[1]),
            p1=float(d[2]), p2=float(d[3]),
            k3=float(d[4]) if len(d) > 4 else 0.0,
        )


# ---------------------------------------------------------------------------
# Утиліта: генерація калібрувального набору для тестування
# ---------------------------------------------------------------------------

def build_calibration_set(
    n_images: int = 20,
    img_size: int = 512,
    params: DistortionParams | None = None,
    pattern: Tuple[int, int] = (9, 6),
) -> Tuple[List[np.ndarray], DistortionParams]:
    """
    Генерує набір спотворених шахових дошок для тестування калібрування.

    Returns:
        (distorted_images, true_params)
    """
    from distortion import apply_distortion

    if params is None:
        rng = np.random.default_rng(0)
        params = DistortionParams.random(rng=rng)

    K = build_camera_matrix(img_size, img_size)
    clean = generate_checkerboard(img_size, img_size, squares=max(pattern) + 1)
    images = []
    rng = np.random.default_rng(1)
    for _ in range(n_images):
        # Невелика варіація яскравості для різноманітності
        brightness = rng.uniform(0.85, 1.15)
        img = np.clip(clean.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
        dist_img = apply_distortion(img, params, K)
        images.append(dist_img)

    return images, params
