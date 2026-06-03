"""
Утиліти для накладання та корекції геометричних спотворень.

Підтримуються:
  - радіальне спотворення (barrel / pincushion): k1, k2, k3
  - тангенціальне спотворення:                  p1, p2
  - перспективне спотворення (нахил камери):     H (гомографія)
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Tuple  # noqa: F401 (used in type hints)


@dataclass
class DistortionParams:
    """Параметри внутрішньої та геометричної дисторсії камери."""
    # Радіальні коефіцієнти
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    # Тангенціальні коефіцієнти
    p1: float = 0.0
    p2: float = 0.0
    # Відносний кут нахилу по осях (градуси) для перспективи
    tilt_x: float = 0.0   # нахил навколо осі X (pitch)
    tilt_y: float = 0.0   # нахил навколо осі Y (roll)

    def dist_coeffs(self) -> np.ndarray:
        """Вектор коефіцієнтів у форматі OpenCV: [k1, k2, p1, p2, k3]."""
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3],
                        dtype=np.float64)

    def to_array(self) -> np.ndarray:
        """Плоский вектор усіх параметрів (для ML-регресії)."""
        return np.array([self.k1, self.k2, self.k3,
                         self.p1, self.p2,
                         self.tilt_x, self.tilt_y], dtype=np.float32)

    @staticmethod
    def from_array(arr: np.ndarray) -> "DistortionParams":
        arr = arr.astype(float)
        return DistortionParams(
            k1=arr[0], k2=arr[1], k3=arr[2],
            p1=arr[3], p2=arr[4],
            tilt_x=arr[5], tilt_y=arr[6],
        )

    @staticmethod
    def random(
        k_range: Tuple[float, float] = (-0.60, 0.30),
        p_range: Tuple[float, float] = (-0.05, 0.05),
        tilt_range: Tuple[float, float] = (-15.0, 15.0),
        rng: np.random.Generator | None = None,
    ) -> "DistortionParams":
        """
        Випадкові параметри спотворення, типові для дрон-камер
        (DJI Mavic / GoPro): переважно barrel, невеликий нахил.
        """
        if rng is None:
            rng = np.random.default_rng()
        lo_k, hi_k = k_range
        lo_p, hi_p = p_range
        lo_t, hi_t = tilt_range
        return DistortionParams(
            k1=rng.uniform(lo_k, hi_k),
            k2=rng.uniform(lo_k / 4, hi_k / 4),
            k3=rng.uniform(lo_k / 8, hi_k / 8),
            p1=rng.uniform(lo_p, hi_p),
            p2=rng.uniform(lo_p, hi_p),
            tilt_x=rng.uniform(lo_t, hi_t),
            tilt_y=rng.uniform(lo_t, hi_t),
        )


def build_camera_matrix(h: int, w: int, fov_deg: float = 70.0) -> np.ndarray:
    """
    Будує матрицю камери K для зображення h×w.
    FOV (поле зору) типового об'єктива БПЛА ~60–80°.
    """
    f = (w / 2.0) / np.tan(np.radians(fov_deg / 2.0))
    cx, cy = w / 2.0, h / 2.0
    return np.array([[f, 0, cx],
                     [0, f, cy],
                     [0, 0,  1]], dtype=np.float64)


def _tilt_homography(h: int, w: int, tilt_x_deg: float, tilt_y_deg: float,
                     K: np.ndarray) -> np.ndarray:
    """
    Гомографія нахилу камери БПЛА: H = K @ R @ K⁻¹.

    Апроксимація чистого обертання (коректна для далекої плоскої сцени).
    При малих кутах (≤15°) похибка незначна.
    """
    tx = np.radians(tilt_x_deg)
    ty = np.radians(tilt_y_deg)

    Rx = np.array([[1,           0,            0],
                   [0,  np.cos(tx), -np.sin(tx)],
                   [0,  np.sin(tx),  np.cos(tx)]], dtype=np.float64)
    Ry = np.array([[ np.cos(ty), 0, np.sin(ty)],
                   [0,           1,           0],
                   [-np.sin(ty), 0, np.cos(ty)]], dtype=np.float64)
    R = Rx @ Ry

    K_inv = np.linalg.inv(K)
    H = K @ R @ K_inv
    return H / H[2, 2]


def apply_distortion(image: np.ndarray, params: DistortionParams,
                     K: np.ndarray | None = None) -> np.ndarray:
    """
    Накладає геометричне спотворення на зображення.

    Порядок:
      1. Радіальне + тангенціальне: для кожного пікселя вихідного (distorted)
         зображення визначаємо відповідний піксель у чистому зображенні через
         cv2.undistortPoints (точна аналітична інверсія дисторсійного полінома).
      2. Перспективне (нахил камери через гомографію).
    """
    h, w = image.shape[:2]
    if K is None:
        K = build_camera_matrix(h, w)

    # --- Радіальне + тангенціальне ---
    # undistortPoints: distorted pixel (x_d, y_d) → undistorted pixel (x_u, y_u)
    # remap(clean, map_x, map_y): distorted[y,x] = clean[map_y[y,x], map_x[y,x]]
    dist = params.dist_coeffs()
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    pts = np.stack([xs.ravel(), ys.ravel()], axis=-1).reshape(-1, 1, 2)
    pts_undist = cv2.undistortPoints(pts, K, dist, P=K)
    map_x = pts_undist[:, 0, 0].reshape(h, w)
    map_y = pts_undist[:, 0, 1].reshape(h, w)
    radtan = cv2.remap(image, map_x, map_y,
                       interpolation=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101)

    # --- Перспективне ---
    if abs(params.tilt_x) > 0.01 or abs(params.tilt_y) > 0.01:
        H = _tilt_homography(h, w, params.tilt_x, params.tilt_y, K)
        result = cv2.warpPerspective(radtan, H, (w, h),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT_101)
    else:
        result = radtan

    return result


def correct_distortion(image: np.ndarray, params: DistortionParams,
                       K: np.ndarray | None = None) -> np.ndarray:
    """
    Корегує геометричне спотворення (зворотня операція до apply_distortion).

    Порядок зворотній:
      1. Зворотня перспективна корекція.
      2. cv2.undistort (радіальне + тангенціальне).
    """
    h, w = image.shape[:2]
    if K is None:
        K = build_camera_matrix(h, w)

    # --- Зворотня перспектива ---
    if abs(params.tilt_x) > 0.01 or abs(params.tilt_y) > 0.01:
        H = _tilt_homography(h, w, params.tilt_x, params.tilt_y, K)
        H_inv = np.linalg.inv(H)
        H_inv = H_inv / H_inv[2, 2]
        image = cv2.warpPerspective(image, H_inv, (w, h),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT_101)

    # --- Радіальне + тангенціальне ---
    dist = params.dist_coeffs()
    corrected = cv2.undistort(image, K, dist, None, K)
    return corrected

