"""
PyTorch Dataset для задачі корекції геометричних спотворень.

Очікувана структура data/:
    data/
        raw/          *.jpg  — оригінальні повнорозмірні знімки VisDrone
        distorted/    *.jpg  — ті самі кадри зі згенерованими спотвореннями
        params.npy           — (N, 7) float32 вектори параметрів

Для підготовки даних використовуйте:
    python scripts/prepare_data.py --step all

Кожен зразок: (distorted_tensor, clean_tensor, params_tensor).
Resize до фіксованого img_size виконується трансформацією on-the-fly.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms


# ---------------------------------------------------------------------------
# Утиліти для калібрування (не залежать від джерела даних)
# ---------------------------------------------------------------------------

def generate_checkerboard(h: int = 512, w: int = 512,
                           squares: int = 10) -> np.ndarray:
    """Шахова дошка для класичного калібрування."""
    sq_h = h // squares
    sq_w = w // squares
    img = np.zeros((h, w), dtype=np.uint8)
    for i in range(squares):
        for j in range(squares):
            if (i + j) % 2 == 0:
                img[i * sq_h:(i + 1) * sq_h, j * sq_w:(j + 1) * sq_w] = 255
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def generate_grid(h: int = 512, w: int = 512,
                  step: int = 32, thickness: int = 1) -> np.ndarray:
    """Рівномірна сітка для візуалізації спотворень."""
    img = np.ones((h, w, 3), dtype=np.uint8) * 255
    for x in range(0, w, step):
        cv2.line(img, (x, 0), (x, h - 1), (0, 0, 0), thickness)
    for y in range(0, h, step):
        cv2.line(img, (0, y), (w - 1, y), (0, 0, 0), thickness)
    return img


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class DistortionDataset(Dataset):
    """
    Dataset пар (distorted, clean) для тренування CNN-регресора.

    Чисті зображення = оригінальні повнорозмірні знімки (data/raw/).
    Спотворені = ті ж кадри з синтетичним спотворенням (data/distorted/).
    Resize до img_size виконується трансформацією on-the-fly.

    Args:
        data_dir:   шлях до папки з raw/, distorted/, params.npy
        split:      'train' | 'val' | 'test'
        val_ratio:  частка валідаційних зразків (default 0.1)
        test_ratio: частка тестових зразків (default 0.1)
        seed:       seed для відтворюваної розбивки
        transform:  torchvision-трансформація (застосовується до обох зображень)
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
        transform: Optional[Callable] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.transform = transform

        clean_paths = sorted((self.data_dir / "raw").glob("*.jpg"))
        dist_paths  = sorted((self.data_dir / "distorted").glob("*.jpg"))
        params      = np.load(str(self.data_dir / "params.npy"))

        if not clean_paths:
            raise FileNotFoundError(
                f"Оригінальні знімки не знайдено у {self.data_dir / 'raw'}.\n"
                "Запустіть: python scripts/prepare_data.py --step all"
            )
        if not dist_paths:
            raise FileNotFoundError(
                f"Спотворені знімки не знайдено у {self.data_dir / 'distorted'}.\n"
                "Запустіть: python scripts/prepare_data.py --step distort"
            )

        assert len(clean_paths) == len(dist_paths) == len(params), (
            f"Кількість файлів не збігається: "
            f"raw={len(clean_paths)}, distorted={len(dist_paths)}, "
            f"params={len(params)}"
        )

        n = len(clean_paths)
        indices = list(range(n))
        rng = random.Random(seed)
        rng.shuffle(indices)

        n_test = int(n * test_ratio)
        n_val  = int(n * val_ratio)
        split_map = {
            "test":  indices[:n_test],
            "val":   indices[n_test:n_test + n_val],
            "train": indices[n_test + n_val:],
        }
        if split not in split_map:
            raise ValueError(f"split має бути одним з: {list(split_map)}")
        chosen = split_map[split]

        self.clean_paths = [clean_paths[i] for i in chosen]
        self.dist_paths  = [dist_paths[i]  for i in chosen]
        self.params      = params[chosen]

        self._to_tensor = transforms.ToTensor()

    def __len__(self) -> int:
        return len(self.clean_paths)

    def __getitem__(self, idx: int):
        clean = cv2.cvtColor(
            cv2.imread(str(self.clean_paths[idx])), cv2.COLOR_BGR2RGB)
        dist  = cv2.cvtColor(
            cv2.imread(str(self.dist_paths[idx])),  cv2.COLOR_BGR2RGB)
        params = torch.tensor(self.params[idx], dtype=torch.float32)

        if self.transform is not None:
            clean = self.transform(clean)
            dist  = self.transform(dist)
        else:
            clean = self._to_tensor(clean)
            dist  = self._to_tensor(dist)

        return dist, clean, params

    def info(self) -> str:
        h, w = cv2.imread(str(self.clean_paths[0])).shape[:2]
        return (f"DistortionDataset | n={len(self)} | "
                f"raw={self.clean_paths[0].parent} | "
                f"distorted={self.dist_paths[0].parent} | "
                f"frame={w}×{h}")
