"""
Підготовка датасету VisDrone для задачі корекції геометричних спотворень.

Кроки:
  1. Завантаження повнорозмірних знімків VisDrone (data/raw/)
  2. Накладання синтетичних спотворень → data/distorted/ (той самий розмір)

Використання:
    python scripts/prepare_data.py --step all
    python scripts/prepare_data.py --step download
    python scripts/prepare_data.py --step distort
    python scripts/prepare_data.py --source ucmerced  # якщо VisDrone недоступний
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# ---------- шляхи ----------
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR     = ROOT / "data" / "raw"
DIST_DIR    = ROOT / "data" / "distorted"
PARAMS_PATH = ROOT / "data" / "params.npy"


# ============================================================
#  КРОК 1 — Завантаження
# ============================================================

UCMERCED_URL = (
    "http://weegee.vision.ucmerced.edu/datasets/UCMerced_LandUse.zip"
)
KAGGLE_DATASET = "marquis03/visdrone"


def step_download(source: str = "visdrone", force: bool = False) -> None:
    """
    Завантажує повнорозмірні знімки до data/raw/.

    Args:
        source: 'visdrone' (HuggingFace) | 'kaggle' | 'ucmerced'
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    existing = list(RAW_DIR.rglob("*.jpg")) + list(RAW_DIR.rglob("*.png"))
    if existing and not force:
        print(f"[skip] Вже знайдено {len(existing)} зображень у {RAW_DIR}")
        print("  Додайте --force щоб перезавантажити.")
        return

    if source == "kaggle":
        _download_kaggle()
    elif source == "ucmerced":
        _download_ucmerced()
    else:
        _download_visdrone_gdrive()

    imgs = list(RAW_DIR.rglob("*.jpg")) + list(RAW_DIR.rglob("*.png"))
    print(f"\nГотово. Знайдено {len(imgs)} зображень у {RAW_DIR}")


def _download_visdrone_gdrive() -> None:
    """
    Завантажує VisDrone-DET2019 через HuggingFace datasets (стрімінг).
    Не потребує реєстрації або токена.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Встановлюємо datasets...")
        subprocess.run([sys.executable, "-m", "pip", "install", "datasets", "-q"],
                       check=True)
        from datasets import load_dataset

    n_download = 3000
    print(f"Завантаження VisDrone2019-DET з HuggingFace (train split, {n_download} знімків)...")
    print("  Джерело: Voxel51/VisDrone2019-DET (стрімінг, без реєстрації)\n")

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(
        "Voxel51/VisDrone2019-DET",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    for i, sample in enumerate(tqdm(ds, total=n_download, unit="img")):
        if i >= n_download:
            break
        img_pil = sample["image"]
        img_np = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(RAW_DIR / f"{i:06d}.jpg"), img_np)


def _download_kaggle() -> None:
    """Завантажує VisDrone через Kaggle API."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("""
╔══════════════════════════════════════════════════════════════╗
║  Kaggle token не знайдено.                                   ║
║  1. kaggle.com → Settings → API → Create New Token          ║
║  2. mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json         ║
║  3. chmod 600 ~/.kaggle/kaggle.json                          ║
║  Або запустіть без Kaggle:                                   ║
║    python scripts/prepare_data.py --source visdrone          ║
╚══════════════════════════════════════════════════════════════╝
""")
        sys.exit(1)

    print(f"Завантаження {KAGGLE_DATASET} через Kaggle API...")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET,
         "-p", str(RAW_DIR), "--unzip"],
        check=True,
    )
    for z in RAW_DIR.rglob("*.zip"):
        _unzip(z)


def _download_ucmerced() -> None:
    """Завантажує UC Merced Land Use Dataset (прямий HTTP)."""
    import urllib.request
    zip_path = RAW_DIR / "UCMerced_LandUse.zip"
    print(f"Завантаження UC Merced Land Use Dataset (~318 MB)...")
    print(f"  URL: {UCMERCED_URL}")

    def _progress(count, block, total):
        pct = min(100, count * block * 100 // total)
        print(f"\r  {pct}%", end="", flush=True)

    urllib.request.urlretrieve(UCMERCED_URL, str(zip_path), _progress)
    print()
    _unzip(zip_path)


def _unzip(zip_path: Path) -> None:
    if not zip_path.exists():
        print(f"[WARN] Файл не знайдено: {zip_path}")
        return
    print(f"  Розпаковуємо {zip_path.name}...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(zip_path.parent)
    zip_path.unlink()


# ============================================================
#  КРОК 2 — Накладання спотворень на повнорозмірні знімки
# ============================================================

def step_distort(
    k_range: tuple = (-0.60, 0.30),
    p_range: tuple = (-0.05, 0.05),
    tilt_range: tuple = (-15.0, 15.0),
    seed: int = 42,
    force: bool = False,
) -> None:
    """
    Для кожного знімка з data/raw/ генерує синтетичне спотворення
    та зберігає результат у data/distorted/ з тим самим розміром.

    Параметри підібрані під реальні дрон-камери (DJI Mavic / GoPro):
      k1 ∈ [-0.30, +0.10]  — переважно barrel, невеликий pincushion
      p1,p2 ∈ [-0.03, 0.03] — тангенціальне
      tilt ∈ [-8°, 8°]      — нахил БПЛА

    Вихід:
        data/distorted/XXXXXX.jpg  — повнорозмірні спотворені знімки
        data/params.npy            — (N, 7) float32 вектори параметрів
    """
    sys.path.insert(0, str(ROOT / "src"))
    from distortion import (DistortionParams, apply_distortion,
                             build_camera_matrix)

    raw_paths = sorted(RAW_DIR.glob("*.jpg")) + sorted(RAW_DIR.glob("*.png"))
    if not raw_paths:
        print(f"[ERROR] Зображення не знайдено у {RAW_DIR}")
        print("  Спочатку виконайте: python scripts/prepare_data.py --step download")
        sys.exit(1)

    DIST_DIR.mkdir(parents=True, exist_ok=True)

    # Перевіряємо, чи вже є результат
    if not force and PARAMS_PATH.exists():
        existing = list(DIST_DIR.glob("*.jpg")) + list(DIST_DIR.glob("*.png"))
        if len(existing) == len(raw_paths):
            print(f"[skip] Вже є {len(existing)} спотворених знімків у {DIST_DIR}")
            print("  Додайте --force щоб перегенерувати.")
            return

    print(f"Накладання спотворень на {len(raw_paths)} повнорозмірних знімків...")
    rng = np.random.default_rng(seed)
    all_params = np.zeros((len(raw_paths), 7), dtype=np.float32)

    for i, img_path in enumerate(tqdm(raw_paths)):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Не вдалося прочитати {img_path}")
            continue

        h, w = img.shape[:2]
        K = build_camera_matrix(h, w)

        params = DistortionParams.random(
            k_range=k_range, p_range=p_range,
            tilt_range=tilt_range, rng=rng
        )
        distorted = apply_distortion(img, params, K)

        # Зберігаємо з тим самим іменем що й оригінал
        out_name = img_path.stem + ".jpg"
        cv2.imwrite(str(DIST_DIR / out_name), distorted,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        all_params[i] = params.to_array()

    np.save(str(PARAMS_PATH), all_params)
    print(f"\nЗбережено параметри → {PARAMS_PATH}")

    # Перевіряємо розміри
    sample_raw  = cv2.imread(str(raw_paths[0]))
    sample_dist = cv2.imread(str(DIST_DIR / (raw_paths[0].stem + ".jpg")))
    print(f"Розмір raw:       {sample_raw.shape[1]}×{sample_raw.shape[0]}")
    print(f"Розмір distorted: {sample_dist.shape[1]}×{sample_dist.shape[0]}")
    print(f"Готово. {len(raw_paths)} пар (raw ↔ distorted), розмір збережено.")


# ============================================================
#  CLI
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Підготовка датасету для корекції геометричних спотворень."
    )
    parser.add_argument(
        "--step",
        choices=["download", "distort", "all"],
        default="all",
        help="Який крок виконати (default: all)",
    )
    parser.add_argument(
        "--source",
        choices=["visdrone", "kaggle", "ucmerced"],
        default="visdrone",
        help="Джерело даних: visdrone (HuggingFace, без реєстрації) | kaggle | ucmerced (default: visdrone)",
    )
    parser.add_argument("--force", action="store_true",
                        help="Перезаписати наявні дані")
    args = parser.parse_args()

    if args.step in ("download", "all"):
        step_download(source=args.source, force=args.force)

    if args.step in ("distort", "all"):
        step_distort(force=args.force)


if __name__ == "__main__":
    main()
