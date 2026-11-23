"""Loading 2-D slices (NIfTI, .npy, PNG), normalization and image metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_slice(path: str | Path, index: int | None = None, normalize: bool = True) -> np.ndarray:
    """An axial slice as float32; NIfTI volumes default to the middle slice."""
    path = Path(path)
    name = path.name.lower()
    if name.endswith((".nii", ".nii.gz")):
        import nibabel as nib
        vol = nib.load(str(path)).get_fdata()
        x = vol[:, :, vol.shape[2] // 2 if index is None else index]
        x = np.rot90(x)
    elif name.endswith(".npy"):
        x = np.load(path)
        x = x[index] if x.ndim == 3 and index is not None else x
    else:
        from PIL import Image
        x = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    x = x.astype(np.float32)
    return normalize_slice(x) if normalize else x


def load_label(path: str | Path, index: int | None = None) -> np.ndarray:
    return np.rint(load_slice(path, index, normalize=False)).astype(np.uint8)


def normalize_slice(x: np.ndarray) -> np.ndarray:
    """Clip at the 99.5th percentile of brain intensities and scale to [0, 1]."""
    fg = x[x > 0]
    if fg.size == 0:
        return np.zeros_like(x)
    return np.clip(x / np.percentile(fg, 99.5), 0, 1).astype(np.float32)


def save_png(image: np.ndarray, path: str | Path) -> None:
    from PIL import Image
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)).save(path)


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    from skimage.metrics import peak_signal_noise_ratio
    return float(peak_signal_noise_ratio(target, pred, data_range=1.0))


def ssim(pred: np.ndarray, target: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(target, pred, data_range=1.0))
