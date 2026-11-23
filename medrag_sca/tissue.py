"""Source-anchored region masks {CSF, WM, GM, Core, Edema}.

Normal tissue comes from a three-class Gaussian mixture on the brain intensities, with the
classes named by the known contrast ordering of the sequence. Tumor core and edema come
from a BraTS label map (1 necrosis, 2 edema, 3 enhancing tumor) when one is given.
A MedSAM model can replace this through the `segmenter` argument of the pipeline.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# dark -> bright order of (CSF, GM, WM) in each sequence
ORDER = {
    "t1n": ("CSF", "GM", "WM"),
    "t1c": ("CSF", "GM", "WM"),
    "t1": ("CSF", "GM", "WM"),
    "t2w": ("WM", "GM", "CSF"),
    "t2": ("WM", "GM", "CSF"),
    "t2f": ("CSF", "WM", "GM"),
    "flair": ("CSF", "WM", "GM"),
    "pd": ("WM", "GM", "CSF"),
}


def dilate(mask: np.ndarray, size: int = 5) -> np.ndarray:
    return ndimage.binary_dilation(mask, structure=np.ones((size, size), bool))


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def tissue_masks(image: np.ndarray, modality: str, seg: np.ndarray | None = None, seed: int = 0) -> dict[str, np.ndarray]:
    from sklearn.mixture import GaussianMixture

    brain = ndimage.binary_fill_holes(image > 1e-3)
    core = np.isin(seg, (1, 3)) if seg is not None else np.zeros_like(brain)
    edema = (seg == 2) if seg is not None else np.zeros_like(brain)
    normal = brain & ~dilate(core | edema, 3)
    masks = {"CSF": np.zeros_like(brain), "WM": np.zeros_like(brain), "GM": np.zeros_like(brain),
             "Core": core & brain, "Edema": edema & brain}
    values = image[normal].reshape(-1, 1)
    if len(values) >= 30:
        gmm = GaussianMixture(3, random_state=seed).fit(values)
        labels = gmm.predict(values)
        rank = np.argsort(np.argsort(gmm.means_.ravel()))       # component -> dark/mid/bright index
        names = ORDER[modality.lower()]
        for comp in range(3):
            m = np.zeros_like(brain)
            m[normal] = labels == comp
            masks[names[rank[comp]]] = m
    return masks
