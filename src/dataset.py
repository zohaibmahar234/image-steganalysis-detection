"""
ALASKA2 steganalysis: split by image id (a clean photo and its 3
steganographic versions must stay on the same side of the split, or the
model can cheat by recognizing the cover image instead of the hidden data),
load JPEGs without any re-encoding or resizing (both would destroy the
subtle traces steganography leaves), and the only safe augmentations are
flips and 90-degree rotations.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CLASSES = ["Cover", "JMiPOD", "JUNIWARD", "UERD"]


def split_by_id(image_ids: list[str], test_fraction: float = 0.1, seed: int = 0):
    """A cover image and its 3 stego versions share one id and must never be
    split across train/test.
    """
    ids = sorted(set(image_ids))
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_test = max(1, int(len(ids) * test_fraction))
    return set(ids[n_test:]), set(ids[:n_test])


def load_image_no_reencode(path: Path) -> np.ndarray:
    """No resizing, no re-saving as JPEG — either would wipe out the fine
    pixel-level traces steganography leaves.
    """
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0


def safe_augment(arr: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Flips and 90-degree rotations only — anything else (resize, blur,
    color jitter) can destroy or alter the steganographic signal itself.
    """
    arr = np.rot90(arr, rng.randint(0, 4)).copy()
    if rng.random() < 0.5:
        arr = arr[:, ::-1].copy()
    if rng.random() < 0.5:
        arr = arr[::-1, :].copy()
    return arr


class Alaska2Dataset(Dataset):
    """root/Cover/*.jpg, root/JMiPOD/*.jpg, root/JUNIWARD/*.jpg, root/UERD/*.jpg
    all sharing the same filenames across the 4 folders.
    """

    def __init__(self, root: Path, image_ids: set[str], train: bool, seed: int = 0):
        self.root = Path(root)
        self.samples = [(cls_idx, img_id)
                         for img_id in sorted(image_ids)
                         for cls_idx in range(len(CLASSES))]
        self.train = train
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i: int):
        cls_idx, img_id = self.samples[i]
        path = self.root / CLASSES[cls_idx] / img_id
        arr = load_image_no_reencode(path)
        if self.train:
            arr = safe_augment(arr, self.rng)
        x = torch.from_numpy(arr.transpose(2, 0, 1)).float()
        return x, cls_idx, img_id


def make_synthetic_dataset(n_ids: int = 200, size: int = 64, seed: int = 0):
    """Synthetic 'cover' images plus 3 fake 'stego' versions that each hide a
    tiny, class-specific additive pattern in a few pixels — faint enough that
    a real classifier has to actually learn to find it, not just threshold
    brightness. This checks the id-split, loader, and AUC-by-quality code
    without downloading ALASKA2 (and its real traces, which need real JPEGs).
    """
    rng = np.random.RandomState(seed)
    covers = rng.rand(n_ids, size, size, 3).astype(np.float32)
    # 3 classes, each with a different faint per-pixel signature + a shared
    # per-image "quality" bucket, so the model can also be scored per quality
    patterns = rng.randn(3, size, size, 3).astype(np.float32) * 0.03
    qualities = rng.choice([75, 90, 95], size=n_ids)
    images = {cls: [] for cls in CLASSES}
    for i in range(n_ids):
        images["Cover"].append(covers[i])
        for k, cls in enumerate(CLASSES[1:]):
            stego = np.clip(covers[i] + patterns[k], 0, 1)
            images[cls].append(stego)
    ids = [f"{i:05d}.jpg" for i in range(n_ids)]
    return images, ids, qualities


class InMemoryAlaska2Dataset(Dataset):
    def __init__(self, images: dict, ids: list[str], id_set: set[str], train: bool, seed: int = 0):
        self.images = images
        self.id_to_idx = {img_id: i for i, img_id in enumerate(ids)}
        self.samples = [(cls_idx, img_id)
                         for img_id in sorted(id_set)
                         for cls_idx in range(len(CLASSES))]
        self.train = train
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i: int):
        cls_idx, img_id = self.samples[i]
        idx = self.id_to_idx[img_id]
        arr = self.images[CLASSES[cls_idx]][idx]
        if self.train:
            arr = safe_augment(arr, self.rng)
        x = torch.from_numpy(arr.transpose(2, 0, 1).copy()).float()
        return x, cls_idx, img_id
