"""Data pipeline tests for the clean CASA-DualStream tree.

Run from the repository root with:

    python models/test_data_pipeline.py
"""
import random
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import casa_transforms as T
from dataset.dataset import Dataset, read_list
from train_CASA import MEAN, STD, make_loader


def _raw_pair(height=32, width=40, seed=0):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (height, width, 6), dtype=np.uint8)
    label = rng.integers(0, 2, (height, width), dtype=np.uint8) * 255
    label[0, 0] = 0
    return image, label


def _write_fixture(root, names):
    for folder in ("A", "B", "label"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    for index, name in enumerate(names):
        pre = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        post = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        mask = np.zeros((48, 64), dtype=np.uint8)
        mask[8:20 + index, 10:30] = 255
        cv2.imwrite(str(root / "A" / name), pre)
        cv2.imwrite(str(root / "B" / name), post)
        cv2.imwrite(str(root / "label" / name), mask)


def test_transforms_are_synchronous():
    image, label = _raw_pair()
    scaled = T.Scale(64, 48)(image, label)
    assert scaled[0].shape == (48, 64, 6) and scaled[1].shape == (48, 64)
    assert set(np.unique(scaled[1])).issubset({0, 255})

    normalized = T.Normalize(MEAN, STD)(image, label)
    assert normalized[0].dtype == np.float32 and normalized[1].dtype == np.float32
    assert set(np.unique(normalized[1])).issubset({0.0, 1.0})
    assert normalized[0].shape == image.shape

    tensor = T.ToTensor()(*normalized)
    assert tensor[0].shape == (6, 32, 40) and tensor[0].dtype == torch.float32
    assert tensor[1].shape == (1, 32, 40) and tensor[1].dtype == torch.long
    assert torch.isfinite(tensor[0]).all()

    original_random = random.random
    try:
        random.random = lambda: 0.0
        exchanged = T.RandomExchange()(image, label)[0]
        assert np.array_equal(exchanged[:, :, :3], image[:, :, 3:6])
        assert np.array_equal(exchanged[:, :, 3:6], image[:, :, :3])
        flipped = T.RandomFlip()(image, label)
        assert np.array_equal(flipped[0], image[::-1, ::-1])
        assert np.array_equal(flipped[1], label[::-1, ::-1])
        random.seed(0)
        rotated = T.RandomRotate90()(image, label)
        k = random.Random(0).randrange(4)
        assert np.array_equal(rotated[0], np.rot90(image, k))
        assert np.array_equal(rotated[1], np.rot90(label, k))
    finally:
        random.random = original_random


def test_raw_dataset_and_loader():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        names = ["a.png", "b.png", "c.png"]
        _write_fixture(root, names)
        (root / "list").mkdir()
        (root / "list" / "val.txt").write_text(
            "\n".join([names[0], "", names[1], names[2]]) + "\n", encoding="utf-8")

        assert read_list(str(root / "list" / "val.txt")) == names
        transform = T.Compose([
            T.Scale(256, 256), T.Normalize(MEAN, STD), T.ToTensor()])
        dataset = Dataset(str(root), str(root / "list" / "val.txt"), transform)
        assert len(dataset) == 3
        image, label = dataset[0]
        assert image.shape == (6, 256, 256) and image.dtype == torch.float32
        assert label.shape == (1, 256, 256) and label.dtype == torch.long
        assert set(torch.unique(label).tolist()).issubset({0, 1})
        assert torch.isfinite(image).all()

        loader = make_loader(root, "val", batch_size=2, workers=0, seed=9)
        images, labels = next(iter(loader))
        assert images.shape == (2, 6, 256, 256) and labels.shape == (2, 1, 256, 256)
        assert torch.isfinite(images).all()


if __name__ == "__main__":
    test_transforms_are_synchronous()
    test_raw_dataset_and_loader()
    print("CASA-DualStream data pipeline tests PASS")
