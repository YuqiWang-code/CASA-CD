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
from train_CASA import DATA_PROTOCOL, MEAN, STD, make_loader, write_augmentation_report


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
        horizontal = T.RandomFlipH()(image, label)
        assert np.array_equal(horizontal[0], image[:, ::-1])
        assert np.array_equal(horizontal[1], label[:, ::-1])
        vertical = T.RandomFlipV()(image, label)
        assert np.array_equal(vertical[0], image[::-1])
        assert np.array_equal(vertical[1], label[::-1])
    finally:
        random.random = original_random


def _photometric_manual(date, gamma, brightness, contrast, saturation):
    result = date.astype(np.float32) / 255.0
    result = np.clip(np.power(result, gamma), 0.0, 1.0)
    result = np.clip(result + brightness, 0.0, 1.0)
    mean = float(result.mean())
    result = np.clip((result - mean) * contrast + mean, 0.0, 1.0)
    if saturation is not None:
        luma = (0.299 * result[:, :, 0:1] + 0.587 * result[:, :, 1:2]
                + 0.114 * result[:, :, 2:3])
        result = np.clip(luma + saturation * (result - luma), 0.0, 1.0)
    return result.astype(np.float32)


def test_photometric_augmentations():
    image, label = _raw_pair(48, 64, seed=5)
    original_uniform = random.uniform
    try:
        values = iter([1.0, 0.1, 1.2, 0.9])
        random.uniform = lambda low, high: next(values)
        shared, shared_label = T.SharedPhotometric()(image, label)
        pre_manual = _photometric_manual(image[:, :, :3], 1.0, 0.1, 1.2, 0.9)
        post_manual = _photometric_manual(image[:, :, 3:6], 1.0, 0.1, 1.2, 0.9)
        expected = np.concatenate((pre_manual, post_manual), axis=2)
        assert shared.dtype == np.float32 and shared.shape == image.shape
        assert shared.min() >= 0.0 and shared.max() <= 1.0
        assert np.allclose(shared, expected, atol=1e-6)
        assert np.array_equal(shared_label, label)

        identical = np.concatenate(
            (image[:, :, :3], image[:, :, :3]), axis=2)
        values = iter([0.95, 0.05, 1.1, 1.05, -0.05, 0.9])
        random.uniform = lambda low, high: next(values)
        independent = T.IndependentPhotometric()(identical, label)[0]
        pre_manual = _photometric_manual(
            identical[:, :, :3], 0.95, 0.05, 1.1, None)
        post_manual = _photometric_manual(
            identical[:, :, 3:6], 1.05, -0.05, 0.9, None)
        expected = np.concatenate((pre_manual, post_manual), axis=2)
        assert independent.shape == identical.shape
        assert independent.min() >= 0.0 and independent.max() <= 1.0
        assert np.allclose(independent, expected, atol=1e-6)
        assert not np.allclose(independent[:, :, :3],
                               independent[:, :, 3:6])
        normalized = T.Normalize(MEAN, STD)(shared, label)
        assert np.isfinite(normalized[0]).all()
        assert set(np.unique(normalized[1])).issubset({0.0, 1.0})
    finally:
        random.uniform = original_uniform

    # Distribution-free bounds and shape for random draws in both dates.
    random.seed(17)
    out_shared, lab = T.SharedPhotometric()(image, label)
    assert out_shared.shape == image.shape and np.array_equal(lab, label)
    assert out_shared.min() >= 0.0 and out_shared.max() <= 1.0
    random.seed(18)
    out_independent, lab = T.IndependentPhotometric()(image, label)
    assert out_independent.shape == image.shape and np.array_equal(lab, label)
    assert out_independent.min() >= 0.0 and out_independent.max() <= 1.0


def test_crop_augmentations():
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, (256, 256, 6), dtype=np.uint8)
    label = np.zeros((256, 256), dtype=np.uint8)
    label[10:12, 10:12] = 255        # area 4: small changed object
    label[100:140, 100:140] = 255    # area 1600: large changed object

    original_uniform = random.uniform
    original_randint = random.randint
    original_choices = random.choices
    try:
        # Aug-3: deterministic 0.8 scale, top-left crop, 205 -> 256 resize.
        random.uniform = lambda low, high: 0.8
        random.randint = lambda low, high: low
        zoom = T.ZoomRandomCrop()
        zoomed = zoom(image, label)
        expected = cv2.resize(
            image[:205, :205], (256, 256), interpolation=cv2.INTER_LINEAR)
        expected_label = cv2.resize(
            label[:205, :205], (256, 256), interpolation=cv2.INTER_NEAREST)
        assert zoomed[0].shape == (256, 256, 6)
        assert np.array_equal(zoomed[0], expected)
        assert np.array_equal(zoomed[1], expected_label)
        assert zoom.last["crop_size"] == 205

        # Aug-4: deterministic selection of the small component and window.
        random.randint = lambda low, high: low
        random.choices = lambda pool, weights, k: [min(
            pool, key=lambda item: item["area"])]
        small = T.SmallObjectCenterCrop()
        cropped = small(image, label)
        assert cropped[0].shape == (256, 256, 6)
        assert cropped[1].shape == (256, 256)
        assert set(np.unique(cropped[1])).issubset({0, 255})
        assert small.last["branch"] == "small"
        assert small.last["component_area"] == 4
        assert small.last["window"] == 128
        assert (cropped[1] > 0).any()

        # Fallback when no 1..32px component exists.
        large_only = np.zeros((256, 256), dtype=np.uint8)
        large_only[80:120, 80:120] = 255
        fallback = T.SmallObjectCenterCrop()
        fallback(image, large_only)
        assert fallback.last["branch"] == "fallback"
        assert fallback.last["component_area"] == 1600

        # Empty mask: identity, not resized.
        empty_label = np.zeros((256, 256), dtype=np.uint8)
        empty = T.SmallObjectCenterCrop()
        unchanged = empty(image, empty_label)
        assert unchanged[0] is image and unchanged[1] is empty_label
        assert empty.last == {"branch": "empty"}
    finally:
        random.uniform = original_uniform
        random.randint = original_randint
        random.choices = original_choices

    # Mutually exclusive branch selection (exactly one of the branch classes).
    crop = T.CropBranch()
    crop.small = lambda img, lab: [img, lab]
    crop.zoom = lambda img, lab: [img, lab]
    photo = T.PhotoBranch()
    photo.shared = lambda img, lab: [img, lab]
    photo.independent = lambda img, lab: [img, lab]
    original_random = random.random
    try:
        for value in (0.10, 0.30, 0.80):
            random.random = lambda value=value: value
            crop(image, label)
        assert crop.counts == {
            "small": 1, "fallback": 0, "empty": 0, "zoom": 1, "none": 1}
        # The Aug-4 draw must report the actual small-object outcome rather
        # than collapsing fallback/empty into "small".
        class StubSmall(object):
            def __init__(self, branch):
                self.last = {"branch": branch}

            def __call__(self, img, lab):
                return [img, lab]

        crop = T.CropBranch()
        crop.zoom = lambda img, lab: [img, lab]
        random.random = lambda: 0.10
        for branch in ("fallback", "empty"):
            crop.small = StubSmall(branch)
            crop(image, label)
        crop.small = StubSmall("small")
        crop(image, label)
        assert crop.counts == {
            "small": 1, "fallback": 1, "empty": 1, "zoom": 0, "none": 0}
        crop = T.CropBranch()
        crop.small = lambda img, lab: [img, lab]
        crop.zoom = lambda img, lab: [img, lab]
        for value in (0.10, 0.60, 0.90):
            random.random = lambda value=value: value
            photo(image, label)
        assert photo.counts == {"shared": 1, "independent": 1, "none": 1}
    finally:
        random.random = original_random

    for probabilities in ((0.6, 0.5), (-0.1, 0.2)):
        try:
            T.CropBranch(small_probability=probabilities[0],
                         zoom_probability=probabilities[1])
        except ValueError:
            pass
        else:
            raise AssertionError("invalid crop probabilities accepted")
        try:
            T.PhotoBranch(shared_probability=probabilities[0],
                          independent_probability=probabilities[1])
        except ValueError:
            pass
        else:
            raise AssertionError("invalid photometric probabilities accepted")


def test_raw_dataset_and_loader():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        names = ["a.png", "b.png", "c.png"]
        _write_fixture(root, names)
        (root / "list").mkdir()
        (root / "list" / "val.txt").write_text(
            "\n".join([names[0], "", names[1], names[2]]) + "\n", encoding="utf-8")
        (root / "list" / "train.txt").write_text(
            "\n".join(names) + "\n", encoding="utf-8")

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
        val_names = [type(t).__name__
                     for t in loader.dataset.transform.transforms]
        assert val_names == ["Scale", "Normalize", "ToTensor"]

        train_loader = make_loader(root, "train", batch_size=2, workers=0, seed=11)
        train_names = [type(t).__name__
                       for t in train_loader.dataset.transform.transforms]
        assert train_names == [
            "Scale", "CropBranch", "RandomFlipH", "RandomFlipV",
            "RandomRotate90", "RandomExchange", "PhotoBranch",
            "Normalize", "ToTensor"]
        train_images, train_labels = next(iter(train_loader))
        assert train_images.shape == (2, 6, 256, 256)
        assert train_labels.shape == (2, 1, 256, 256)
        assert torch.isfinite(train_images).all()
        assert set(torch.unique(train_labels).tolist()).issubset({0, 1})

        tracked_loader = make_loader(
            root, "train", batch_size=2, workers=0, seed=12, track_branches=True)
        tracked_images, tracked_labels, crop_tags, photo_tags = next(iter(tracked_loader))
        assert tracked_images.shape == (2, 6, 256, 256)
        assert tracked_labels.shape == (2, 1, 256, 256)
        assert set(crop_tags).issubset({"small", "fallback", "empty", "zoom", "none"})
        assert set(photo_tags).issubset({"shared", "independent", "none"})


def test_protocol_defaults_and_report():
    defaults = T.AUGMENTATION_DEFAULTS
    for key, value in defaults.items():
        assert DATA_PROTOCOL[key] == value, key
    assert DATA_PROTOCOL["augmentation_version"] == "run3_v1"
    assert DATA_PROTOCOL["crop_branch"] == "mutually_exclusive"
    assert DATA_PROTOCOL["photometric_branch"] == "mutually_exclusive"

    crop = T.CropBranch()
    assert crop.small_probability == defaults["small_object_crop_p"]
    assert crop.zoom_probability == defaults["zoom_crop_p"]
    photo = T.PhotoBranch()
    assert photo.shared_probability == defaults["photometric_shared_p"]
    assert photo.independent_probability == defaults["photometric_independent_p"]

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "augmentation_report.json"
        counts = {
            "crop": {"small": 2, "fallback": 1, "empty": 2, "zoom": 2, "none": 3},
            "photo": {"shared": 5, "independent": 3, "none": 2},
        }
        report = write_augmentation_report(path, counts, 10)
        assert report["counted_samples"] == 10
        assert report["scope"] == "cumulative"
        assert report["configured"] == defaults
        assert report["crop_counts"] == counts["crop"]
        assert report["photo_counts"] == counts["photo"]
        assert report["crop_ratios"]["small"] == 0.2
        assert report["crop_ratios"]["fallback"] == 0.1
        assert report["crop_ratios"]["empty"] == 0.2
        assert report["photo_ratios"]["none"] == 0.2
        assert report["totals"] == {"crop": 10, "photo": 10}
        assert path.is_file()
        try:
            write_augmentation_report(
                path, {"crop": {"small": 2, "fallback": 1, "empty": 2,
                                "zoom": 2, "none": 2},
                       "photo": counts["photo"]}, 10)
        except ValueError:
            pass
        else:
            raise AssertionError("mismatched augmentation counts accepted")


if __name__ == "__main__":
    test_transforms_are_synchronous()
    test_photometric_augmentations()
    test_crop_augmentations()
    test_raw_dataset_and_loader()
    test_protocol_defaults_and_report()
    print("CASA-DualStream Run3 data pipeline tests PASS")
