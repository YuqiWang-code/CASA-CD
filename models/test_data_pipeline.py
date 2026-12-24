"""Data pipeline tests for the CASA-DualStream Run7 tree.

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
from train_CASA import (
    DATA_PROTOCOL,
    MEAN,
    STD,
    make_loader,
    read_augmentation_report,
    write_augmentation_report,
)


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
    label[100:120, 100:120] = 255       # eligible component, area 400
    label[10:18, 10:18] = 255           # ineligible small component, area 64

    original_uniform = random.uniform
    original_randint = random.randint
    original_choice = random.choice
    original_randrange = random.randrange
    try:
        # Aug-3: dataset-configured scale is mandatory and deterministic.
        try:
            T.ZoomRandomCrop()
        except ValueError:
            pass
        else:
            raise AssertionError("ZoomRandomCrop accepted missing scale bounds")
        random.uniform = lambda low, high: 0.8
        random.randint = lambda low, high: low
        zoom = T.ZoomRandomCrop(output_size=256, scale_min=0.8, scale_max=0.8)
        zoomed = zoom(image, label)
        expected = cv2.resize(
            image[:205, :205], (256, 256), interpolation=cv2.INTER_LINEAR)
        expected_label = cv2.resize(
            label[:205, :205], (256, 256), interpolation=cv2.INTER_NEAREST)
        assert zoomed[0].shape == (256, 256, 6)
        assert np.array_equal(zoomed[0], expected)
        assert np.array_equal(zoomed[1], expected_label)
        assert zoom.last["crop_size"] == 205
        assert zoom.last["scale"] == 0.8
        assert zoom.last["top"] == 0 and zoom.last["left"] == 0

        # Run5 SYSU foreground-point crop: draw one changed pixel uniformly,
        # then a window in [144, 200] with offset jitter up to floor(L/8).
        random.randint = lambda low, high: low
        random.randrange = lambda stop: stop - 1
        foreground = T.ForegroundPointCrop()
        foreground_hit = foreground(image, label)
        # Last foreground pixel in row-major order is (119, 119).
        assert foreground.last["branch"] == "hit"
        assert foreground.last["window"] == 144
        assert foreground.last["point_x"] == 119
        assert foreground.last["point_y"] == 119
        assert foreground.last["jitter_x"] == -18
        assert foreground.last["jitter_y"] == -18
        assert foreground.last["top"] == 29 and foreground.last["left"] == 29
        assert foreground.last["point_inside"] is True
        assert foreground.last["component_area"] == 464
        manual_img = cv2.resize(
            image[29:173, 29:173], (256, 256),
            interpolation=cv2.INTER_LINEAR)
        manual_label = cv2.resize(
            label[29:173, 29:173], (256, 256),
            interpolation=cv2.INTER_NEAREST)
        assert foreground_hit[0].shape == (256, 256, 6)
        assert np.array_equal(foreground_hit[0], manual_img)
        assert np.array_equal(foreground_hit[1], manual_label)
        assert (foreground_hit[1] > 0).any()
        empty_label = np.zeros((256, 256), dtype=np.uint8)
        unchanged = foreground(image, empty_label)
        assert unchanged[0] is image and unchanged[1] is empty_label
        assert foreground.last == {"branch": "empty"}

        # Aug-4: deterministic LEVIR window and eligible component selection.
        random.randint = lambda low, high: low
        random.choice = lambda pool: pool[0]
        target = T.TargetObjectCrop(
            output_size=256, min_window=192, max_window=224,
            min_area=256, max_area=1023)
        hit = target(image, label)
        assert hit[0].shape == (256, 256, 6)
        assert hit[1].shape == (256, 256)
        assert set(np.unique(hit[1])).issubset({0, 255})
        assert target.last["branch"] == "hit"
        assert target.last["component_area"] == 400
        assert target.last["window"] == 192
        assert target.last["top"] == 0 and target.last["left"] == 0
        assert (hit[1] > 0).any()

        # Empty mask is an identity branch, not a resize.
        empty_label = np.zeros((256, 256), dtype=np.uint8)
        empty = T.TargetObjectCrop()
        unchanged = empty(image, empty_label)
        assert unchanged[0] is image and unchanged[1] is empty_label
        assert empty.last == {"branch": "empty"}

        # No eligible component (only a large area or too-small area) is identity.
        no_candidate_label = np.zeros((256, 256), dtype=np.uint8)
        no_candidate_label[80:120, 80:120] = 255  # area 1600 > 1023
        no_candidate = T.TargetObjectCrop()
        unchanged = no_candidate(image, no_candidate_label)
        assert unchanged[0] is image and unchanged[1] is no_candidate_label
        assert no_candidate.last == {"branch": "no_candidate", "window": 192}
        tiny_label = np.zeros((256, 256), dtype=np.uint8)
        tiny_label[10:18, 10:18] = 255
        tiny = T.TargetObjectCrop()
        unchanged = tiny(image, tiny_label)
        assert unchanged[0] is image and unchanged[1] is tiny_label
        assert tiny.last == {"branch": "no_candidate", "window": 192}

        # Dataset recipes: both datasets have target/zoom/original, with
        # dataset-specific probability and crop definitions.
        levir = T.CropBranch("LEVIR-CD-256")
        sysu = T.CropBranch("SYSU-CD-256")
        levir_cfg = T.get_augmentation_config("LEVIR-CD-256")
        sysu_cfg = T.get_augmentation_config("SYSU-CD-256")
        assert levir.target_probability == levir_cfg["target_crop_p"] == 0.25
        assert levir.zoom_probability == levir_cfg["zoom_crop_p"] == 0.30
        assert levir.original_probability == levir_cfg["original_crop_p"] == 0.45
        assert isinstance(levir.target, T.TargetObjectCrop)
        assert levir.target.min_window == 192 and levir.target.max_window == 224
        assert levir.target.min_area == 256 and levir.target.max_area == 1023
        assert sysu.target_probability == sysu_cfg["target_crop_p"] == 0.25
        assert sysu.zoom_probability == sysu_cfg["zoom_crop_p"] == 0.40
        assert sysu.original_probability == sysu_cfg["original_crop_p"] == 0.35
        assert isinstance(sysu.target, T.ForegroundPointCrop)
        assert sysu.target.min_window == 144 and sysu.target.max_window == 200
        assert sysu.zoom.scale_min == 0.80 and sysu.zoom.scale_max == 1.0

        # CropBranch: mutually exclusive branches and exact outcome accounting.
        class StubCrop(object):
            def __init__(self, detail=None):
                self.last = detail if detail is not None else {}

            def __call__(self, img, lab):
                return [img, lab]

        crop = T.CropBranch("LEVIR-CD-256")
        crop.target = StubCrop({"branch": "hit", "window": 192})
        crop.zoom = StubCrop({"scale": 0.9})
        original_random = random.random
        try:
            for value in (0.10, 0.40, 0.80):
                random.random = lambda value=value: value
                crop(image, label)
            assert crop.counts == {
                "hit": 1, "empty": 0, "no_candidate": 0, "zoom": 1, "original": 1}
            assert crop.last_branch == "original"
            for outcome in ("empty", "no_candidate"):
                crop.target = StubCrop({"branch": outcome})
                random.random = lambda: 0.10
                crop(image, label)
            assert crop.counts["empty"] == 1
            assert crop.counts["no_candidate"] == 1
            assert crop.counts["hit"] == 1
            assert crop.last_branch == "no_candidate"
            # Foreground fractions are recorded before/after the chosen branch.
            crop.target = StubCrop({"branch": "hit"})
            original_random = random.random
            random.random = lambda: 0.10
            empty_label = np.zeros((256, 256), dtype=np.uint8)
            crop(image, empty_label)
            assert crop.last_before_fg == 0.0 and crop.last_after_fg == 0.0
            labeled = np.zeros((256, 256), dtype=np.uint8)
            labeled[:128, :] = 255
            crop(image, labeled)
            assert crop.last_before_fg == 0.5 and crop.last_after_fg == 0.5
        finally:
            random.random = original_random

        # PhotoBranch: same three-way exclusivity and statistics.
        class StubPhoto(object):
            def __call__(self, img, lab):
                return [img, lab]

        photo = T.PhotoBranch()
        photo.shared = StubPhoto()
        photo.independent = StubPhoto()
        original_random = random.random
        try:
            for value in (0.10, 0.60, 0.90):
                random.random = lambda value=value: value
                photo(image, label)
            assert photo.counts == {"shared": 1, "independent": 1, "none": 1}
            assert photo.last_branch == "none"
        finally:
            random.random = original_random

        for probabilities in ((0.6, 0.5), (-0.1, 0.2)):
            try:
                T.PhotoBranch(shared_probability=probabilities[0],
                              independent_probability=probabilities[1])
            except ValueError:
                pass
            else:
                raise AssertionError("invalid photometric probabilities accepted")
    finally:
        random.uniform = original_uniform
        random.randint = original_randint
        random.choice = original_choice
        random.randrange = original_randrange

    # Cross-check that the configured branch probabilities are respected.
    for dataset_name in T.DATASET_NAMES:
        cfg = T.get_augmentation_config(dataset_name)
        crop = T.CropBranch(dataset_name)
        assert abs(crop.target_probability + crop.zoom_probability
                   + crop.original_probability - 1.0) < 1e-9
        assert crop.zoom_probability == cfg["zoom_crop_p"]
        photo = T.PhotoBranch()
        assert abs(photo.shared_probability + photo.independent_probability
                   + T.AUGMENTATION_DEFAULTS["photometric_none_p"] - 1.0) < 1e-9


def test_raw_dataset_and_loader():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "LEVIR-CD-256"
        root.mkdir()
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
        (tracked_images, tracked_labels, crop_tags, photo_tags,
         before_fg, after_fg) = next(iter(tracked_loader))
        assert tracked_images.shape == (2, 6, 256, 256)
        assert tracked_labels.shape == (2, 1, 256, 256)
        assert set(crop_tags).issubset(T.CROP_BRANCH_KEYS)
        assert set(photo_tags).issubset(T.PHOTO_BRANCH_KEYS)
        assert before_fg.shape == (2,) and after_fg.shape == (2,)
        assert torch.isfinite(before_fg).all() and torch.isfinite(after_fg).all()
        try:
            make_loader(root, "val", batch_size=2, workers=0,
                        seed=12, track_branches=True)
        except ValueError:
            pass
        else:
            raise AssertionError("tracking branches on val split was accepted")


def test_protocol_defaults_and_report():
    defaults = T.AUGMENTATION_DEFAULTS
    assert T.DATASET_NAMES == (
        "SYSU-CD-256", "LEVIR-CD-256", "WHU-CD-256", "CDD-CD-256")
    for dataset_name in T.DATASET_NAMES:
        config = T.get_augmentation_config(dataset_name)
        assert DATA_PROTOCOL[dataset_name]["augmentation_version"] == "run7_v1"
        for key, value in defaults.items():
            assert config[key] == value, (dataset_name, key)
        assert (config["target_crop_p"] + config["zoom_crop_p"]
                + config["original_crop_p"]) == 1.0
    assert DATA_PROTOCOL["LEVIR-CD-256"]["target_crop_p"] == 0.25
    assert DATA_PROTOCOL["SYSU-CD-256"]["target_crop_p"] == 0.25
    assert DATA_PROTOCOL["SYSU-CD-256"]["target_kind"] == "foreground_point"
    assert DATA_PROTOCOL["SYSU-CD-256"]["target_window"] == [144, 200]
    assert DATA_PROTOCOL["SYSU-CD-256"]["zoom_crop_p"] == 0.40
    assert DATA_PROTOCOL["SYSU-CD-256"]["original_crop_p"] == 0.35
    assert DATA_PROTOCOL["LEVIR-CD-256"]["target_kind"] == "target_object"
    assert DATA_PROTOCOL["LEVIR-CD-256"]["target_window"] == [192, 224]
    assert DATA_PROTOCOL["LEVIR-CD-256"]["target_area"] == [256, 1023]
    assert DATA_PROTOCOL["LEVIR-CD-256"]["zoom_crop_p"] == 0.30
    assert DATA_PROTOCOL["LEVIR-CD-256"]["original_crop_p"] == 0.45
    assert DATA_PROTOCOL["SYSU-CD-256"]["photometric_shared_p"] == 0.50
    assert DATA_PROTOCOL["SYSU-CD-256"]["photometric_independent_p"] == 0.30
    assert DATA_PROTOCOL["SYSU-CD-256"]["photometric_none_p"] == 0.20
    assert DATA_PROTOCOL["WHU-CD-256"]["target_crop_p"] == 0.20
    assert DATA_PROTOCOL["WHU-CD-256"]["target_kind"] == "foreground_point"
    assert DATA_PROTOCOL["WHU-CD-256"]["target_window"] == [192, 224]
    assert DATA_PROTOCOL["WHU-CD-256"]["zoom_crop_p"] == 0.25
    assert DATA_PROTOCOL["WHU-CD-256"]["original_crop_p"] == 0.55
    assert DATA_PROTOCOL["WHU-CD-256"]["zoom_scale"] == [0.90, 1.00]
    assert DATA_PROTOCOL["CDD-CD-256"]["target_crop_p"] == 0.15
    assert DATA_PROTOCOL["CDD-CD-256"]["target_kind"] == "foreground_point"
    assert DATA_PROTOCOL["CDD-CD-256"]["target_window"] == [192, 224]
    assert DATA_PROTOCOL["CDD-CD-256"]["zoom_crop_p"] == 0.25
    assert DATA_PROTOCOL["CDD-CD-256"]["original_crop_p"] == 0.60
    assert DATA_PROTOCOL["CDD-CD-256"]["zoom_scale"] == [0.90, 1.00]
    assert T.CROP_BRANCH_KEYS == ("hit", "empty", "no_candidate", "zoom", "original")
    try:
        T.get_augmentation_config("UNKNOWN-CD-256")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown dataset accepted by augmentation config")
    try:
        T.CropBranch("UNKNOWN-CD-256")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown dataset accepted by CropBranch")

    common = dict(
        crop_before_by_branch={"hit": 2.0, "empty": 1.0, "no_candidate": 0.0,
                               "zoom": 1.0, "original": 2.0},
        crop_after_by_branch={"hit": 2.5, "empty": 1.0, "no_candidate": 0.0,
                              "zoom": 1.5, "original": 2.0},
    )
    counts = {
        "crop": {"hit": 2, "empty": 1, "no_candidate": 0, "zoom": 1, "original": 2},
        "photo": {"shared": 3, "independent": 2, "none": 1},
        "crop_before_sum": 6.0,
        "crop_after_sum": 7.0,
        **common,
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "augmentation_report.json"
        report = write_augmentation_report(path, counts, 6, "LEVIR-CD-256")
        assert report["counted_samples"] == 6
        assert report["dataset"] == "LEVIR-CD-256"
        assert report["scope"] == "cumulative"
        assert report["configured"] == T.get_augmentation_config("LEVIR-CD-256")
        assert report["crop_counts"] == counts["crop"]
        assert report["photo_counts"] == counts["photo"]
        assert report["crop_ratios"]["hit"] == 2 / 6
        assert report["crop_ratios"]["no_candidate"] == 0.0
        assert report["photo_ratios"]["none"] == 1 / 6
        assert report["crop_foreground"]["before_sum"] == 6.0
        assert report["crop_foreground"]["after_sum"] == 7.0
        assert report["crop_foreground"]["before_ratio"] == 1.0
        assert report["crop_foreground"]["after_ratio"] == 7.0 / 6.0
        assert report["crop_foreground"]["before_by_branch"]["hit"] == 1.0
        assert report["crop_foreground"]["after_by_branch"]["hit"] == 1.25
        assert report["crop_foreground"]["before_by_branch"]["no_candidate"] == 0.0
        assert report["crop_foreground"]["before_by_branch_sum"]["hit"] == 2.0
        assert report["totals"] == {"crop": 6, "photo": 6}
        assert path.is_file()

        restored = read_augmentation_report(path, "LEVIR-CD-256")
        assert restored["samples"] == 6
        assert dict(restored["crop"]) == counts["crop"]
        assert dict(restored["photo"]) == counts["photo"]
        assert restored["crop_before_sum"] == 6.0
        assert restored["crop_after_sum"] == 7.0
        assert restored["crop_before_by_branch"]["hit"] == 2.0
        try:
            read_augmentation_report(path, "SYSU-CD-256")
        except RuntimeError:
            pass
        else:
            raise AssertionError("dataset-mismatched report was accepted")

        bad = dict(counts)
        bad["crop"] = dict(counts["crop"], empty=0)
        try:
            write_augmentation_report(path, bad, 6, "LEVIR-CD-256")
        except ValueError:
            pass
        else:
            raise AssertionError("mismatched augmentation counts accepted")
        bad = dict(counts)
        bad["crop_before_sum"] = 5.0
        try:
            write_augmentation_report(path, bad, 6, "LEVIR-CD-256")
        except ValueError:
            pass
        else:
            raise AssertionError("mismatched foreground sum accepted")
        try:
            write_augmentation_report(path, counts, 6, "UNKNOWN-CD-256")
        except ValueError:
            pass
        else:
            raise AssertionError("unknown dataset accepted by report writer")
        whu_path = Path(tmp) / "whu_report.json"
        whu_report = write_augmentation_report(whu_path, counts, 6, "WHU-CD-256")
        assert whu_report["dataset"] == "WHU-CD-256"
        assert read_augmentation_report(whu_path, "WHU-CD-256")["samples"] == 6
        cdd_path = Path(tmp) / "cdd_report.json"
        write_augmentation_report(cdd_path, counts, 6, "CDD-CD-256")
        assert read_augmentation_report(cdd_path, "CDD-CD-256")["samples"] == 6


if __name__ == "__main__":
    test_transforms_are_synchronous()
    test_photometric_augmentations()
    test_crop_augmentations()
    test_raw_dataset_and_loader()
    test_protocol_defaults_and_report()
print("CASA-DualStream Run7 data pipeline tests PASS")
