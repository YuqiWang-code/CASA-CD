import copy
import random

import cv2
import numpy as np
import torch


# Run7 training-augmentation configuration.  Common settings live in
# AUGMENTATION_DEFAULTS; only spatial crop settings differ by dataset and
# live in DATASET_AUGMENTATION.  LEVIR/SYSU keep the Run6 recipe and WHU/CDD
# add the Run7 per-dataset starting points.  All transform constructors and
# the training manifest take values from get_augmentation_config(), which
# merges these two tables (single source of truth).
AUGMENTATION_DEFAULTS = {
    "augmentation_version": "run7_v1",
    "crop_branch": "mutually_exclusive",
    "photometric_branch": "mutually_exclusive",
    "photometric_shared_p": 0.50,
    "photometric_independent_p": 0.30,
    "photometric_none_p": 0.20,
    "shared_photometric": {
        "brightness": 0.20,
        "contrast": 0.20,
        "saturation": 0.15,
        "gamma": [0.80, 1.20],
    },
    "independent_photometric": {
        "brightness": 0.10,
        "contrast": 0.10,
        "gamma": [0.90, 1.10],
        "saturation": None,
    },
    "photometric_order": ["gamma", "brightness", "contrast", "saturation"],
    "horizontal_flip_probability": 0.5,
    "vertical_flip_probability": 0.5,
    "quarter_turns": [0, 1, 2, 3],
    "temporal_exchange_probability": 0.5,
    "evaluation_photometric_augmentation": False,
}

DATASET_AUGMENTATION = {
    "SYSU-CD-256": {
        "target_crop_p": 0.25,
        "zoom_crop_p": 0.40,
        "original_crop_p": 0.35,
        "target_kind": "foreground_point",
        "target_window": [144, 200],
        "target_area": None,
        "zoom_scale": [0.80, 1.00],
    },
    "LEVIR-CD-256": {
        "target_crop_p": 0.25,
        "zoom_crop_p": 0.30,
        "original_crop_p": 0.45,
        "target_kind": "target_object",
        "target_window": [192, 224],
        "target_area": [256, 1023],
        "zoom_scale": [0.90, 1.00],
    },
    "WHU-CD-256": {
        "target_crop_p": 0.20,
        "zoom_crop_p": 0.25,
        "original_crop_p": 0.55,
        "target_kind": "foreground_point",
        "target_window": [192, 224],
        "target_area": None,
        "zoom_scale": [0.90, 1.00],
    },
    "CDD-CD-256": {
        "target_crop_p": 0.15,
        "zoom_crop_p": 0.25,
        "original_crop_p": 0.60,
        "target_kind": "foreground_point",
        "target_window": [192, 224],
        "target_area": None,
        "zoom_scale": [0.90, 1.00],
    },
}

DATASET_NAMES = tuple(DATASET_AUGMENTATION)
CROP_BRANCH_KEYS = ("hit", "empty", "no_candidate", "zoom", "original")
PHOTO_BRANCH_KEYS = ("shared", "independent", "none")


def get_augmentation_config(dataset_name):
    """Return the merged Run7 augmentation configuration for one dataset."""
    if dataset_name not in DATASET_AUGMENTATION:
        raise ValueError(
            f"unknown dataset for Run7 augmentation: {dataset_name!r}; "
            f"expected one of {DATASET_NAMES}")
    config = copy.deepcopy(AUGMENTATION_DEFAULTS)
    config.update(copy.deepcopy(DATASET_AUGMENTATION[dataset_name]))
    return config


class Scale(object):
    """Resize image and label to a fixed size."""

    def __init__(self, wi, he):
        self.w = wi
        self.h = he

    def __call__(self, img, label):
        img = cv2.resize(img, (self.w, self.h))
        label = cv2.resize(label, (self.w, self.h), interpolation=cv2.INTER_NEAREST)
        return [img, label]


class RandomCropResize(object):
    """Legacy random crop followed by resize back to original size (unused)."""

    def __init__(self, crop_area):
        self.cw = crop_area
        self.ch = crop_area

    def __call__(self, img, label):
        if random.random() < 0.5:
            h, w = img.shape[:2]
            top, bottom = random.randint(0, self.ch), random.randint(0, self.ch)
            left, right = random.randint(0, self.cw), random.randint(0, self.cw)
            img_crop = img[top:h - bottom, left:w - right]
            label_crop = label[top:h - bottom, left:w - right]
            img_crop = cv2.resize(img_crop, (w, h))
            label_crop = cv2.resize(label_crop, (w, h), interpolation=cv2.INTER_NEAREST)
            return img_crop, label_crop
        return [img, label]


class RandomFlip(object):
    """Legacy random horizontal and vertical flip (unused)."""

    def __call__(self, image, label):
        if random.random() < 0.5:
            image = cv2.flip(image, 0)
            label = cv2.flip(label, 0)
        if random.random() < 0.5:
            image = cv2.flip(image, 1)
            label = cv2.flip(label, 1)
        return [image, label]


class RandomFlipH(object):
    """Random horizontal flip (left-right) with probability 0.5."""

    def __init__(self, probability=None):
        if probability is None:
            probability = AUGMENTATION_DEFAULTS["horizontal_flip_probability"]
        self.probability = float(probability)

    def __call__(self, image, label):
        if random.random() < self.probability:
            image = cv2.flip(image, 1)
            label = cv2.flip(label, 1)
        return [image, label]


class RandomFlipV(object):
    """Random vertical flip (top-bottom) with probability 0.5."""

    def __init__(self, probability=None):
        if probability is None:
            probability = AUGMENTATION_DEFAULTS["vertical_flip_probability"]
        self.probability = float(probability)

    def __call__(self, image, label):
        if random.random() < self.probability:
            image = cv2.flip(image, 0)
            label = cv2.flip(label, 0)
        return [image, label]


class RandomExchange(object):
    """Randomly swap pre- and post-event images (for bi-temporal input)."""

    def __init__(self, probability=None):
        if probability is None:
            probability = AUGMENTATION_DEFAULTS["temporal_exchange_probability"]
        self.probability = float(probability)

    def __call__(self, image, label):
        if random.random() < self.probability:
            pre_img = image[:, :, 0:3]
            post_img = image[:, :, 3:6]
            image = np.concatenate((post_img, pre_img), axis=2)
        return [image, label]


class RandomRotate90(object):
    """Apply one shared quarter-turn rotation to both dates and the mask."""

    def __init__(self, quarter_turns=None):
        turns = (AUGMENTATION_DEFAULTS["quarter_turns"]
                 if quarter_turns is None else quarter_turns)
        self.quarter_turns = tuple(int(turn) for turn in turns)
        if not self.quarter_turns:
            raise ValueError("quarter_turns must not be empty")

    def __call__(self, image, label):
        k = self.quarter_turns[random.randrange(len(self.quarter_turns))]
        return [np.rot90(image, k).copy(), np.rot90(label, k).copy()]


def _unit_image(image):
    """Return a float32 image in [0, 1] from uint8 [0,255] or float input."""
    array = np.asarray(image)
    if array.dtype == np.uint8:
        return array.astype(np.float32) / 255.0
    return np.clip(array.astype(np.float32), 0.0, 1.0)


def _photometric_date(image, gamma, brightness, contrast, saturation=None):
    """Apply one fixed-order photometric chain to one 3-channel date."""
    result = _unit_image(image)
    result = np.clip(np.power(result, gamma), 0.0, 1.0)
    result = np.clip(result + brightness, 0.0, 1.0)
    mean = float(result.mean())
    result = np.clip((result - mean) * contrast + mean, 0.0, 1.0)
    if saturation is not None:
        luma = (0.299 * result[:, :, 0:1] + 0.587 * result[:, :, 1:2]
                + 0.114 * result[:, :, 2:3])
        result = np.clip(luma + saturation * (result - luma), 0.0, 1.0)
    return result.astype(np.float32)


class SharedPhotometric(object):
    """Aug-1: shared photometric perturbation for both dates."""

    def __init__(self, config=None):
        config = (AUGMENTATION_DEFAULTS["shared_photometric"]
                  if config is None else config)
        self.gamma = tuple(float(v) for v in config["gamma"])
        self.brightness = float(config["brightness"])
        self.contrast = float(config["contrast"])
        self.saturation = float(config["saturation"])

    def __call__(self, image, label):
        gamma = random.uniform(*self.gamma)
        brightness = random.uniform(-self.brightness, self.brightness)
        contrast = random.uniform(1.0 - self.contrast, 1.0 + self.contrast)
        saturation = random.uniform(
            1.0 - self.saturation, 1.0 + self.saturation)
        dates = [_photometric_date(image[:, :, offset:offset + 3],
                                   gamma, brightness, contrast, saturation)
                 for offset in (0, 3)]
        return [np.concatenate(dates, axis=2).astype(np.float32), label]


class IndependentPhotometric(object):
    """Aug-2: independent photometric perturbation for the two dates."""

    def __init__(self, config=None):
        config = (AUGMENTATION_DEFAULTS["independent_photometric"]
                  if config is None else config)
        self.gamma = tuple(float(v) for v in config["gamma"])
        self.brightness = float(config["brightness"])
        self.contrast = float(config["contrast"])
        saturation = config.get("saturation")
        self.saturation = None if saturation is None else float(saturation)

    def __call__(self, image, label):
        dates = []
        for offset in (0, 3):
            gamma = random.uniform(*self.gamma)
            brightness = random.uniform(-self.brightness, self.brightness)
            contrast = random.uniform(1.0 - self.contrast, 1.0 + self.contrast)
            saturation = None
            if self.saturation is not None:
                saturation = random.uniform(
                    1.0 - self.saturation, 1.0 + self.saturation)
            dates.append(_photometric_date(
                image[:, :, offset:offset + 3], gamma, brightness, contrast,
                saturation))
        return [np.concatenate(dates, axis=2).astype(np.float32), label]


class ZoomRandomCrop(object):
    """Aug-3: random scale crop and resize back to the output size."""

    def __init__(self, output_size=256, scale_min=None, scale_max=None):
        if scale_min is None or scale_max is None:
            raise ValueError(
                "ZoomRandomCrop requires explicit dataset scale_min/scale_max")
        self.output_size = int(output_size)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        if not (0.0 < self.scale_min <= self.scale_max <= 1.0):
            raise ValueError("zoom scale range must satisfy 0 < min <= max <= 1")
        self.last = {}

    def __call__(self, image, label):
        height, width = image.shape[:2]
        scale = random.uniform(self.scale_min, self.scale_max)
        crop = int(round(self.output_size * scale))
        crop = max(1, min(crop, height, width))
        top = random.randint(0, height - crop)
        left = random.randint(0, width - crop)
        img_crop = image[top:top + crop, left:left + crop]
        label_crop = label[top:top + crop, left:left + crop]
        image_out = cv2.resize(
            img_crop, (self.output_size, self.output_size),
            interpolation=cv2.INTER_LINEAR)
        label_out = cv2.resize(
            label_crop, (self.output_size, self.output_size),
            interpolation=cv2.INTER_NEAREST)
        self.last = {"scale": scale, "crop_size": crop, "top": top,
                     "left": left}
        return [image_out, label_out]


class TargetObjectCrop(object):
    """Aug-4: crop a window containing one target-area changed component.

    Run4 LEVIR rule: after drawing the integer window length L uniformly from
    [192, 224], candidates are changed connected components with area in
    [256, 1023] whose bounding box fits into the window; one candidate is
    selected uniformly.  An empty mask or no eligible candidate returns the
    original image unchanged (no fallback to arbitrary foreground).
    """

    def __init__(self, output_size=256, min_window=192, max_window=224,
                 min_area=256, max_area=1023):
        self.output_size = int(output_size)
        self.min_window = int(min_window)
        self.max_window = int(max_window)
        self.min_area = int(min_area)
        self.max_area = int(max_area)
        self.last = {}

    def __call__(self, image, label):
        height, width = image.shape[:2]
        low_window = min(self.min_window, height, width)
        high_window = min(self.max_window, height, width)
        if low_window > high_window:
            raise ValueError("invalid target-crop window bounds")
        mask = (np.asarray(label) >= 128).astype(np.uint8)
        if int(mask.sum()) == 0:
            self.last = {"branch": "empty"}
            return [image, label]
        count, _, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8)
        components = []
        for index in range(1, count):
            x, y, w, h, area = [int(value) for value in stats[index]]
            components.append(dict(area=area, x=x, y=y, w=w, h=h))
        window = random.randint(low_window, high_window)
        eligible = [item for item in components
                    if self.min_area <= item["area"] <= self.max_area
                    and item["w"] <= window and item["h"] <= window]
        if not eligible:
            self.last = {"branch": "no_candidate", "window": window}
            return [image, label]
        selected = random.choice(eligible)
        low_x = max(0, selected["x"] + selected["w"] - window)
        high_x = min(selected["x"], width - window)
        low_y = max(0, selected["y"] + selected["h"] - window)
        high_y = min(selected["y"], height - window)
        if low_x > high_x or low_y > high_y:
            self.last = {"branch": "no_candidate", "window": window}
            return [image, label]
        left = random.randint(low_x, high_x)
        top = random.randint(low_y, high_y)
        img_crop = image[top:top + window, left:left + window]
        label_crop = label[top:top + window, left:left + window]
        image_out = cv2.resize(
            img_crop, (self.output_size, self.output_size),
            interpolation=cv2.INTER_LINEAR)
        label_out = cv2.resize(
            label_crop, (self.output_size, self.output_size),
            interpolation=cv2.INTER_NEAREST)
        self.last = {"branch": "hit", "window": window, "top": top,
                     "left": left, "component_area": selected["area"]}
        return [image_out, label_out]


class ForegroundPointCrop(object):
    """Aug-5 (Run5 SYSU): crop a window around one uniformly sampled foreground pixel.

    One changed pixel is drawn uniformly from all foreground pixels, so a
    component is selected with probability proportional to its area.  The
    square window length is drawn uniformly from ``[min_window, max_window]``
    and the window offset may deviate by up to ``floor(L / 8)`` pixels on each
    axis while the sampled pixel remains inside the window.  Empty masks return
    the original image unchanged and are counted as ``empty``; there is no
    fallback to another branch.
    """

    def __init__(self, output_size=256, min_window=144, max_window=200):
        self.output_size = int(output_size)
        self.min_window = int(min_window)
        self.max_window = int(max_window)
        self.last = {}

    def __call__(self, image, label):
        height, width = image.shape[:2]
        mask = (np.asarray(label) >= 128).astype(np.uint8)
        flat_indices = np.flatnonzero(mask.reshape(-1))
        if flat_indices.size == 0:
            self.last = {"branch": "empty"}
            return [image, label]
        if self.min_window > self.max_window:
            raise ValueError("invalid foreground-crop window bounds")
        low_window = max(1, min(self.min_window, height, width))
        high_window = max(low_window, min(self.max_window, height, width))
        window = random.randint(low_window, high_window)
        sampled_index = int(flat_indices[random.randrange(flat_indices.size)])
        y, x = divmod(sampled_index, width)
        jitter = window // 8
        jitter_x = random.randint(-jitter, jitter)
        jitter_y = random.randint(-jitter, jitter)
        left = min(max(x - window // 2 + jitter_x, 0), width - window)
        top = min(max(y - window // 2 + jitter_y, 0), height - window)
        img_crop = image[top:top + window, left:left + window]
        label_crop = label[top:top + window, left:left + window]
        image_out = cv2.resize(
            img_crop, (self.output_size, self.output_size),
            interpolation=cv2.INTER_LINEAR)
        label_out = cv2.resize(
            label_crop, (self.output_size, self.output_size),
            interpolation=cv2.INTER_NEAREST)
        self.last = {
            "branch": "hit", "window": window, "top": top, "left": left,
            "point_x": x, "point_y": y,
            "point_inside": bool(left <= x < left + window
                                 and top <= y < top + window),
            "component_area": int(flat_indices.size),
            "jitter_x": jitter_x, "jitter_y": jitter_y,
        }
        return [image_out, label_out]


class CropBranch(object):
    """Mutually exclusive crop branch: target crop / zoom / original."""

    def __init__(self, dataset_name, output_size=256):
        config = get_augmentation_config(dataset_name)
        self.dataset_name = dataset_name
        self.output_size = int(output_size)
        self.target_probability = float(config["target_crop_p"])
        self.zoom_probability = float(config["zoom_crop_p"])
        self.original_probability = float(config["original_crop_p"])
        if (self.target_probability < 0 or self.zoom_probability < 0
                or self.original_probability < 0):
            raise ValueError("crop branch probabilities must be non-negative")
        if abs(self.target_probability + self.zoom_probability
               + self.original_probability - 1.0) > 1e-9:
            raise ValueError("crop branch probabilities must sum to 1")
        self.target = None
        if self.target_probability > 0:
            window = config["target_window"]
            if window is None:
                raise ValueError("target crop probability requires window bounds")
            target_kind = config.get("target_kind", "target_object")
            if target_kind == "foreground_point":
                self.target = ForegroundPointCrop(
                    output_size, window[0], window[1])
            elif target_kind == "target_object":
                area = config["target_area"]
                if area is None:
                    raise ValueError(
                        "target crop probability requires window/area")
                self.target = TargetObjectCrop(
                    output_size, window[0], window[1], area[0], area[1])
            else:
                raise ValueError(f"unknown target crop kind: {target_kind!r}")
        self.zoom = ZoomRandomCrop(
            output_size, config["zoom_scale"][0], config["zoom_scale"][1])
        self.counts = {key: 0 for key in CROP_BRANCH_KEYS}
        self.last_branch = "original"
        self.last_detail = None
        self.last_before_fg = 0.0
        self.last_after_fg = 0.0

    def __call__(self, image, label):
        array_label = np.asarray(label)
        self.last_before_fg = (float((array_label >= 128).mean())
                               if array_label.size else 0.0)
        draw = random.random()
        if self.target is not None and draw < self.target_probability:
            image, label = self.target(image, label)
            detail = self.target.last if isinstance(self.target.last, dict) else {}
            outcome = detail.get("branch", "hit")
            if outcome not in CROP_BRANCH_KEYS:
                raise ValueError(f"unknown crop branch outcome: {outcome}")
            self.last_branch = outcome
            self.last_detail = detail
        elif draw < self.target_probability + self.zoom_probability:
            image, label = self.zoom(image, label)
            self.last_branch = "zoom"
            self.last_detail = dict(self.zoom.last)
        else:
            self.last_branch = "original"
            self.last_detail = None
        array_label = np.asarray(label)
        self.last_after_fg = (float((array_label >= 128).mean())
                              if array_label.size else 0.0)
        self.counts[self.last_branch] += 1
        return [image, label]


class PhotoBranch(object):
    """Mutually exclusive photometric branch: Aug-1 / Aug-2 / identity."""

    def __init__(self, shared_probability=None,
                 independent_probability=None):
        if shared_probability is None:
            shared_probability = AUGMENTATION_DEFAULTS["photometric_shared_p"]
        if independent_probability is None:
            independent_probability = (
                AUGMENTATION_DEFAULTS["photometric_independent_p"])
        total = shared_probability + independent_probability
        if (shared_probability < 0 or independent_probability < 0
                or total > 1.0):
            raise ValueError("invalid photometric branch probabilities")
        self.shared_probability = float(shared_probability)
        self.independent_probability = float(independent_probability)
        self.shared = SharedPhotometric()
        self.independent = IndependentPhotometric()
        self.counts = {key: 0 for key in PHOTO_BRANCH_KEYS}
        self.last_branch = "none"

    def __call__(self, image, label):
        draw = random.random()
        if draw < self.shared_probability:
            self.last_branch = "shared"
            image, label = self.shared(image, label)
        elif draw < self.shared_probability + self.independent_probability:
            self.last_branch = "independent"
            image, label = self.independent(image, label)
        else:
            self.last_branch = "none"
        self.counts[self.last_branch] += 1
        return [image, label]


class Normalize(object):
    """Normalize both RGB dates and binarize the 0/255 change mask."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image, label):
        image = np.asarray(image)
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0
        else:
            image = image.astype(np.float32)
        label = (label >= 128).astype(np.float32)
        for i in range(6):
            image[:, :, i] = (image[:, :, i] - self.mean[i]) / self.std[i]
        return [image, label]


class ToTensor(object):
    """Convert numpy arrays to PyTorch tensors."""

    def __init__(self, scale=1):
        self.scale = scale

    def __call__(self, image, label):
        if self.scale != 1:
            h, w = label.shape[:2]
            image = cv2.resize(image, (w, h))
            label = cv2.resize(
                label,
                (int(w / self.scale), int(h / self.scale)),
                interpolation=cv2.INTER_NEAREST)
        image = np.ascontiguousarray(image.transpose((2, 0, 1)))
        image_tensor = torch.from_numpy(image)
        label_tensor = torch.LongTensor(
            np.array(label, dtype=np.int_)).unsqueeze(0)
        return [image_tensor, label_tensor]


class Compose(object):
    """Compose multiple transforms."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, *args):
        for transform in self.transforms:
            args = transform(*args)
        return args
