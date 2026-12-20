import numpy as np
import torch
import random
import cv2
import numpy

# Single source of truth for the Run3 training-augmentation recipe.  The
# transform constructors below read their defaults from this mapping, and
# train_CASA.DATA_PROTOCOL copies the same values for manifests/reports.
AUGMENTATION_DEFAULTS = {
    "augmentation_version": "run3_v1",
    "crop_branch": "mutually_exclusive",
    "small_object_crop_p": 0.25,
    "zoom_crop_p": 0.45,
    "crop_none_p": 0.30,
    "photometric_branch": "mutually_exclusive",
    "photometric_shared_p": 0.50,
    "photometric_independent_p": 0.30,
    "photometric_none_p": 0.20,
    "small_object_window": [128, 192],
    "small_object_area": [1, 32],
    "zoom_scale": [0.80, 1.00],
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

CROP_BRANCH_KEYS = ("small", "fallback", "empty", "zoom", "none")


class Scale(object):
    """Resize image and label to a fixed size"""

    def __init__(self, wi, he):
        self.w = wi
        self.h = he

    def __call__(self, img, label):
        img = cv2.resize(img, (self.w, self.h))
        label = cv2.resize(label, (self.w, self.h), interpolation=cv2.INTER_NEAREST)
        return [img, label]


class RandomCropResize(object):
    """Random crop followed by resize back to original size"""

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
    """Random horizontal and vertical flip"""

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
    """Randomly swap pre- and post-event images (for bi-temporal input)"""

    def __init__(self, probability=None):
        if probability is None:
            probability = AUGMENTATION_DEFAULTS["temporal_exchange_probability"]
        self.probability = float(probability)

    def __call__(self, image, label):
        if random.random() < self.probability:
            pre_img = image[:, :, 0:3]
            post_img = image[:, :, 3:6]
            image = numpy.concatenate((post_img, pre_img), axis=2)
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
    """Aug-1: shared photometric perturbation for both dates.

    Brightness +/-0.20, contrast +/-0.20, saturation +/-0.15 and
    gamma in [0.8, 1.2].  The same sampled parameters are used for both dates.
    """

    def __init__(self, config=None):
        config = AUGMENTATION_DEFAULTS["shared_photometric"] if config is None else config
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
    """Aug-2: independent photometric perturbation for the two dates.

    Brightness +/-0.10, contrast +/-0.10 and gamma in [0.9, 1.1] are sampled
    separately per date; saturation is not applied.
    """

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
    """Aug-3: random scale crop (scale in [0.80, 1.00]) and resize back."""

    def __init__(self, output_size=256, scale_min=None, scale_max=None):
        defaults = AUGMENTATION_DEFAULTS["zoom_scale"]
        if scale_min is None:
            scale_min = defaults[0]
        if scale_max is None:
            scale_max = defaults[1]
        self.output_size = int(output_size)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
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


class SmallObjectCenterCrop(object):
    """Aug-4: crop a window centered on a small changed component.

    Prefer changed connected components with area 1..32 pixels (weighted
    random choice favoring smaller components).  With no such component, fall
    back to any changed component; with an all-background mask leave the image
    and label unchanged.
    """

    def __init__(self, output_size=256, min_window=None, max_window=None,
                 min_area=None, max_area=None):
        window = AUGMENTATION_DEFAULTS["small_object_window"]
        area = AUGMENTATION_DEFAULTS["small_object_area"]
        if min_window is None:
            min_window = window[0]
        if max_window is None:
            max_window = window[1]
        if min_area is None:
            min_area = area[0]
        if max_area is None:
            max_area = area[1]
        self.output_size = int(output_size)
        self.min_window = int(min_window)
        self.max_window = int(max_window)
        self.min_area = int(min_area)
        self.max_area = int(max_area)
        self.last = {}

    @staticmethod
    def _window_start(center, length, extent, component_start,
                      component_size):
        start = int(round(center - length / 2.0))
        start = min(max(start, 0), extent - length)
        if component_size <= length:
            start = max(start, component_start + component_size - length)
            start = min(start, component_start)
            start = min(max(start, 0), extent - length)
        return start

    def __call__(self, image, label):
        height, width = image.shape[:2]
        mask = (label > 0).astype(np.uint8)
        if int(mask.sum()) == 0:
            self.last = {"branch": "empty"}
            return [image, label]
        count, _, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8)
        components = []
        for index in range(1, count):
            x, y, w, h, area = [int(v) for v in stats[index]]
            components.append(dict(
                area=area, x=x, y=y, w=w, h=h,
                cx=float(centroids[index][0]), cy=float(centroids[index][1])))
        small = [item for item in components
                 if self.min_area <= item["area"] <= self.max_area]
        pool = small if small else components
        weights = [1.0 / max(item["area"], 1) for item in pool]
        selected = random.choices(pool, weights=weights, k=1)[0]
        low = min(self.min_window, height, width)
        high = min(self.max_window, height, width)
        window = random.randint(low, high)
        top = self._window_start(
            selected["cy"], window, height, selected["y"], selected["h"])
        left = self._window_start(
            selected["cx"], window, width, selected["x"], selected["w"])
        img_crop = image[top:top + window, left:left + window]
        label_crop = label[top:top + window, left:left + window]
        image_out = cv2.resize(
            img_crop, (self.output_size, self.output_size),
            interpolation=cv2.INTER_LINEAR)
        label_out = cv2.resize(
            label_crop, (self.output_size, self.output_size),
            interpolation=cv2.INTER_NEAREST)
        self.last = {"branch": "small" if small else "fallback",
                     "window": window, "top": top, "left": left,
                     "component_area": selected["area"]}
        return [image_out, label_out]


class CropBranch(object):
    """Mutually exclusive crop branch: Aug-4 / Aug-3 / identity."""

    def __init__(self, output_size=256, small_probability=None,
                 zoom_probability=None, min_window=None, max_window=None,
                 min_area=None, max_area=None):
        if small_probability is None:
            small_probability = AUGMENTATION_DEFAULTS["small_object_crop_p"]
        if zoom_probability is None:
            zoom_probability = AUGMENTATION_DEFAULTS["zoom_crop_p"]
        window = AUGMENTATION_DEFAULTS["small_object_window"]
        if min_window is None:
            min_window = window[0]
        if max_window is None:
            max_window = window[1]
        total = small_probability + zoom_probability
        if small_probability < 0 or zoom_probability < 0 or total > 1.0:
            raise ValueError("invalid crop branch probabilities")
        self.small_probability = float(small_probability)
        self.zoom_probability = float(zoom_probability)
        self.output_size = int(output_size)
        self.small = SmallObjectCenterCrop(
            output_size, min_window, max_window, min_area, max_area)
        self.zoom = ZoomRandomCrop(output_size=output_size)
        self.counts = {key: 0 for key in CROP_BRANCH_KEYS}
        self.last_branch = "none"
        self.last_detail = "none"

    def __call__(self, image, label):
        draw = random.random()
        if draw < self.small_probability:
            image, label = self.small(image, label)
            detail = getattr(self.small, "last", None)
            outcome = (detail.get("branch", "small")
                       if isinstance(detail, dict) else "small")
            if outcome not in CROP_BRANCH_KEYS:
                raise ValueError(f"unknown crop branch outcome: {outcome}")
            self.last_branch = outcome
            self.last_detail = outcome
        elif draw < self.small_probability + self.zoom_probability:
            self.last_branch = "zoom"
            image, label = self.zoom(image, label)
            self.last_detail = "zoom"
        else:
            self.last_branch = "none"
            self.last_detail = "none"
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
        self.counts = {"shared": 0, "independent": 0, "none": 0}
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
    """Normalize both RGB dates and binarize the 0/255 change mask.

    Accepts uint8 inputs in [0, 255] and float inputs already in [0, 1]
    (for example after a photometric augmentation branch).
    """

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
    """Convert numpy arrays to PyTorch tensors"""

    def __init__(self, scale=1):
        self.scale = scale

    def __call__(self, image, label):
        if self.scale != 1:
            h, w = label.shape[:2]
            image = cv2.resize(image, (w, h))
            label = cv2.resize(
                label,
                (int(w / self.scale), int(h / self.scale)),
                interpolation=cv2.INTER_NEAREST
            )

        image = np.ascontiguousarray(image.transpose((2, 0, 1)))

        image_tensor = torch.from_numpy(image)
        label_tensor = torch.LongTensor(
            np.array(label, dtype=np.int_)
        ).unsqueeze(0)

        return [image_tensor, label_tensor]


class Compose(object):
    """Compose multiple transforms"""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, *args):
        for t in self.transforms:
            args = t(*args)
        return args
