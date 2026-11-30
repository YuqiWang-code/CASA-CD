import numpy as np


###################       metrics      ###################
class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.initialized = False
        self.val = None
        self.avg = None
        self.sum = None
        self.count = None

    def initialize(self, val, weight):
        self.val = val
        self.avg = val
        self.sum = val * weight
        self.count = weight
        self.initialized = True

    def update(self, val, weight=1):
        if not self.initialized:
            self.initialize(val, weight)
        else:
            self.add(val, weight)

    def add(self, val, weight):
        self.val = val
        self.sum += val * weight
        self.count += weight
        self.avg = self.sum / self.count

    def value(self):
        return self.val

    def average(self):
        return self.avg

    def get_scores(self):
        scores_dict = cm2score(self.sum)
        return scores_dict

    def clear(self):
        self.initialized = False


###################      cm metrics      ###################
class ConfuseMatrixMeter(AverageMeter):
    """Computes and stores the average and current value"""

    def __init__(self, n_class):
        super(ConfuseMatrixMeter, self).__init__()
        self.n_class = n_class

    def update_cm(self, pr, gt, weight=1):
        """获得当前混淆矩阵，并计算当前F1得分，并更新混淆矩阵"""
        val = get_confuse_matrix(num_classes=self.n_class, label_gts=gt, label_preds=pr)
        self.update(val, weight)
        current_score = cm2F1(val)
        return current_score

    def get_scores(self):
        scores_dict = cm2score(self.sum)
        return scores_dict


def harmonic_mean(xs):
    harmonic_mean = len(xs) / sum((x + 1e-6) ** -1 for x in xs)
    return harmonic_mean


def cm2F1(confusion_matrix):
    hist = confusion_matrix
    tp = hist[1, 1]
    fn = hist[1, 0]
    fp = hist[0, 1]
    tn = hist[0, 0]
    # recall
    recall = tp / (tp + fn + np.finfo(np.float32).eps)
    # precision
    precision = tp / (tp + fp + np.finfo(np.float32).eps)
    # F1 score
    f1 = 2 * recall * precision / (recall + precision + np.finfo(np.float32).eps)
    return f1


def cm2score(confusion_matrix):
    hist = confusion_matrix
    tp = hist[1, 1]
    fn = hist[1, 0]
    fp = hist[0, 1]
    tn = hist[0, 0]
    # acc
    oa = (tp + tn) / (tp + fn + fp + tn + np.finfo(np.float32).eps)
    # recall
    recall = tp / (tp + fn + np.finfo(np.float32).eps)
    # precision
    precision = tp / (tp + fp + np.finfo(np.float32).eps)
    # F1 score
    f1 = 2 * recall * precision / (recall + precision + np.finfo(np.float32).eps)
    # IoU
    iou = tp / (tp + fp + fn + np.finfo(np.float32).eps)
    # pre
    pre = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (tp + fp + tn + fn) ** 2
    # kappa
    kappa = (oa - pre) / (1 - pre)
    score_dict = {'Kappa': kappa, 'IoU': iou, 'F1': f1, 'OA': oa, 'recall': recall, 'precision': precision, 'Pre': pre}
    return score_dict


def get_confuse_matrix(num_classes, label_gts, label_preds):
    """计算一组预测的混淆矩阵"""

    def __fast_hist(label_gt, label_pred):
        """
        Collect values for Confusion Matrix
        For reference, please see: https://en.wikipedia.org/wiki/Confusion_matrix
        :param label_gt: <np.array> ground-truth
        :param label_pred: <np.array> prediction
        :return: <np.ndarray> values for confusion matrix
        """
        mask = (label_gt >= 0) & (label_gt < num_classes)
        hist = np.bincount(num_classes * label_gt[mask].astype(int) + label_pred[mask],
                           minlength=num_classes ** 2).reshape(num_classes, num_classes)
        return hist

    confusion_matrix = np.zeros((num_classes, num_classes))
    for lt, lp in zip(label_gts, label_preds):
        confusion_matrix += __fast_hist(lt.flatten(), lp.flatten())
    return confusion_matrix

###################   small-object components   ###################
def _row_runs(row):
    """Half-open [start, end) runs of True pixels in one row."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
    return edges[0::2], edges[1::2]


def component_stats(prediction, target):
    """GT 8-connected components with their predicted pixel coverage.

    Components are built from row runs with a union-find over adjacent rows, so
    no ``(HW)^2`` neighbour matrix is needed.  Each run in a row links to every
    run of the next row that touches it (8-connectivity); the upper-row pointer
    is shared across lower runs so one wide run can join several lower runs.
    Returns ``[(area, covered_pixels), ...]``.
    """
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    starts, ends, rows = [], [], []
    for y in range(target.shape[0]):
        start, end = _row_runs(target[y])
        starts.extend(start.tolist())
        ends.extend(end.tolist())
        rows.extend([y] * len(start))
    count = len(starts)
    if count == 0:
        return []
    parent = list(range(count))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    offsets = np.searchsorted(np.asarray(rows), np.arange(target.shape[0] + 1))
    for y in range(target.shape[0] - 1):
        left, right = offsets[y], offsets[y + 1]
        below_left, below_right = offsets[y + 1], offsets[y + 2]
        i = left
        for j in range(below_left, below_right):
            while i < right and ends[i] < starts[j]:
                i += 1
            k = i
            while k < right and starts[k] <= ends[j]:
                ra, rb = find(k), find(j)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                k += 1
    areas, covered = {}, {}
    for index in range(count):
        root = find(index)
        areas[root] = areas.get(root, 0) + int(ends[index] - starts[index])
        hits = int(prediction[rows[index], starts[index]:ends[index]].sum())
        covered[root] = covered.get(root, 0) + hits
    return [(area, covered.get(root, 0)) for root, area in areas.items()]


class ComponentRecall:
    """Small-object recall over GT components, stratified at 256x256 resolution.

    Per area stratum it accumulates GT components (component recall at the
    ``coverage`` rule), GT pixels and predicted pixels (pixel recall), plus
    background false positives outside the GT foreground.
    """

    strata = ((1, 16), (17, 64), (65, 256), (257, None))
    labels = ("1-16", "17-64", "65-256", "257+")

    def __init__(self, coverage=0.5):
        self.coverage = coverage
        self.components = np.zeros(len(self.labels), dtype=np.int64)
        self.detected = np.zeros(len(self.labels), dtype=np.int64)
        self.gt_pixels = np.zeros(len(self.labels), dtype=np.int64)
        self.tp_pixels = np.zeros(len(self.labels), dtype=np.int64)
        self.predicted_pixels = 0
        self.gt_positive_pixels = 0
        self.background_pixels = 0
        self.images = 0

    def update(self, prediction, target):
        """Accumulate the dataset counters and return per-image (total, detected)."""
        predicted = np.asarray(prediction, dtype=bool)
        truth = np.asarray(target, dtype=bool)
        per_image = []
        for index in range(predicted.shape[0]):
            self.images += 1
            total = detected = 0
            covered = 0
            for area, hits in component_stats(predicted[index], truth[index]):
                covered += hits
                total += 1
                stratum = len(self.labels) - 1
                for position, (low, high) in enumerate(self.strata):
                    if area >= low and (high is None or area <= high):
                        stratum = position
                        break
                self.components[stratum] += 1
                self.gt_pixels[stratum] += area
                self.tp_pixels[stratum] += hits
                if hits / area >= self.coverage:
                    self.detected[stratum] += 1
                    detected += 1
            positive = int(truth[index].sum())
            self.predicted_pixels += int(predicted[index].sum())
            self.gt_positive_pixels += positive
            self.background_pixels += int(truth[index].size - positive)
            per_image.append((total, detected, covered))
        return per_image

    def scores(self):
        def ratio(numerator, denominator):
            return float(numerator) / float(denominator) if denominator else None

        by_area = {label: dict(components=int(components), detected=int(detected),
                               component_recall=ratio(detected, components),
                               gt_pixels=int(pixels), tp_pixels=int(tp),
                               pixel_recall=ratio(tp, pixels))
                   for label, components, detected, pixels, tp in zip(
                       self.labels, self.components, self.detected,
                       self.gt_pixels, self.tp_pixels)}
        total_components, total_detected = int(self.components.sum()), int(self.detected.sum())
        total_pixels, total_tp = int(self.gt_pixels.sum()), int(self.tp_pixels.sum())
        false_positive = self.predicted_pixels - total_tp
        return dict(
            definition=dict(connectivity="8-connected GT components",
                            coverage="predicted pixels / component area",
                            detected_at=self.coverage,
                            strata="GT component area in pixels at 256x256",
                            threshold=0.5),
            images=self.images,
            overall=dict(components=total_components, detected=total_detected,
                         component_recall=ratio(total_detected, total_components),
                         gt_pixels=total_pixels, tp_pixels=total_tp,
                         pixel_recall=ratio(total_tp, total_pixels),
                         predicted_pixels=self.predicted_pixels,
                         gt_positive_pixels=self.gt_positive_pixels),
            by_area=by_area,
            background=dict(fp_pixels=int(false_positive),
                            background_pixels=int(self.background_pixels),
                            fp_rate=ratio(false_positive, self.background_pixels)))

