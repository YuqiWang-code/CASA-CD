"""Rebuild the eight-job Run7 comparison from downloaded artifacts."""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

import config as C

METRIC_KEYS = ("recall", "precision", "OA", "F1", "IoU", "Kappa")
METRIC_LINE = re.compile(
    r"Recall=(?P<recall>[0-9.]+)\s*\|\s*Precision=(?P<precision>[0-9.]+)"
    r"\s*\|\s*OA=(?P<OA>[0-9.]+)\s*\|\s*F1=(?P<F1>[0-9.]+)"
    r"\s*\|\s*IoU=(?P<IoU>[0-9.]+)\s*\|\s*Kappa=(?P<Kappa>[0-9.]+)")
BEST_EPOCH = re.compile(r"\[BEST-EPOCH\]\s*(\d+)")
SELECTION_SOURCE = re.compile(r"\[SELECTION-SOURCE\]\s*(online|ema)")
RANK_LINE = re.compile(r"\[RANK-WEIGHT\]\s*([^\s]+)")
DEPLOY_LINE = re.compile(
    r"\[DEPLOY-CHECK\]\s*maxdiff=([^\s]+)"
    r"(?:\s+binary_disagreement=(\d+))?")
TIME_SCOPE = re.compile(r"\[TIME-SCOPE\]\s*complete_run")
REQUIRED_FILES = (
    "train_log.txt", "result.json", "run_manifest.json",
    "evaluation_manifest.json", "deploy_check.json", "per_image_cm.npz",
    "validation_diagnostics.json",
)


def _load_json(path, label, issues):
    path = Path(path)
    if not path.is_file():
        issues.append(f"missing {label}: {path}")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        issues.append(f"invalid {label} {path}: {error}")
        return None
    if not isinstance(data, dict):
        issues.append(f"{label} {path} is not a JSON object")
        return None
    return data


def split_complete_test_blocks(text):
    """Return complete TEST blocks only; an unclosed block is discarded."""
    blocks = []
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        if line == "=== TEST RESULTS ===":
            current = []
        elif line == "=== END TEST RESULTS ===":
            if current is not None:
                blocks.append("\n".join(current))
                current = None
        elif current is not None:
            current.append(raw)
    return blocks


def parse_test_block(block, model_arm, dataset, expected_rank=None):
    metrics = METRIC_LINE.findall(block)
    if len(metrics) != 1:
        return None, f"complete TEST block has {len(metrics)} six-metric lines"
    values = METRIC_LINE.search(block).groupdict()
    metrics = {key: float(values[key]) for key in METRIC_KEYS}
    epoch = BEST_EPOCH.search(block)
    source = SELECTION_SOURCE.search(block)
    if epoch is None or source is None:
        return None, "TEST block lacks [BEST-EPOCH] or [SELECTION-SOURCE]"
    if f"[MODE] casa_dualstream_run7_{model_arm}" not in block.splitlines():
        return None, "TEST block [MODE] mismatch"
    if f"[DATASET] {dataset}" not in block.splitlines():
        return None, "TEST block [DATASET] mismatch"
    if not TIME_SCOPE.search(block):
        return None, "TEST block lacks complete_run time scope"
    rank = RANK_LINE.search(block)
    rank_value = None
    if rank is None:
        return None, "TEST block lacks [RANK-WEIGHT]"
    try:
        rank_value = float(rank.group(1))
    except ValueError:
        return None, "TEST block [RANK-WEIGHT] is invalid"
    if not math.isfinite(rank_value) or rank_value < 0.0:
        return None, "TEST block [RANK-WEIGHT] is invalid"
    if expected_rank is not None and abs(rank_value - float(expected_rank)) > 1e-9:
        return None, f"TEST block rank weight {rank_value} != expected {expected_rank}"
    deploy = DEPLOY_LINE.search(block)
    if deploy is None:
        return None, "TEST block lacks [DEPLOY-CHECK]"
    try:
        deploy_max_diff = float(deploy.group(1))
    except ValueError:
        return None, "TEST block deploy maxdiff is invalid"
    if not math.isfinite(deploy_max_diff) or deploy_max_diff < 0.0:
        return None, "TEST block deploy maxdiff is invalid"
    if deploy.group(2) is None:
        return None, "TEST block lacks binary_disagreement"
    deploy_binary = int(deploy.group(2))
    return dict(
        metrics=metrics, best_epoch=int(epoch.group(1)),
        selection_source=source.group(1),
        rank_weight=rank_value,
        deploy_max_diff=deploy_max_diff,
        deploy_max_diff_text=deploy.group(1),
        deploy_binary_disagreement=deploy_binary,
    ), None


def _finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _number_matches(value, expected, tol=1e-9):
    return (_finite_number(value)
            and abs(float(value) - float(expected)) <= tol)


def _number_list_matches(value, expected, tol=1e-9):
    return (isinstance(value, (list, tuple))
            and len(value) == len(expected)
            and all(_number_matches(item, target, tol)
                    for item, target in zip(value, expected)))


def _metadata(result, manifest, job, dataset, issues):
    model_arm = C.model_arm(job)
    expected_rank = C.rank_weight(job)
    if result is not None:
        if not _number_matches(result.get("rank_weight"), expected_rank):
            issues.append(f"{job}/{dataset}: result rank_weight is invalid")
        if result.get("rank_objective") != (
                C.RANK_OBJECTIVE if expected_rank > 0.0 else None):
            issues.append(f"{job}/{dataset}: result rank_objective mismatch")
    if manifest is None:
        return dict(protocol=None, selection=None, seed=None,
                    interaction_seed=None, rank_weight=None, arm=model_arm)
    config = manifest.get("config")
    if not isinstance(config, dict):
        issues.append(f"{job}/{dataset}: run_manifest config is missing")
        config = {}
    return dict(
        protocol=result.get("protocol") if result is not None else None,
        selection=(result.get("selection_split") if result is not None
                   else None),
        seed=config.get("seed"),
        interaction_seed=config.get("interaction_seed"),
        rank_weight=(result.get("rank_weight") if result is not None
                     else None),
        arm=model_arm,
    )


def _per_image_summary(table):
    eps = float(np.finfo(np.float32).eps)
    tp = int(table[:, 1].sum())
    fp = int(table[:, 2].sum())
    fn = int(table[:, 3].sum())
    recall = tp / (tp + fn + eps)
    precision = tp / (tp + fp + eps)
    f1 = 2.0 * recall * precision / (recall + precision + eps)
    return dict(tp=tp, fp=fp, fn=fn, precision=float(precision),
                recall=float(recall), F1=float(f1))


def _check_per_image(path, job, dataset, expected_rank, result_metrics,
                     log_metrics, issues):
    if not path.is_file():
        return
    model_arm = C.model_arm(job)
    try:
        with np.load(path, allow_pickle=False) as data:
            required = ("index", "tp", "fp", "fn")
            missing = [key for key in required if key not in data.files]
            if missing:
                issues.append(f"{job}/{dataset}: per_image_cm.npz missing {missing}")
                return
            table = np.stack([data[key] for key in required],
                             axis=1).astype(np.int64, copy=False)
            meta = {}
            for key in data.files:
                if key in required:
                    continue
                value = data[key]
                meta[key] = value.item() if value.ndim == 0 else None
    except (OSError, ValueError) as error:
        issues.append(f"{job}/{dataset}: invalid per_image_cm.npz: {error}")
        return
    if table.ndim != 2 or table.shape[1] != 4 or len(table) == 0:
        issues.append(f"{job}/{dataset}: invalid per-image row shape")
        return
    if not np.array_equal(table[:, 0], np.arange(len(table), dtype=np.int64)):
        issues.append(f"{job}/{dataset}: per-image indices are not contiguous")
    if np.any(table[:, 1:] < 0):
        issues.append(f"{job}/{dataset}: per-image counts are negative")
    if meta.get("protocol") != C.PROTOCOL:
        issues.append(f"{job}/{dataset}: per-image protocol mismatch")
    if meta.get("arm") != model_arm or meta.get("dataset") != dataset:
        issues.append(f"{job}/{dataset}: per-image arm/dataset mismatch")
    if meta.get("split") != "test":
        issues.append(f"{job}/{dataset}: per-image split is not test")
    if meta.get("threshold") != 0.5:
        issues.append(f"{job}/{dataset}: per-image threshold is not 0.5")
    if meta.get("selection_split") != C.SELECTION:
        issues.append(f"{job}/{dataset}: per-image selection split mismatch")
    if not _number_matches(meta.get("rank_weight"), expected_rank):
        issues.append(f"{job}/{dataset}: per-image rank weight mismatch")
    images = meta.get("images")
    list_entries = meta.get("list_entries")
    if images != len(table) or list_entries != len(table) or len(table) == 0:
        issues.append(
            f"{job}/{dataset}: per-image rows={len(table)} images={images} "
            f"list_entries={list_entries}")
    list_path = meta.get("list_path")
    normalized = (
        Path(list_path.replace("\\", "/")).as_posix()
        if isinstance(list_path, str) else "")
    if not normalized.endswith("/list/test.txt"):
        issues.append(f"{job}/{dataset}: per-image list path is invalid")
    digest = meta.get("list_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        issues.append(f"{job}/{dataset}: per-image list hash is invalid")
    summary = _per_image_summary(table)
    for key in ("precision", "recall", "F1"):
        if result_metrics is not None:
            value = result_metrics.get(key)
            if not _finite_number(value) or abs(float(value) - summary[key]) > 2e-6:
                issues.append(
                    f"{job}/{dataset}: per-image {key}={summary[key]:.9f} "
                    f"does not match result.json {value!r}")
        if log_metrics is not None:
            if abs(log_metrics[key] - summary[key]) > 2e-6:
                issues.append(
                    f"{job}/{dataset}: per-image {key}={summary[key]:.9f} "
                    f"does not match TEST log {log_metrics[key]:.6f}")


def _check_validation_diagnostics(path, job, dataset, expected_rank,
                                  result, issues):
    """Validate full-val diagnostics and return a compact metric payload."""
    payload = _load_json(path, "validation_diagnostics.json", issues)
    if payload is None:
        return None
    model_arm = C.model_arm(job)
    expected_fields = (
        ("protocol", C.PROTOCOL), ("dataset_name", dataset),
        ("arm", model_arm), ("evaluated_split", "val"),
        ("selection_split", C.SELECTION), ("threshold", 0.5),
        ("rank_objective",
         C.RANK_OBJECTIVE if expected_rank > 0.0 else None),
    )
    for key, expected in expected_fields:
        if payload.get(key) != expected:
            issues.append(
                f"{job}/{dataset}: validation_diagnostics {key}="
                f"{payload.get(key)!r} != {expected!r}")
    if not _number_matches(payload.get("rank_weight"), expected_rank):
        issues.append(
            f"{job}/{dataset}: validation_diagnostics rank_weight mismatch")
    fixed = payload.get("fixed_threshold_metrics")
    if not isinstance(fixed, dict):
        issues.append(
            f"{job}/{dataset}: validation_diagnostics fixed_threshold_metrics missing")
        return None
    for key in ("tp", "fp", "fn"):
        value = fixed.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            issues.append(
                f"{job}/{dataset}: validation diagnostics {key} is invalid")
    tp, fp, fn = fixed.get("tp"), fixed.get("fp"), fixed.get("fn")
    if all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
           for v in (tp, fp, fn)):
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        for key, expected in (("precision", precision), ("recall", recall),
                              ("f1", f1)):
            value = fixed.get(key)
            if not _finite_number(value) or abs(float(value) - expected) > 2e-6:
                issues.append(
                    f"{job}/{dataset}: validation diagnostics fixed {key} "
                    f"{value!r} != {expected:.9f}")
    if result is not None:
        selected_val = result.get("selected_val_f1")
        best_val = result.get("best_selection_f1")
        for key, value in (("selected_val_f1", selected_val),
                           ("best_selection_f1", best_val)):
            if not _finite_number(value) or not 0.0 <= float(value) <= 1.0:
                issues.append(
                    f"{job}/{dataset}: result.json {key} is invalid")
        if _finite_number(selected_val) and _finite_number(best_val):
            if abs(float(selected_val) - float(best_val)) > 2e-6:
                issues.append(
                    f"{job}/{dataset}: result selected/best val F1 disagree")
        if (_finite_number(selected_val) and _finite_number(fixed.get("f1"))
                and abs(float(selected_val) - float(fixed["f1"])) > 2e-6):
            issues.append(
                f"{job}/{dataset}: result selected_val_f1 differs from "
                "validation_diagnostics fixed F1")
    discrimination = payload.get("discrimination")
    spatial = payload.get("spatial")
    if not isinstance(discrimination, dict) or not isinstance(spatial, dict):
        issues.append(
            f"{job}/{dataset}: validation_diagnostics discrimination/spatial missing")
        return None
    for key in ("total_positive", "total_negative"):
        value = discrimination.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            issues.append(
                f"{job}/{dataset}: validation diagnostics {key} is invalid")
    for key in ("ap", "p_at_r80", "p_at_r90", "peak_f1"):
        value = discrimination.get(key)
        if not _finite_number(value) or not 0.0 <= float(value) <= 1.0:
            issues.append(
                f"{job}/{dataset}: validation diagnostics {key} is invalid")
    count = discrimination.get("total_negative")
    for key in ("empty_images", "empty_image_fp_pixels", "small_components",
                "small_components_missed", "large_components",
                "deep_interior_pixels", "deep_interior_tp", "deep_interior_fn",
                "outside_band_change_fn", "outside_band_background_fp"):
        value = spatial.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            issues.append(
                f"{job}/{dataset}: validation diagnostics spatial.{key} invalid")
    peak_threshold = discrimination.get("peak_f1_threshold")
    if (not _finite_number(peak_threshold)
            or not -8.0 <= float(peak_threshold) <= 8.0):
        issues.append(
            f"{job}/{dataset}: validation diagnostics peak_f1_threshold is invalid")
    boundary = spatial.get("boundary_band")
    interior = spatial.get("interior")
    if not isinstance(boundary, dict) or not isinstance(interior, dict):
        issues.append(
            f"{job}/{dataset}: validation diagnostics boundary/interior missing")
        return None
    for block, label in ((boundary, "boundary_band"), (interior, "interior")):
        for key in ("tp", "fp", "fn"):
            value = block.get(key)
            if value is not None and (
                    not isinstance(value, int) or isinstance(value, bool)
                    or value < 0):
                issues.append(
                    f"{job}/{dataset}: validation diagnostics {label}.{key} invalid")
    histogram = payload.get("histogram")
    if not isinstance(histogram, dict):
        issues.append(
            f"{job}/{dataset}: validation_diagnostics histogram missing")
        return None
    bins = histogram.get("bins")
    neg_hist = histogram.get("global_negative_hist")
    deep_hist = histogram.get("deep_interior_positive_hist")
    if (not isinstance(bins, int) or isinstance(bins, bool) or bins <= 0
            or not isinstance(neg_hist, list) or len(neg_hist) != bins
            or not isinstance(deep_hist, list) or len(deep_hist) != bins
            or any(not isinstance(v, int) or isinstance(v, bool) or v < 0
                   for v in neg_hist + deep_hist)):
        issues.append(
            f"{job}/{dataset}: validation diagnostics histogram is invalid")
        return None
    for key, expected in (
            ("score_low", -8.0), ("score_high", 8.0), ("step", 0.002)):
        if not _number_matches(histogram.get(key), expected, tol=1e-12):
            issues.append(
                f"{job}/{dataset}: validation diagnostics histogram {key} is invalid")
    if (sum(neg_hist) != discrimination.get("total_negative")
            or sum(deep_hist) != spatial.get("deep_interior_pixels")
            or histogram.get("deep_interior_pixels")
            != spatial.get("deep_interior_pixels")):
        issues.append(
            f"{job}/{dataset}: validation diagnostics histogram total mismatch")
        return None
    if count is not None and count <= 0:
        issues.append(
            f"{job}/{dataset}: validation diagnostics has no negative pixels")

    def _safe_float(mapping, key):
        value = mapping.get(key)
        return float(value) if _finite_number(value) else None

    def _safe_int(mapping, key):
        value = mapping.get(key)
        return (int(value) if isinstance(value, int)
                and not isinstance(value, bool) else None)

    boundary_tp = _safe_int(boundary, "tp")
    boundary_fp = _safe_int(boundary, "fp")
    boundary_net_tp = (boundary_tp - boundary_fp
                       if boundary_tp is not None and boundary_fp is not None else None)
    compact = dict(
        fixed_tp=_safe_int(fixed, "tp"),
        fixed_fp=_safe_int(fixed, "fp"),
        fixed_fn=_safe_int(fixed, "fn"),
        ap=_safe_float(discrimination, "ap"),
        p_at_r80=_safe_float(discrimination, "p_at_r80"),
        p_at_r90=_safe_float(discrimination, "p_at_r90"),
        peak_f1=_safe_float(discrimination, "peak_f1"),
        peak_f1_threshold=_safe_float(discrimination, "peak_f1_threshold"),
        deep_interior_fn=_safe_int(spatial, "deep_interior_fn"),
        large_components=_safe_int(spatial, "large_components"),
        small_component_miss_rate=_safe_float(spatial, "small_component_miss_rate"),
        boundary_net_tp=boundary_net_tp,
        interior_net_tp=_safe_int(interior, "tp"),
        equal_fp_deep_interior_fn=None,
    )
    return dict(summary=compact, histogram=histogram, spatial=spatial,
                fixed=fixed)


def equal_fp_deep_interior_fn(diagnostics, target_fp):
    """Interpolate deep-interior FN at an external equal-FP budget.

    The diagnostic histogram is a fixed -8..8 raw-logit grid (8000 bins).
    ``target_fp`` is usually the B baseline's full-val FP count at 0.5.
    """
    if not isinstance(diagnostics, dict):
        return None
    fixed = diagnostics.get("fixed", {})
    spatial = diagnostics.get("spatial", {})
    histogram = diagnostics.get("histogram", {})
    if not all(isinstance(part, dict) for part in (fixed, spatial, histogram)):
        return None
    if target_fp is None or not _finite_number(target_fp) or target_fp < 0:
        return None
    own_fp = fixed.get("fp")
    own_deep_fn = spatial.get("deep_interior_fn")
    if (isinstance(own_fp, int) and isinstance(own_deep_fn, int)
            and int(round(float(target_fp))) == own_fp):
        return int(own_deep_fn)
    neg_hist = histogram.get("global_negative_hist")
    deep_hist = histogram.get("deep_interior_positive_hist")
    if (not isinstance(neg_hist, list) or not isinstance(deep_hist, list)
            or len(neg_hist) != len(deep_hist) or not neg_hist):
        return None
    fp_levels = [0]
    fn_levels = [int(sum(deep_hist))]
    fp_total = 0
    fn_total = fn_levels[0]
    for neg, deep in zip(reversed(neg_hist), reversed(deep_hist)):
        fp_total += int(neg)
        fn_total -= int(deep)
        fp_levels.append(fp_total)
        fn_levels.append(fn_total)
    if float(target_fp) >= fp_levels[-1]:
        return float(fn_levels[-1])
    return float(np.interp(float(target_fp), fp_levels, fn_levels))


def validate_job(job, dataset, directory):
    """Validate one Run7 job's complete artifact set and return a report row."""
    directory = Path(directory)
    issues = []
    model_arm = C.model_arm(job)
    expected_rank = C.rank_weight(job)
    for name in REQUIRED_FILES:
        if not (directory / name).is_file():
            issues.append(f"missing artifact {job}/{dataset}/{name}")
    result = _load_json(directory / "result.json", "result.json", issues)
    manifest = _load_json(directory / "run_manifest.json", "run_manifest.json", issues)
    evaluation = _load_json(
        directory / "evaluation_manifest.json", "evaluation_manifest.json", issues)
    deploy = _load_json(directory / "deploy_check.json", "deploy_check.json", issues)
    metadata = _metadata(result, manifest, job, dataset, issues)

    log_path = directory / "train_log.txt"
    block = None
    log_metrics = None
    if log_path.is_file():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        blocks = split_complete_test_blocks(text)
        parsed = []
        for candidate in blocks:
            info, parse_issue = parse_test_block(
                candidate, model_arm, dataset, expected_rank)
            if info is not None:
                parsed.append(info)
            elif parse_issue:
                issues.append(f"{job}/{dataset}: {parse_issue}")
        if not parsed:
            issues.append(f"{job}/{dataset}: no valid complete TEST RESULTS block")
        else:
            block = parsed[-1]
            log_metrics = block["metrics"]
    else:
        issues.append(f"{job}/{dataset}: missing train_log.txt")

    result_metrics = None
    if result is not None:
        expected_result = dict(
            protocol=C.PROTOCOL, arm=model_arm, dataset_name=dataset,
            selection_split=C.SELECTION, rank_weight=expected_rank,
            rank_objective=(C.RANK_OBJECTIVE if expected_rank > 0.0 else None))
        for key, expected in expected_result.items():
            value = result.get(key)
            if key == "rank_weight":
                if not _number_matches(value, expected):
                    issues.append(
                        f"{job}/{dataset}: result.json {key}={value!r} != {expected!r}")
            elif value != expected:
                issues.append(
                    f"{job}/{dataset}: result.json {key}={value!r} != {expected!r}")
        if result.get("independent_test") is not (C.SELECTION == "val"):
            issues.append(
                f"{job}/{dataset}: result.json independent_test="
                f"{result.get('independent_test')!r}")
        if result.get("test_primary_threshold") != 0.5:
            issues.append(f"{job}/{dataset}: result.json primary threshold != 0.5")
        values = result.get("metrics")
        if not isinstance(values, dict):
            issues.append(f"{job}/{dataset}: result.json metrics is missing")
        else:
            result_metrics = {}
            for key in METRIC_KEYS:
                value = values.get(key)
                if not _finite_number(value):
                    issues.append(
                        f"{job}/{dataset}: result.json metrics.{key} is invalid")
                    continue
                result_metrics[key] = float(value)
                if log_metrics is not None and abs(
                        float(value) - log_metrics[key]) > 1e-6:
                    issues.append(
                        f"{job}/{dataset}: metric {key} result={float(value):.9f} "
                        f"!= log={log_metrics[key]:.6f}")
        if block is not None:
            if result.get("best_epoch") != block["best_epoch"]:
                issues.append(
                    f"{job}/{dataset}: best_epoch result={result.get('best_epoch')!r} "
                    f"!= log={block['best_epoch']}")
            if result.get("best_selection_source") != block["selection_source"]:
                issues.append(f"{job}/{dataset}: best selection source mismatch")
            if not _finite_number(result.get("deploy_max_diff")):
                issues.append(f"{job}/{dataset}: result deploy_max_diff is invalid")
            elif f"{float(result['deploy_max_diff']):.3e}" != block["deploy_max_diff_text"]:
                issues.append(
                    f"{job}/{dataset}: result deploy maxdiff="
                    f"{float(result['deploy_max_diff']):.3e} differs from log "
                    f"{block['deploy_max_diff_text']} at log precision")
            if result.get("deploy_binary_disagreement") != block["deploy_binary_disagreement"]:
                issues.append(
                    f"{job}/{dataset}: binary disagreement result="
                    f"{result.get('deploy_binary_disagreement')!r} != "
                    f"log={block['deploy_binary_disagreement']}")
            if not _number_matches(block["rank_weight"], expected_rank):
                issues.append(f"{job}/{dataset}: log rank weight mismatch")
        if result.get("deploy_verification") != "strict_fp32_fold_v1":
            issues.append(f"{job}/{dataset}: result deploy verification mismatch")
        if result.get("deploy_binary_disagreement") != 0:
            issues.append(f"{job}/{dataset}: result binary disagreement is nonzero")
        for key, expected in (
                ("max_steps_requested", C.MAX_STEPS[dataset]),
                ("batch_size", C.BATCH_SIZE),
                ("num_workers", C.NUM_WORKERS)):
            value = result.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value != expected:
                issues.append(
                    f"{job}/{dataset}: result.json {key}={value!r} != {expected!r}")
        if not _number_matches(result.get("encoder_lr_mult"),
                               C.ENCODER_LR_MULT[dataset]):
            issues.append(
                f"{job}/{dataset}: result encoder_lr_mult="
                f"{result.get('encoder_lr_mult')!r} != {C.ENCODER_LR_MULT[dataset]!r}")
        if not _number_matches(result.get("ema_decay"), C.EMA_DECAY):
            issues.append(f"{job}/{dataset}: result ema_decay mismatch")
        if result.get("use_ema") is not True:
            issues.append(f"{job}/{dataset}: result use_ema is not true")
        if not _number_list_matches(result.get("deep_supervision_weights"),
                                    C.DEEP_SUPERVISION_WEIGHTS[dataset]):
            issues.append(
                f"{job}/{dataset}: result deep_supervision_weights mismatch")
        optimizer_steps = result.get("optimizer_steps")
        if (not isinstance(optimizer_steps, int) or isinstance(optimizer_steps, bool)
                or optimizer_steps < C.MAX_STEPS[dataset]):
            issues.append(
                f"{job}/{dataset}: result optimizer_steps={optimizer_steps!r} "
                f"does not finish {C.MAX_STEPS[dataset]} steps")

    if manifest is not None:
        config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
        expected_spec = dict(
            protocol=C.PROTOCOL, arm=model_arm, dataset_name=dataset,
            selection_split=C.SELECTION, seed=C.SEED, interaction_seed=C.SEED,
            rank_weight=expected_rank,
            rank_objective=(C.RANK_OBJECTIVE if expected_rank > 0.0 else None))
        for key, expected in expected_spec.items():
            value = config.get(key)
            if key == "rank_weight":
                if not _number_matches(value, expected):
                    issues.append(
                        f"{job}/{dataset}: run_manifest config.{key}="
                        f"{value!r} != {expected!r}")
            elif value != expected:
                issues.append(
                    f"{job}/{dataset}: run_manifest config.{key}="
                    f"{value!r} != {expected!r}")
        for key, expected in (
                ("dataset_name", dataset),
                ("selection_split", C.SELECTION),
                ("independent_test", C.SELECTION == "val")):
            if manifest.get(key) != expected:
                issues.append(
                    f"{job}/{dataset}: run_manifest {key}="
                    f"{manifest.get(key)!r} != {expected!r}")
        if not _number_matches(manifest.get("rank_weight"), expected_rank):
            issues.append(
                f"{job}/{dataset}: run_manifest rank_weight="
                f"{manifest.get('rank_weight')!r} != {expected_rank!r}")
        for key, expected in (
                ("max_steps_requested", C.MAX_STEPS[dataset]),
                ("batch_size", C.BATCH_SIZE),
                ("num_workers", C.NUM_WORKERS)):
            value = config.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value != expected:
                issues.append(
                    f"{job}/{dataset}: run_manifest config.{key}={value!r} != {expected!r}")
        if not _number_matches(config.get("encoder_lr_mult"),
                               C.ENCODER_LR_MULT[dataset]):
            issues.append(
                f"{job}/{dataset}: run_manifest encoder_lr_mult mismatch")
        if not _number_matches(config.get("ema_decay"), C.EMA_DECAY):
            issues.append(f"{job}/{dataset}: run_manifest ema_decay mismatch")
        if config.get("use_ema") is not True:
            issues.append(f"{job}/{dataset}: run_manifest use_ema is not true")
        if not _number_list_matches(config.get("deep_supervision_weights"),
                                    C.DEEP_SUPERVISION_WEIGHTS[dataset]):
            issues.append(
                f"{job}/{dataset}: run_manifest deep_supervision_weights mismatch")
        for key, expected in (
                ("batch_size", C.BATCH_SIZE),
                ("encoder_lr_mult", C.ENCODER_LR_MULT[dataset])):
            if not _number_matches(manifest.get(key), expected):
                issues.append(
                    f"{job}/{dataset}: run_manifest {key}={manifest.get(key)!r} "
                    f"!= {expected!r}")
        if not _number_list_matches(manifest.get("deep_supervision_weights"),
                                    C.DEEP_SUPERVISION_WEIGHTS[dataset]):
            issues.append(
                f"{job}/{dataset}: run_manifest deep_supervision_weights mismatch")
        ema_meta = manifest.get("ema")
        if not isinstance(ema_meta, dict) or ema_meta.get("enabled") is not True:
            issues.append(f"{job}/{dataset}: run_manifest ema metadata invalid")
        elif not _number_matches(ema_meta.get("decay"), C.EMA_DECAY):
            issues.append(f"{job}/{dataset}: run_manifest ema decay mismatch")
        actual_steps = manifest.get("actual_steps")
        if (not isinstance(actual_steps, int) or isinstance(actual_steps, bool)
                or actual_steps < C.MAX_STEPS[dataset]):
            issues.append(
                f"{job}/{dataset}: run_manifest actual_steps={actual_steps!r} "
                f"does not finish {C.MAX_STEPS[dataset]} steps")
        if result is not None:
            steps = result.get("optimizer_steps")
            if (isinstance(steps, int) and not isinstance(steps, bool)
                    and isinstance(actual_steps, int) and not isinstance(actual_steps, bool)
                    and steps != actual_steps):
                issues.append(
                    f"{job}/{dataset}: result optimizer_steps={steps} != "
                    f"manifest actual_steps={actual_steps}")
        if result is not None:
            for key in ("protocol", "selection_split"):
                if result.get(key) != config.get(key):
                    issues.append(
                        f"{job}/{dataset}: result/run_manifest {key} disagree")
            if not _number_matches(result.get("rank_weight"),
                                   config.get("rank_weight")):
                issues.append(
                    f"{job}/{dataset}: result/run_manifest rank_weight disagree")

    if deploy is not None:
        if deploy.get("policy") != "strict_fp32_fold_v1":
            issues.append(f"{job}/{dataset}: deploy policy mismatch")
        if deploy.get("tolerance") != 2e-4:
            issues.append(f"{job}/{dataset}: deploy tolerance mismatch")
        max_diff = deploy.get("max_diff")
        if not _finite_number(max_diff) or float(max_diff) > 2e-4:
            issues.append(f"{job}/{dataset}: deploy max_diff is invalid")
        if deploy.get("binary_disagreement") != 0:
            issues.append(f"{job}/{dataset}: deploy binary disagreement is nonzero")
        if result is not None and _finite_number(result.get("deploy_max_diff")):
            if abs(float(result["deploy_max_diff"]) - float(max_diff)) > 1e-12:
                issues.append(f"{job}/{dataset}: result/deploy_check max_diff disagree")

    if evaluation is not None:
        required_eval = (
            "protocol", "dataset_name", "arm", "rank_weight", "rank_objective",
            "deploy_verification", "tolerance", "source_files",
            "selection_split", "independent_test", "test_primary_threshold",
            "deep_supervision_weights", "deep_supervision_keys", "ema",
            "best_selection_source", "best_epoch", "best_selection_f1",
            "selected_val_f1")
        missing = [key for key in required_eval if key not in evaluation]
        if missing:
            issues.append(
                f"{job}/{dataset}: evaluation_manifest missing {missing}")
        for key, expected in (
                ("protocol", C.PROTOCOL), ("dataset_name", dataset),
                ("arm", model_arm),
                ("rank_objective", (C.RANK_OBJECTIVE if expected_rank > 0.0 else None)),
                ("selection_split", C.SELECTION),
                ("independent_test", C.SELECTION == "val"),
                ("test_primary_threshold", 0.5),
                ("deploy_verification", "strict_fp32_fold_v1")):
            if key in evaluation and evaluation.get(key) != expected:
                issues.append(
                    f"{job}/{dataset}: evaluation_manifest {key}="
                    f"{evaluation.get(key)!r} != {expected!r}")
        if "rank_weight" in evaluation and not _number_matches(
                evaluation.get("rank_weight"), expected_rank):
            issues.append(f"{job}/{dataset}: evaluation_manifest rank_weight mismatch")
        if not isinstance(evaluation.get("source_files"), list) or not evaluation.get("source_files"):
            issues.append(f"{job}/{dataset}: evaluation_manifest source_files invalid")
        if result is not None:
            if (evaluation.get("best_epoch") != result.get("best_epoch")
                    or evaluation.get("best_selection_source")
                    != result.get("best_selection_source")
                    or evaluation.get("deep_supervision_weights")
                    != result.get("deep_supervision_weights")):
                issues.append(
                    f"{job}/{dataset}: evaluation_manifest does not match result.json")
            for key in ("best_selection_f1", "selected_val_f1"):
                a = evaluation.get(key)
                b = result.get(key)
                if not _number_matches(a, b, tol=2e-6):
                    issues.append(
                        f"{job}/{dataset}: evaluation_manifest {key}={a!r} "
                        f"!= result {b!r}")

    diagnostics = _check_validation_diagnostics(
        directory / "validation_diagnostics.json", job, dataset, expected_rank,
        result, issues)

    _check_per_image(
        directory / "per_image_cm.npz", job, dataset, expected_rank,
        result_metrics, log_metrics, issues)

    values = result_metrics or {}
    f1_raw = values.get("F1")
    val_f1_raw = result.get("selected_val_f1") if result is not None else None
    row = dict(
        job=job, model_arm=model_arm, dataset=dataset,
        rank_weight=metadata["rank_weight"],
        protocol=metadata["protocol"], selection=metadata["selection"],
        seed=metadata["seed"], interaction_seed=metadata["interaction_seed"],
        f1=None if f1_raw is None else round(f1_raw * 100, 2),
        f1_raw=f1_raw,
        val_f1=(None if not _finite_number(val_f1_raw)
                else round(float(val_f1_raw) * 100, 2)),
        val_f1_raw=(float(val_f1_raw) if _finite_number(val_f1_raw) else None),
        best_epoch=block["best_epoch"] if block is not None else
        (result.get("best_epoch") if result is not None else None),
        best_selection_source=block["selection_source"] if block is not None else
        (result.get("best_selection_source") if result is not None else None),
        recall=None if "recall" not in values else round(values["recall"] * 100, 2),
        precision=None if "precision" not in values else round(values["precision"] * 100, 2),
        deploy_params_m=result.get("deploy_params_m") if result is not None else None,
        trainable_params_m=result.get("total_params_m") if result is not None else None,
        elapsed_seconds=result.get("elapsed_seconds") if result is not None else None,
        validation=(diagnostics["summary"] if diagnostics is not None else None),
        _diagnostics_payload=diagnostics,
        complete=not issues)
    return row, issues


def delta(a, b):
    """Difference in percentage points from two F1 fractions."""
    if a is None or b is None:
        return None
    return round((a - b) * 100.0, 3)


def _format_validation(value, spec):
    return "—" if not _finite_number(value) else format(float(value), spec)


def format_validation_row(job, dataset, validation):
    """Render one full-val diagnostics markdown row without re-formatting strings."""
    if not isinstance(validation, dict):
        return f"| {job} | {dataset} | " + " | ".join(["—"] * 10) + " |"
    return (
        "| {job} | {ds} | {tp}/{fp}/{fn} | {ap} | {p80} | {p90} | "
        "{peak} | {deep} | {eq} | {miss} | {bn} | {it} |".format(
            job=job, ds=dataset,
            tp="—" if validation.get("fixed_tp") is None else validation["fixed_tp"],
            fp="—" if validation.get("fixed_fp") is None else validation["fixed_fp"],
            fn="—" if validation.get("fixed_fn") is None else validation["fixed_fn"],
            ap=_format_validation(validation.get("ap"), ".4f"),
            p80=_format_validation(validation.get("p_at_r80"), ".4f"),
            p90=_format_validation(validation.get("p_at_r90"), ".4f"),
            peak=_format_validation(validation.get("peak_f1"), ".4f"),
            deep=("—" if validation.get("deep_interior_fn") is None
                  else validation["deep_interior_fn"]),
            eq=("—" if validation.get("equal_fp_deep_interior_fn") is None
                else f"{validation['equal_fp_deep_interior_fn']:.3f}"),
            miss=("—" if validation.get("small_component_miss_rate") is None
                  else f"{validation['small_component_miss_rate']:.4f}"),
            bn=("—" if validation.get("boundary_net_tp") is None
                else validation["boundary_net_tp"]),
            it=("—" if validation.get("interior_net_tp") is None
                else validation["interior_net_tp"]),
        ))


# Paired contrasts required by plan 6.1.  Each pair is resolved only on the
# dataset where both job labels exist.
PAIRS = (
    ("b_r_vs_b", "SYSU-CD-256", "B_R", "B"),
    ("e_r_vs_b_r", "SYSU-CD-256", "E_R", "B_R"),
    ("h_r_vs_e_r", "SYSU-CD-256", "H_R", "E_R"),
    ("e_r_vs_b", "SYSU-CD-256", "E_R", "B"),
    ("h_r_vs_b_r", "SYSU-CD-256", "H_R", "B_R"),
    ("l_vs_b", "LEVIR-CD-256", "L", "B"),
    ("e_vs_l", "LEVIR-CD-256", "E", "L"),
    ("h_vs_e", "LEVIR-CD-256", "H", "E"),
    ("h_vs_l", "LEVIR-CD-256", "H", "L"),
    ("e_vs_b", "LEVIR-CD-256", "E", "B"),
    ("h_vs_b", "LEVIR-CD-256", "H", "B"),
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(C.ROOT))
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="debug display only; return success despite issues")
    args = parser.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    rows, issues = [], []
    for job, dataset in C.JOBS:
        row, row_issues = validate_job(job, dataset, root / job / dataset)
        rows.append(row)
        issues.extend(row_issues)

    def unique_meta(key):
        values = {row[key] for row in rows if row[key] is not None}
        if len(values) > 1:
            issues.append(
                f"inconsistent {key} across jobs: {sorted(map(str, values))}")
            return None
        return next(iter(values)) if values else None

    protocol = unique_meta("protocol")
    selection = unique_meta("selection")
    seed = unique_meta("seed")
    interaction_seed = unique_meta("interaction_seed")

    by_key = {(row["job"], row["dataset"]): row for row in rows}
    diagnostic_payloads = {
        (row["job"], row["dataset"]): row.pop("_diagnostics_payload", None)
        for row in rows
    }
    comparisons = {}
    val_comparisons = {}
    names = []
    for name, _dataset, _left, _right in PAIRS:
        if name not in comparisons:
            comparisons[name] = {dataset: None for dataset in C.DATASETS}
            val_comparisons[name] = {dataset: None for dataset in C.DATASETS}
            names.append(name)
    for name, dataset, left_job, right_job in PAIRS:
        left = by_key.get((left_job, dataset), {}).get("f1_raw")
        right = by_key.get((right_job, dataset), {}).get("f1_raw")
        comparisons[name][dataset] = delta(left, right)
        left_val = by_key.get((left_job, dataset), {}).get("val_f1_raw")
        right_val = by_key.get((right_job, dataset), {}).get("val_f1_raw")
        val_comparisons[name][dataset] = delta(left_val, right_val)

    for row in rows:
        payload = diagnostic_payloads.get((row["job"], row["dataset"]))
        summary = row.get("validation")
        if payload is None or not isinstance(summary, dict):
            continue
        baseline = by_key.get(("B", row["dataset"]), {}).get("validation")
        target_fp = baseline.get("fixed_fp") if isinstance(baseline, dict) else None
        equal_fn = equal_fp_deep_interior_fn(payload, target_fp)
        summary["equal_fp_deep_interior_fn"] = equal_fn
        summary["equal_fp_target"] = target_fp

    complete = len(issues) == 0 and all(row["complete"] for row in rows)
    for row in rows:
        row.pop("f1_raw")
        row.pop("val_f1_raw")
    payload = dict(protocol=protocol, selection=selection, seed=seed,
                   interaction_seed=interaction_seed, rows=rows,
                   comparisons=comparisons, val_comparisons=val_comparisons,
                   issues=issues, complete=complete)
    (root / "comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")

    meta_text = "—"
    lines = ["# CASA-DualStream Run7: 8-job paired comparison", "",
             "protocol `{}`, selection `{}`, seed `{}`, interaction seed `{}`, "
             "test primary threshold 0.5".format(
                 protocol if protocol is not None else meta_text,
                 selection if selection is not None else meta_text,
                 seed if seed is not None else meta_text,
                 interaction_seed if interaction_seed is not None else meta_text),
             "",
             "| job | model arm | R weight | dataset | Test F1 (%) | Val F1 (%) | R / P (%) | best epoch | source | deploy (M) | complete |",
             "|---|---|---:|---|---:|---:|---|---:|---|---:|---|"]
    for row in rows:
        rw = row["rank_weight"]
        lines.append("| {job} | {arm} | {rw} | {ds} | {f1} | {valf1} | {rp} | {ep} | {src} | {p} | {ok} |".format(
            job=row["job"], arm=row["model_arm"],
            rw="—" if rw is None else f"{rw:.2f}", ds=row["dataset"],
            f1="—" if row["f1"] is None else f"{row['f1']:.2f}",
            valf1="—" if row.get("val_f1") is None else f"{row['val_f1']:.2f}",
            rp="—" if row["recall"] is None else f"{row['recall']:.2f} / {row['precision']:.2f}",
            ep="—" if row["best_epoch"] is None else row["best_epoch"],
            src="—" if row["best_selection_source"] is None else row["best_selection_source"],
            p="—" if row["deploy_params_m"] is None else f"{row['deploy_params_m']:.4f}",
            ok="yes" if row["complete"] else "NO",
        ))
    lines += ["", "## Full-val diagnostics (post-selection, threshold 0.5)", "",
              "| job | dataset | fixed TP/FP/FN | AP | P@R80 | P@R90 | peak F1 | deep interior FN | equal-FP deep interior FN | small miss | boundary net TP | interior net TP |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]

    for row in rows:
        v = row.get("validation")
        lines.append(format_validation_row(row["job"], row["dataset"], v))
    lines += ["", "## Paired deltas (pp, left − right)", "",
              "| contrast | dataset | ΔTest F1 | ΔVal F1 |",
              "|---|---|---:|---:|"]
    for name in names:
        for _name, dataset, _left, _right in PAIRS:
            if _name != name:
                continue
            test_value = comparisons[name].get(dataset)
            val_value = val_comparisons[name].get(dataset)
            test_cell = "—" if test_value is None else f"{test_value:+.3f}"
            val_cell = "—" if val_value is None else f"{val_value:+.3f}"
            lines.append(f"| {name} | {dataset} | {test_cell} | {val_cell} |")
    missing = [f"{row['job']}/{row['dataset']}" for row in rows
               if not row["complete"] or row["f1"] is None]
    if missing:
        lines += ["", "Missing/incomplete jobs: " + ", ".join(missing) + "."]
    if issues:
        lines += ["", "## Artifact or metadata issues", ""]
        lines += [f"- {issue}" for issue in issues]
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if issues or not complete:
        if args.allow_incomplete:
            print(f"[COMPARE-INCOMPLETE] {len(issues)} issue(s); debug mode", flush=True)
            return
        raise SystemExit("Run7 comparison validation failed")


if __name__ == "__main__":
    main()
