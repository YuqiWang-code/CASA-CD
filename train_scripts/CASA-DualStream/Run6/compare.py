"""Rebuild the five-arm / ten-job comparison from downloaded Run6 artifacts."""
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
DEPLOY_LINE = re.compile(r"\[DEPLOY-CHECK\]\s*maxdiff=([^ ]+)")
TIME_SCOPE = re.compile(r"\[TIME-SCOPE\]\s*complete_run")
REQUIRED_FILES = (
    "train_log.txt", "result.json", "run_manifest.json",
    "evaluation_manifest.json", "deploy_check.json", "per_image_cm.npz",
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


def parse_test_block(block, arm, dataset):
    metrics = METRIC_LINE.findall(block)
    if len(metrics) != 1:
        return None, f"complete TEST block has {len(metrics)} six-metric lines"
    values = METRIC_LINE.search(block).groupdict()
    metrics = {key: float(values[key]) for key in METRIC_KEYS}
    epoch = BEST_EPOCH.search(block)
    source = SELECTION_SOURCE.search(block)
    if epoch is None or source is None:
        return None, "TEST block lacks [BEST-EPOCH] or [SELECTION-SOURCE]"
    if f"[MODE] casa_dualstream_run6_{arm}" not in block.splitlines():
        return None, "TEST block [MODE] mismatch"
    if f"[DATASET] {dataset}" not in block.splitlines():
        return None, "TEST block [DATASET] mismatch"
    if not TIME_SCOPE.search(block):
        return None, "TEST block lacks complete_run time scope"
    deploy = DEPLOY_LINE.search(block)
    return dict(
        metrics=metrics, best_epoch=int(epoch.group(1)),
        selection_source=source.group(1),
        deploy_max_diff=float(deploy.group(1)) if deploy else None,
    ), None


def _finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _metadata(result, manifest, arm, dataset, issues):
    if result is not None and not _finite_number(result.get("evidence_weight")):
        issues.append(f"{arm}/{dataset}: result evidence_weight is invalid")
    if manifest is None:
        return dict(protocol=None, selection=None, seed=None,
                    attention_seed=None, evidence_weight=None)
    config = manifest.get("config")
    if not isinstance(config, dict):
        issues.append(f"{arm}/{dataset}: run_manifest config is missing")
        config = {}
    return dict(
        protocol=result.get("protocol") if result is not None else None,
        selection=(result.get("selection_split") if result is not None
                   else None),
        seed=config.get("seed"),
        attention_seed=config.get("attention_seed"),
        evidence_weight=(result.get("evidence_weight") if result is not None
                         else None),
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


def _check_per_image(path, arm, dataset, expected_weight, result_metrics,
                     log_metrics, issues):
    if not path.is_file():
        return
    try:
        with np.load(path, allow_pickle=False) as data:
            required = ("index", "tp", "fp", "fn")
            missing = [key for key in required if key not in data.files]
            if missing:
                issues.append(f"{arm}/{dataset}: per_image_cm.npz missing {missing}")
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
        issues.append(f"{arm}/{dataset}: invalid per_image_cm.npz: {error}")
        return
    if table.ndim != 2 or table.shape[1] != 4 or len(table) == 0:
        issues.append(f"{arm}/{dataset}: invalid per-image row shape")
        return
    if not np.array_equal(table[:, 0], np.arange(len(table), dtype=np.int64)):
        issues.append(f"{arm}/{dataset}: per-image indices are not contiguous")
    if np.any(table[:, 1:] < 0):
        issues.append(f"{arm}/{dataset}: per-image counts are negative")
    if meta.get("protocol") != C.PROTOCOL:
        issues.append(f"{arm}/{dataset}: per-image protocol mismatch")
    if meta.get("arm") != arm or meta.get("dataset") != dataset:
        issues.append(f"{arm}/{dataset}: per-image arm/dataset mismatch")
    if meta.get("split") != "test":
        issues.append(f"{arm}/{dataset}: per-image split is not test")
    if meta.get("threshold") != 0.5:
        issues.append(f"{arm}/{dataset}: per-image threshold is not 0.5")
    if meta.get("selection_split") != C.SELECTION:
        issues.append(f"{arm}/{dataset}: per-image selection split mismatch")
    if meta.get("evidence_weight") != expected_weight:
        issues.append(f"{arm}/{dataset}: per-image evidence weight mismatch")
    images = meta.get("images")
    list_entries = meta.get("list_entries")
    if images != len(table) or list_entries != len(table) or len(table) == 0:
        issues.append(
            f"{arm}/{dataset}: per-image rows={len(table)} images={images} "
            f"list_entries={list_entries}")
    list_path = meta.get("list_path")
    normalized = (
        Path(list_path.replace("\\", "/")).as_posix()
        if isinstance(list_path, str) else "")
    if not normalized.endswith("/list/test.txt"):
        issues.append(f"{arm}/{dataset}: per-image list path is invalid")
    digest = meta.get("list_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        issues.append(f"{arm}/{dataset}: per-image list hash is invalid")
    summary = _per_image_summary(table)
    for key in ("precision", "recall", "F1"):
        if result_metrics is not None:
            value = result_metrics.get(key)
            if not _finite_number(value) or abs(float(value) - summary[key]) > 2e-6:
                issues.append(
                    f"{arm}/{dataset}: per-image {key}={summary[key]:.9f} "
                    f"does not match result.json {value!r}")
        if log_metrics is not None:
            if abs(log_metrics[key] - summary[key]) > 2e-6:
                issues.append(
                    f"{arm}/{dataset}: per-image {key}={summary[key]:.9f} "
                    f"does not match TEST log {log_metrics[key]:.6f}")


def validate_job(arm, dataset, directory):
    """Validate one job's complete artifact set and return a report row."""
    directory = Path(directory)
    issues = []
    for name in REQUIRED_FILES:
        if not (directory / name).is_file():
            issues.append(f"missing artifact {arm}/{dataset}/{name}")
    result = _load_json(directory / "result.json", "result.json", issues)
    manifest = _load_json(directory / "run_manifest.json", "run_manifest.json", issues)
    evaluation = _load_json(
        directory / "evaluation_manifest.json", "evaluation_manifest.json", issues)
    deploy = _load_json(directory / "deploy_check.json", "deploy_check.json", issues)
    metadata = _metadata(result, manifest, arm, dataset, issues)
    expected_weight = C.evidence_weight(arm)

    log_path = directory / "train_log.txt"
    block = None
    log_metrics = None
    if log_path.is_file():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        blocks = split_complete_test_blocks(text)
        parsed = []
        for candidate in blocks:
            info, parse_issue = parse_test_block(candidate, arm, dataset)
            if info is not None:
                parsed.append(info)
            elif parse_issue:
                issues.append(f"{arm}/{dataset}: {parse_issue}")
        if not parsed:
            issues.append(f"{arm}/{dataset}: no valid complete TEST RESULTS block")
        else:
            block = parsed[-1]
            log_metrics = block["metrics"]
    else:
        issues.append(f"{arm}/{dataset}: missing train_log.txt")

    result_metrics = None
    if result is not None:
        expected_result = dict(
            protocol=C.PROTOCOL, arm=arm, dataset_name=dataset,
            selection_split=C.SELECTION, evidence_weight=expected_weight)
        for key, expected in expected_result.items():
            if result.get(key) != expected:
                issues.append(
                    f"{arm}/{dataset}: result.json {key}={result.get(key)!r} "
                    f"!= {expected!r}")
        if result.get("independent_test") is not (C.SELECTION == "val"):
            issues.append(
                f"{arm}/{dataset}: result.json independent_test="
                f"{result.get('independent_test')!r}")
        if result.get("test_primary_threshold") != 0.5:
            issues.append(f"{arm}/{dataset}: result.json primary threshold != 0.5")
        values = result.get("metrics")
        if not isinstance(values, dict):
            issues.append(f"{arm}/{dataset}: result.json metrics is missing")
        else:
            result_metrics = {}
            for key in METRIC_KEYS:
                value = values.get(key)
                if not _finite_number(value):
                    issues.append(
                        f"{arm}/{dataset}: result.json metrics.{key} is invalid")
                    continue
                result_metrics[key] = float(value)
                if log_metrics is not None and abs(
                        float(value) - log_metrics[key]) > 1e-6:
                    issues.append(
                        f"{arm}/{dataset}: metric {key} result={float(value):.9f} "
                        f"!= log={log_metrics[key]:.6f}")
        if block is not None:
            if result.get("best_epoch") != block["best_epoch"]:
                issues.append(
                    f"{arm}/{dataset}: best_epoch result={result.get('best_epoch')!r} "
                    f"!= log={block['best_epoch']}")
            if result.get("best_selection_source") != block["selection_source"]:
                issues.append(
                    f"{arm}/{dataset}: best selection source mismatch")
            if (block["deploy_max_diff"] is not None
                    and _finite_number(result.get("deploy_max_diff"))
                    and abs(float(result["deploy_max_diff"])
                            - block["deploy_max_diff"]) > 1e-9):
                issues.append(f"{arm}/{dataset}: deploy maxdiff differs from log")
        if result.get("deploy_verification") != "strict_fp32_fold_v1":
            issues.append(f"{arm}/{dataset}: result deploy verification mismatch")
        if result.get("deploy_binary_disagreement") != 0:
            issues.append(f"{arm}/{dataset}: result binary disagreement is nonzero")

    if manifest is not None:
        config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
        expected_spec = dict(
            protocol=C.PROTOCOL, arm=arm, dataset_name=dataset,
            selection_split=C.SELECTION, seed=C.SEED, attention_seed=C.SEED,
            evidence_weight=expected_weight)
        for key, expected in expected_spec.items():
            if config.get(key) != expected:
                issues.append(
                    f"{arm}/{dataset}: run_manifest config.{key}="
                    f"{config.get(key)!r} != {expected!r}")
        # train_CASA.py stores protocol inside manifest["config"]; verify the
        # config copy above and the result/config agreement below instead of
        # requiring a duplicate top-level field that real runs never write.
        for key, expected in (
                ("dataset_name", dataset),
                ("selection_split", C.SELECTION),
                ("independent_test", C.SELECTION == "val"),
                ("guide_weight", 0.0 if arm == "WO_ATTN" else C.GUIDE_WEIGHT)):
            if manifest.get(key) != expected:
                issues.append(
                    f"{arm}/{dataset}: run_manifest {key}="
                    f"{manifest.get(key)!r} != {expected!r}")
        if result is not None:
            for key in ("protocol", "selection_split", "evidence_weight"):
                if result.get(key) != config.get(key):
                    issues.append(
                        f"{arm}/{dataset}: result/run_manifest {key} disagree")

    if deploy is not None:
        if deploy.get("policy") != "strict_fp32_fold_v1":
            issues.append(f"{arm}/{dataset}: deploy policy mismatch")
        if deploy.get("tolerance") != 2e-4:
            issues.append(f"{arm}/{dataset}: deploy tolerance mismatch")
        max_diff = deploy.get("max_diff")
        if not _finite_number(max_diff) or float(max_diff) > 2e-4:
            issues.append(f"{arm}/{dataset}: deploy max_diff is invalid")
        if deploy.get("binary_disagreement") != 0:
            issues.append(f"{arm}/{dataset}: deploy binary disagreement is nonzero")
        if result is not None and _finite_number(result.get("deploy_max_diff")):
            if abs(float(result["deploy_max_diff"]) - float(max_diff)) > 1e-12:
                issues.append(f"{arm}/{dataset}: result/deploy_check max_diff disagree")

    if evaluation is not None:
        required_eval = (
            "protocol", "dataset_name", "deploy_verification", "tolerance",
            "source_files", "selection_split", "independent_test",
            "test_primary_threshold", "evidence_weight",
            "deep_supervision_weights", "deep_supervision_keys", "ema",
            "best_selection_source", "best_epoch")
        missing = [key for key in required_eval if key not in evaluation]
        if missing:
            issues.append(
                f"{arm}/{dataset}: evaluation_manifest missing {missing}")
        for key, expected in (
                ("protocol", C.PROTOCOL), ("dataset_name", dataset),
                ("selection_split", C.SELECTION),
                ("independent_test", C.SELECTION == "val"),
                ("test_primary_threshold", 0.5),
                ("evidence_weight", expected_weight),
                ("deploy_verification", "strict_fp32_fold_v1")):
            if key in evaluation and evaluation.get(key) != expected:
                issues.append(
                    f"{arm}/{dataset}: evaluation_manifest {key}="
                    f"{evaluation.get(key)!r} != {expected!r}")
        if not isinstance(evaluation.get("source_files"), list) or not evaluation.get("source_files"):
            issues.append(f"{arm}/{dataset}: evaluation_manifest source_files invalid")
        if result is not None:
            if (evaluation.get("best_epoch") != result.get("best_epoch")
                    or evaluation.get("best_selection_source")
                    != result.get("best_selection_source")
                    or evaluation.get("deep_supervision_weights")
                    != result.get("deep_supervision_weights")):
                issues.append(
                    f"{arm}/{dataset}: evaluation_manifest does not match result.json")

    _check_per_image(
        directory / "per_image_cm.npz", arm, dataset, expected_weight,
        result_metrics, log_metrics, issues)

    values = result_metrics or {}
    f1_raw = values.get("F1")
    row = dict(
        arm=arm, dataset=dataset,
        dualstream=C.ARMS[arm]["dualstream"], mccd=C.ARMS[arm]["mccd"],
        attention=C.ARMS[arm]["attention"],
        attention_mode=C.ARMS[arm]["attention_mode"],
        protocol=metadata["protocol"], selection=metadata["selection"],
        seed=metadata["seed"], attention_seed=metadata["attention_seed"],
        evidence_weight=metadata["evidence_weight"],
        f1=None if f1_raw is None else round(f1_raw * 100, 2),
        f1_raw=f1_raw,
        best_epoch=block["best_epoch"] if block is not None else
        (result.get("best_epoch") if result is not None else None),
        recall=None if "recall" not in values else round(values["recall"] * 100, 2),
        precision=None if "precision" not in values else round(values["precision"] * 100, 2),
        deploy_params_m=result.get("deploy_params_m") if result is not None else None,
        trainable_params_m=result.get("total_params_m") if result is not None else None,
        elapsed_seconds=result.get("elapsed_seconds") if result is not None else None,
        complete=not issues)
    return row, issues


def delta(a, b):
    """Difference in percentage points from two F1 fractions."""
    if a is None or b is None:
        return None
    return round((a - b) * 100.0, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(C.ROOT))
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="debug display only; return success despite issues")
    args = parser.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    rows, issues = [], []
    for arm, dataset in C.JOBS:
        row, row_issues = validate_job(arm, dataset, root / arm / dataset)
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
    attention_seed = unique_meta("attention_seed")

    by_key = {(row["arm"], row["dataset"]): row for row in rows}
    pairs = {
        "all_vs_wo_attn": ("ALL", "WO_ATTN"),
        "all_vs_r6_scale": ("ALL", "R6_SCALE"),
        "all_vs_r6_qnorm": ("ALL", "R6_QNORM"),
        "r6_scale_vs_wo_attn": ("R6_SCALE", "WO_ATTN"),
        "r6_scale_vs_r6_match": ("R6_SCALE", "R6_MATCH"),
        "r6_match_vs_r6_qnorm": ("R6_MATCH", "R6_QNORM"),
        "r6_qnorm_vs_wo_attn": ("R6_QNORM", "WO_ATTN"),
    }
    comparisons = {}
    for name, (left_arm, right_arm) in pairs.items():
        comparisons[name] = {}
        for dataset in C.DATASETS:
            left = by_key[(left_arm, dataset)]["f1_raw"]
            right = by_key[(right_arm, dataset)]["f1_raw"]
            comparisons[name][dataset] = delta(left, right)

    complete = len(issues) == 0 and all(row["complete"] for row in rows)
    for row in rows:
        row.pop("f1_raw")
    payload = dict(protocol=protocol, selection=selection, seed=seed,
                   attention_seed=attention_seed, rows=rows,
                   comparisons=comparisons, issues=issues, complete=complete)
    (root / "comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")

    meta_text = "—"
    lines = ["# CASA-DualStream Run6: 5-arm ablation", "",
             "protocol `{}`, selection `{}`, seed `{}`, attention seed `{}`, "
             "test primary threshold 0.5".format(
                 protocol if protocol is not None else meta_text,
                 selection if selection is not None else meta_text,
                 seed if seed is not None else meta_text,
                 attention_seed if attention_seed is not None else meta_text),
             "",
             "| arm | dualstream | MCCD | attention | mode | ev_w | dataset | F1 (%) | R / P (%) | best epoch | deploy (M) | complete |",
             "|---|---|---|---|---|---:|---|---:|---|---:|---:|---|"]
    for row in rows:
        lines.append("| {arm} | {ds_on} | {mccd} | {att} | {mode} | {evw} | {ds} | {f1} | {rp} | {ep} | {p} | {ok} |".format(
            arm=row["arm"], ds_on=row["dualstream"], mccd=row["mccd"],
            att=row["attention"], mode=row["attention_mode"], ds=row["dataset"],
            evw="—" if row["evidence_weight"] is None else row["evidence_weight"],
            f1="—" if row["f1"] is None else f"{row['f1']:.2f}",
            rp="—" if row["recall"] is None else f"{row['recall']:.2f} / {row['precision']:.2f}",
            ep="—" if row["best_epoch"] is None else row["best_epoch"],
            p="—" if row["deploy_params_m"] is None else f"{row['deploy_params_m']:.4f}",
            ok="yes" if row["complete"] else "NO",
        ))
    lines += ["", "## Paired deltas (pp, left − right)", "",
              "| contrast | " + " | ".join(C.DATASETS) + " |",
              "|---|" + "|".join("---:" for _ in C.DATASETS) + "|"]
    for name, values in comparisons.items():
        cells = ["—" if values.get(ds) is None else f"{values[ds]:+.3f}"
                 for ds in C.DATASETS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    missing = [f"{row['arm']}/{row['dataset']}" for row in rows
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
        raise SystemExit("Run6 comparison validation failed")


if __name__ == "__main__":
    main()
