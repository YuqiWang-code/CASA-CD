#!/usr/bin/env python3
"""Shared paths, completion rules and paired statistics for RepH Run8."""
import json
import math
import re
from pathlib import Path

ARMS = ["cg", "cg_mid_e_plain", "cg_mid_h_plain", "cg_mid_e_rep",
        "cg_mid_h_rep", "cg_mid_o_rep"]
MID_ARMS = tuple(arm for arm in ARMS if arm != "cg")
DATASETS = ["LEVIR-CD-256", "SYSU-CD-256"]
# Paired comparisons required by the v8 plan: every new arm is compared with
# CG and with H-Plain / E-Rep / H-O-Rep (not only with CG).
BASELINES = ["cg", "cg_mid_h_plain", "cg_mid_e_rep", "cg_mid_o_rep"]
PROTOCOL = "rep_h_v8_midtar_v1"
DEFAULT_ROOT = "/home/yqwang/outputs/CASA-CD/CASA-RepH/Run8"
DEFAULT_PYTHON = "/home/yqwang/miniforge3/envs/lsrep/bin/python3"
DEFAULT_PRETRAINED = ("/home/yqwang/projects/CASA-CD/pretrained_weight/"
                      "mobilenet_v2-b0353104.pth")
DEFAULT_DATA_ROOT = "/share_datasets/CD"
STAGE_SPECS = {
    "P1": {"steps": 8000, "seeds": (2333, 2334), "count": 24},
    "P2": {"steps": 40000, "seeds": (2333, 2334, 2335), "count": 36},
    # 缩小规模的 5 臂筛查轮：固定 seed 2333，单库单种子 8K，两库共 10 任务。
    "P1S": {"steps": 8000, "seeds": (2333,),
            "arms": ("cg", "cg_mid_e_rep", "cg_mid_h_plain",
                     "cg_mid_h_rep", "cg_mid_o_rep"),
            "count": 10},
}
SN_SINGS = {
    "cg": "CTRL",
    "cg_mid_e_plain": "Mid-E plain",
    "cg_mid_h_plain": "Mid-H plain",
    "cg_mid_e_rep": "Mid-E rep",
    "cg_mid_h_rep": "Mid-H rep",
    "cg_mid_o_rep": "Mid-O rep",
}


def arm_tar_variant(arm):
    return "cg" if arm == "cg" else arm


def job_key(job):
    return f'{job["dataset"]}|{job["arm"]}|s{job["seed"]}|{job["steps"]}'


def attempt_name(n):
    return f"attempt{n:02d}"


def job_dirs(root, stage, job):
    base = (Path(root) / "outputs" / stage / job["dataset"] / job["arm"]
            / f'seed{job["seed"]}' / f'steps{job["steps"]}')
    ckpt = (Path(root) / "checkpoints" / stage / job["dataset"] / job["arm"]
            / f'seed{job["seed"]}' / f'steps{job["steps"]}')
    return base, ckpt


def attempt_paths(root, stage, job, n):
    out_base, ckpt_base = job_dirs(root, stage, job)
    name = attempt_name(n)
    return out_base / name, ckpt_base / name


def list_attacks(root, stage, job):
    """Return sorted attempt numbers present in outputs or checkpoints."""
    out_base, ckpt_base = job_dirs(root, stage, job)
    numbers = set()
    for base in (out_base, ckpt_base):
        if base.is_dir():
            for child in base.iterdir():
                match = re.fullmatch(r"attempt(\d+)", child.name)
                if match and child.is_dir():
                    numbers.add(int(match.group(1)))
    return sorted(numbers)


def next_attempt_number(root, stage, job):
    numbers = list_attacks(root, stage, job)
    return (numbers[-1] + 1) if numbers else 1


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def validate_completion(job, out_dir, protocol=PROTOCOL):
    """Check that an attempt directory holds a valid, protocol-matching val probe.

    Returns (ok, reason, probe, manifest).  A probe written by another protocol
    or for another arm/seed does not count as completed.
    """
    out_dir = Path(out_dir)
    probe_path = out_dir / "val_probe_result.json"
    if not probe_path.is_file():
        return False, "missing val_probe_result.json", None, None
    probe = read_json(probe_path)
    if not isinstance(probe, dict):
        return False, "unreadable val_probe_result.json", None, None
    if probe.get("protocol") != protocol:
        return False, f'probe protocol {probe.get("protocol")!r} != {protocol!r}', probe, None
    if probe.get("arm") != job["arm"]:
        return False, f'probe arm {probe.get("arm")!r} != {job["arm"]!r}', probe, None
    if probe.get("val_only") is not True:
        return False, "probe was not written in val-only mode", probe, None
    if probe.get("selection_split") != "val" or probe.get("test_evaluated") is not False:
        return False, "probe did not select/report on val only", probe, None
    val = probe.get("val_probe")
    if not isinstance(val, dict) or not isinstance(val.get("F1"), (int, float)) \
            or not math.isfinite(val["F1"]):
        return False, "probe lacks a finite val F1", probe, None
    dep = probe.get("deploy_check")
    if not isinstance(dep, dict) or not isinstance(dep.get("max_diff"), (int, float)):
        return False, "probe lacks deploy_check.max_diff", probe, None
    if float(dep["max_diff"]) > 2e-4:
        return False, f'deploy_check.max_diff={dep["max_diff"]} exceeds 2e-4', probe, None
    manifest = read_json(out_dir / "run_manifest.json")
    if not isinstance(manifest, dict):
        return False, "missing run_manifest.json", probe, None
    expect_variant = arm_tar_variant(job["arm"])
    checks = [
        (manifest.get("protocol") == protocol,
         f'manifest protocol {manifest.get("protocol")!r}'),
        (manifest.get("arm") == job["arm"], f'manifest arm {manifest.get("arm")!r}'),
        (manifest.get("tar_variant") == expect_variant,
         f'manifest tar_variant {manifest.get("tar_variant")!r}'),
        (manifest.get("seed") == job["seed"], f'manifest seed {manifest.get("seed")!r}'),
        (manifest.get("val_only") is True, "manifest val_only is not true"),
        (manifest.get("selection_split") == "val",
         f'manifest selection_split {manifest.get("selection_split")!r}'),
        (Path(str(manifest.get("dataset", ""))).name == job["dataset"],
         f'manifest dataset {manifest.get("dataset")!r}'),
        (manifest.get("max_steps_requested") == job["steps"],
         f'manifest steps {manifest.get("max_steps_requested")!r}'),
        (manifest.get("batch_size") == 32, f'manifest batch_size {manifest.get("batch_size")!r}'),
    ]
    if job["arm"] in MID_ARMS:
        checks.append((manifest.get("mid_arm") == job["arm"],
                       f'manifest mid_arm {manifest.get("mid_arm")!r}'))
        checks.append((isinstance(manifest.get("mid_scale"), (int, float))
                       and manifest["mid_scale"] > 0, "manifest mid_scale missing"))
    for ok, message in checks:
        if not ok:
            return False, message, probe, manifest
    return True, "", probe, manifest


def resolve_completed_attempt(root, stage, job, protocol=PROTOCOL):
    """Latest attempt with a valid completed probe, or None."""
    for n in reversed(list_attacks(root, stage, job)):
        out, _ = attempt_paths(root, stage, job, n)
        ok, _, probe, manifest = validate_completion(job, out, protocol)
        if ok:
            return {"attempt": n, "out_dir": out, "probe": probe, "manifest": manifest}
    return None


def resume_candidate(root, stage, job, excluded_attempts=(), protocol=PROTOCOL):
    """Newest attempt that has a checkpoint and manifest matching this job."""
    for n in reversed(list_attacks(root, stage, job)):
        if n in excluded_attempts:
            continue
        out, ckpt = attempt_paths(root, stage, job, n)
        checkpoint = ckpt / "last.pth"
        if not checkpoint.is_file() or not out.is_dir():
            continue
        ok, reason = resume_compatible(job, out, protocol)
        if not ok:
            continue
        return {"attempt": n, "out_dir": out, "ckpt_dir": ckpt, "resume": True}
    return None


def resume_compatible(job, out_dir, protocol=PROTOCOL):
    """Lightweight pre-check mirroring the train_CASA resume manifest fields."""
    manifest = read_json(Path(out_dir) / "run_manifest.json")
    if not isinstance(manifest, dict):
        return False, "missing run_manifest.json"
    expect_variant = arm_tar_variant(job["arm"])
    checks = [
        (manifest.get("protocol") == protocol, "protocol"),
        (manifest.get("arm") == job["arm"], "arm"),
        (manifest.get("tar_variant") == expect_variant, "tar_variant"),
        (manifest.get("decoder_variant") == "reparam", "decoder_variant"),
        (manifest.get("reparam_mode") == "reparam", "reparam_mode"),
        (manifest.get("module") == "none", "module"),
        (manifest.get("seed") == job["seed"], "seed"),
        (manifest.get("max_steps_requested") == job["steps"], "max_steps_requested"),
        (manifest.get("batch_size") == 32, "batch_size"),
        (manifest.get("val_only") is True, "val_only"),
        (manifest.get("selection_split") == "val", "selection_split"),
        (Path(str(manifest.get("dataset", ""))).name == job["dataset"], "dataset"),
    ]
    if job["arm"] in MID_ARMS:
        checks.append((manifest.get("mid_arm") == job["arm"], "mid_arm"))
        checks.append((manifest.get("mid_scale") is not None, "mid_scale"))
    for ok, name in checks:
        if not ok:
            return False, f"manifest field {name} does not match the job"
    return True, ""


def latest_attempt_reason(root, stage, job, protocol=PROTOCOL):
    numbers = list_attacks(root, stage, job)
    if not numbers:
        return "no attempt directory"
    out, _ = attempt_paths(root, stage, job, numbers[-1])
    ok, reason, _, _ = validate_completion(job, out, protocol)
    return reason if not ok else ""


def mean_std(values):
    vals = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not vals:
        return None, None, 0
    mean = sum(vals) / len(vals)
    if len(vals) < 2:
        return mean, 0.0, len(vals)
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return mean, math.sqrt(var), len(vals)


def paired_delta(rows, arm, baseline, dataset, metric="F1"):
    """Paired difference arm - baseline over seeds where both rows are valid.

    rows: iterable of result dicts with dataset, arm, seed, metric, status.
    Returns (list of (seed, delta*100), mean, std, n_pairs).
    """
    by = {}
    for row in rows:
        if row.get("status") != "ok" or row.get("dataset") != dataset:
            continue
        value = row.get(metric)
        if isinstance(value, (int, float)):
            by[(row["arm"], row["seed"])] = float(value)
    pairs = []
    seeds = sorted({row["seed"] for row in rows if row.get("dataset") == dataset})
    for seed in seeds:
        a = by.get((arm, seed))
        b = by.get((baseline, seed))
        if a is not None and b is not None:
            pairs.append((seed, (a - b) * 100.0))
    mean, std, n = mean_std([d for _, d in pairs])
    return pairs, mean, std, n


def format_pairs(pairs, fmt="{:+.4f}"):
    return ";".join(f"{seed}:{fmt.format(value)}" for seed, value in pairs)


def deploy_fields(probe):
    dep = (probe or {}).get("deploy_check") or {}
    per_scale = dep.get("per_scale_max_diff")
    return {
        "deploy_max_diff": dep.get("max_diff"),
        "deploy_logit_max_diff": dep.get("logit_max_diff"),
        "deploy_binary_disagreement": dep.get("binary_disagreement"),
        "deploy_per_scale_max_diff": json.dumps(per_scale) if per_scale is not None else None,
        "deploy_scope": dep.get("scope"),
    }


BASELINE_LABELS = [
    ("cg", "cg"),
    ("h_plain", "cg_mid_h_plain"),
    ("e_rep", "cg_mid_e_rep"),
    ("o_rep", "cg_mid_o_rep"),
]


def make_row(job, status, resolved=None, reason=""):
    """Flatten one job result from its probe/manifest or record why it is missing."""
    row = {
        "dataset": job["dataset"], "arm": job["arm"], "seed": job["seed"],
        "steps": job["steps"], "status": status, "reason": reason,
        "attempt": None, "protocol": None, "tar_variant": None,
        "mid_arm": None, "mid_layer": None, "mid_scale": None,
        "best_epoch": None, "F1": None, "IoU": None, "OA": None, "Kappa": None,
        "recall": None, "precision": None, "total_params_m": None,
        "selection_split": None, "val_only": None, "test_evaluated": None,
        "deploy_max_diff": None, "deploy_logit_max_diff": None,
        "deploy_binary_disagreement": None, "deploy_per_scale_max_diff": None,
        "deploy_scope": None, "cudnn_tf32": None, "matmul_tf32": None,
        "cudnn_benchmark": None, "dataset_path": None, "run_dir": None,
    }
    if resolved is None:
        return row
    probe = resolved.get("probe") or {}
    manifest = resolved.get("manifest") or {}
    score = probe.get("val_probe") or {}
    precision = manifest.get("precision") or {}
    row.update({
        "status": "ok",
        "reason": "",
        "attempt": resolved.get("attempt"),
        "run_dir": str(resolved.get("out_dir", "")),
        "protocol": probe.get("protocol"),
        "tar_variant": probe.get("tar_variant"),
        "mid_arm": probe.get("mid_arm"),
        "mid_layer": probe.get("mid_layer"),
        "mid_scale": probe.get("mid_scale"),
        "best_epoch": probe.get("best_epoch"),
        "F1": score.get("F1"), "IoU": score.get("IoU"), "OA": score.get("OA"),
        "Kappa": score.get("Kappa"), "recall": score.get("recall"),
        "precision": score.get("precision"),
        "total_params_m": probe.get("total_params_m"),
        "selection_split": probe.get("selection_split"),
        "val_only": probe.get("val_only"),
        "test_evaluated": probe.get("test_evaluated"),
        "dataset_path": manifest.get("dataset"),
        "cudnn_tf32": precision.get("cudnn_tf32"),
        "matmul_tf32": precision.get("matmul_tf32"),
        "cudnn_benchmark": precision.get("cudnn_benchmark"),
    })
    row.update(deploy_fields(probe))
    return row


def add_pair_deltas(rows):
    """Attach delta_pp_vs_<label> = (this F1 - baseline F1) * 100 per matched seed."""
    index = {}
    for row in rows:
        if row.get("status") == "ok" and isinstance(row.get("F1"), (int, float)):
            index[(row["dataset"], row["arm"], row["seed"])] = float(row["F1"])
    for row in rows:
        for label, base_arm in BASELINE_LABELS:
            column = f"delta_pp_vs_{label}"
            value = None
            if row.get("status") == "ok" and isinstance(row.get("F1"), (int, float)):
                base = index.get((row["dataset"], base_arm, row["seed"]))
                if base is not None:
                    value = (float(row["F1"]) - base) * 100.0
            row[column] = value
    return rows


def summarize_rows(rows, jobs):
    """Per (dataset, arm) summary with explicit seed dimension and paired deltas."""
    expected_seeds = {}
    for job in jobs:
        expected_seeds.setdefault((job["dataset"], job["arm"]), set()).add(job["seed"])
    out = []
    for dataset in DATASETS:
        for arm in ARMS:
            group = [r for r in rows if r["dataset"] == dataset and r["arm"] == arm]
            if not group and (dataset, arm) not in expected_seeds:
                continue
            ok = [r for r in group if r["status"] == "ok"]
            seeds_expected = sorted(expected_seeds.get((dataset, arm), set()))
            seeds_valid = sorted(int(r["seed"]) for r in ok)
            f1_values = [float(r["F1"]) for r in ok if isinstance(r.get("F1"), (int, float))]
            mean, std, n = mean_std(f1_values)
            row = {
                "dataset": dataset, "arm": arm,
                "n_expected": len(seeds_expected), "n_valid": n,
                "seeds_expected": ";".join(str(s) for s in seeds_expected),
                "seeds_valid": ";".join(str(s) for s in seeds_valid),
                "per_seed_f1": ";".join(
                    f'{int(r["seed"])}:{float(r["F1"]):.6f}' for r in sorted(
                        ok, key=lambda r: r["seed"]) if isinstance(r.get("F1"), (int, float))),
                "missing_seeds": ";".join(
                    str(s) for s in seeds_expected if s not in set(seeds_valid)),
                "F1_mean": mean, "F1_std": std,
                "recall_mean": mean_std([float(r["recall"]) for r in ok
                                         if isinstance(r.get("recall"), (int, float))])[0],
                "precision_mean": mean_std([float(r["precision"]) for r in ok
                                            if isinstance(r.get("precision"), (int, float))])[0],
                "total_params_m": next((r["total_params_m"] for r in ok
                                        if r.get("total_params_m") is not None), None),
                "deploy_max_diff_max": max(
                    [float(r["deploy_max_diff"]) for r in ok
                     if isinstance(r.get("deploy_max_diff"), (int, float))] or [None]),
            }
            for label, base_arm in BASELINE_LABELS:
                pairs, dmean, dstd, dn = paired_delta(rows, arm, base_arm, dataset)
                row[f"delta_pp_vs_{label}_mean"] = dmean
                row[f"delta_pp_vs_{label}_std"] = dstd
                row[f"delta_pp_vs_{label}_n"] = dn
                row[f"per_seed_delta_{label}"] = format_pairs(pairs)
            out.append(row)
    return out


def write_csv(path, rows):
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if row.get(key) is None else row.get(key)) for key in fields})
