"""Rebuild the five-arm / ten-job comparison from downloaded Run6 artifacts."""
import argparse
import json
import re
from pathlib import Path

import config as C

BLOCK = re.compile(r"=== TEST RESULTS ===(.*?)=== END TEST RESULTS ===", re.S)
F1 = re.compile(r"F1=([0-9.]+)")
EPOCH = re.compile(r"\[BEST-EPOCH\]\s*(\d+)")
RECALL = re.compile(r"Recall=([0-9.]+)")
PRECISION = re.compile(r"Precision=([0-9.]+)")


def _load_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def load_job_artifacts(directory):
    """Read optional result.json and run_manifest.json, reporting parse errors."""
    directory = Path(directory)
    result_path = directory / "result.json"
    manifest_path = directory / "run_manifest.json"
    result, manifest = None, None
    issues = []
    if result_path.is_file():
        try:
            result = _load_json(result_path)
        except ValueError as error:
            issues.append(str(error))
    if manifest_path.is_file():
        try:
            manifest = _load_json(manifest_path)
        except ValueError as error:
            issues.append(str(error))
    return result, manifest, issues


def _first(*values):
    for value in values:
        if value is not None:
            return value
    return None


def read_job_metadata(arm, dataset, result, manifest):
    """Read actual metadata from artifacts rather than config.py defaults."""
    result = result or {}
    config = (manifest or {}).get("config")
    config = config if isinstance(config, dict) else {}
    metadata = dict(
        protocol=_first(result.get("protocol"), config.get("protocol")),
        selection=_first(
            result.get("selection_split"), config.get("selection_split")),
        seed=config.get("seed"),
        attention_seed=config.get("attention_seed"),
        evidence_weight=_first(
            result.get("evidence_weight"), config.get("evidence_weight")),
    )
    issues = []
    if result:
        expected_result = {
            "protocol": C.PROTOCOL,
            "arm": arm,
            "dataset_name": dataset,
            "selection_split": C.SELECTION,
            "evidence_weight": C.evidence_weight(arm),
        }
        for key, expected in expected_result.items():
            if result.get(key) != expected:
                issues.append(
                    f"{arm}/{dataset}: result.json {key}="
                    f"{result.get(key)!r} != {expected!r}")
        if result.get("independent_test") is not (C.SELECTION == "val"):
            issues.append(
                f"{arm}/{dataset}: result.json independent_test="
                f"{result.get('independent_test')!r}")
    if manifest:
        expected_config = {
            "protocol": C.PROTOCOL,
            "arm": arm,
            "dataset_name": dataset,
            "selection_split": C.SELECTION,
            "seed": C.SEED,
            "attention_seed": C.SEED,
            "evidence_weight": C.evidence_weight(arm),
        }
        manifest_dataset = manifest.get("dataset_name")
        if manifest_dataset is not None and manifest_dataset != dataset:
            issues.append(
                f"{arm}/{dataset}: run_manifest.json dataset_name="
                f"{manifest_dataset!r} != {dataset!r}")
        for key, expected in expected_config.items():
            if config.get(key) != expected:
                issues.append(
                    f"{arm}/{dataset}: run_manifest.json config.{key}="
                    f"{config.get(key)!r} != {expected!r}")
    if result and manifest:
        for result_key, config_key in (
                ("protocol", "protocol"),
                ("selection_split", "selection_split"),
                ("evidence_weight", "evidence_weight"),
                ("arm", "arm"),
                ("dataset_name", "dataset_name")):
            if result.get(result_key) != config.get(config_key):
                issues.append(
                    f"{arm}/{dataset}: result.json {result_key} and "
                    f"run_manifest.json config.{config_key} disagree")
    if (result is None) != (manifest is None):
        missing = "result.json" if result is None else "run_manifest.json"
        issues.append(f"{arm}/{dataset}: missing {missing} for a completed job")
    return metadata, issues


def read_block(directory, result=None):
    path = Path(directory) / "train_log.txt"
    if not path.is_file():
        return None
    matches = BLOCK.findall(path.read_text(encoding="utf-8", errors="replace"))
    if not matches:
        return None
    block = matches[-1]
    f1 = F1.search(block)
    if f1 is None:
        return None
    epoch = EPOCH.search(block)
    recall = RECALL.search(block)
    precision = PRECISION.search(block)
    if result is None:
        result_path = Path(directory) / "result.json"
        result = _load_json(result_path) if result_path.is_file() else {}
    raw_f1 = (result.get("metrics") or {}).get("F1")
    return dict(
        f1=(float(raw_f1) if isinstance(raw_f1, (int, float)) else float(f1.group(1))) * 100,
        best_epoch=int(epoch.group(1)) if epoch else result.get("best_epoch"),
        recall=round(float(recall.group(1)) * 100, 2) if recall else None,
        precision=round(float(precision.group(1)) * 100, 2) if precision else None,
        deploy_params_m=result.get("deploy_params_m"),
        trainable_params_m=result.get("total_params_m"),
        elapsed_seconds=result.get("elapsed_seconds"),
    )


def delta(a, b):
    if a is None or b is None:
        return None
    return round(a - b, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(C.ROOT))
    args = parser.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    issues = []
    for arm, dataset in C.JOBS:
        directory = root / arm / dataset
        result, manifest, artifact_issues = load_job_artifacts(directory)
        issues.extend(artifact_issues)
        metadata, metadata_issues = read_job_metadata(
            arm, dataset, result, manifest)
        issues.extend(metadata_issues)
        block = read_block(directory, result)
        spec = C.ARMS[arm]
        rows.append(dict(
            arm=arm, dataset=dataset,
            dualstream=spec["dualstream"], mccd=spec["mccd"],
            attention=spec["attention"], attention_mode=spec["attention_mode"],
            protocol=metadata["protocol"],
            selection=metadata["selection"],
            seed=metadata["seed"],
            attention_seed=metadata["attention_seed"],
            evidence_weight=metadata["evidence_weight"],
            f1=None if block is None else round(block["f1"], 3),
            f1_raw=None if block is None else block["f1"],
            best_epoch=None if block is None else block["best_epoch"],
            recall=None if block is None else block["recall"],
            precision=None if block is None else block["precision"],
            deploy_params_m=None if block is None else block["deploy_params_m"],
            trainable_params_m=None if block is None else block["trainable_params_m"],
            elapsed_seconds=None if block is None else block["elapsed_seconds"],
        ))

    present = [
        row for row in rows
        if row["protocol"] is not None or row["selection"] is not None
    ]

    def unique_meta(key):
        values = {row[key] for row in present if row[key] is not None}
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
        "r6_scale_vs_r6_match": ("R6_SCALE", "R6_MATCH"),
        "r6_match_vs_r6_qnorm": ("R6_MATCH", "R6_QNORM"),
        "r6_qnorm_vs_wo_attn": ("R6_QNORM", "WO_ATTN"),
    }
    comparisons = {}
    for name, (left_arm, right_arm) in pairs.items():
        comparisons[name] = {}
        for dataset in C.DATASETS:
            a = by_key[(left_arm, dataset)]["f1_raw"]
            b = by_key[(right_arm, dataset)]["f1_raw"]
            comparisons[name][dataset] = delta(a, b)

    for row in rows:
        row.pop("f1_raw")
    payload = dict(protocol=protocol, selection=selection, seed=seed,
                   attention_seed=attention_seed, rows=rows,
                   comparisons=comparisons, issues=issues)
    (root / "comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    meta_text = "—"
    lines = ["# CASA-DualStream Run6: 5-arm ablation", "",
             "protocol `{}`, selection `{}`, seed `{}`, attention seed `{}`, "
             "test primary threshold 0.5".format(
                 protocol if protocol is not None else meta_text,
                 selection if selection is not None else meta_text,
                 seed if seed is not None else meta_text,
                 attention_seed if attention_seed is not None else meta_text),
             "",
             "| arm | dualstream | MCCD | attention | mode | ev_w | dataset | F1 (%) | R / P (%) | best epoch | deploy (M) |",
             "|---|---|---|---|---|---:|---|---:|---|---:|---:|"]
    for row in rows:
        lines.append("| {arm} | {ds_on} | {mccd} | {att} | {mode} | {evw} | {ds} | {f1} | {rp} | {ep} | {p} |".format(
            arm=row["arm"], ds_on=row["dualstream"], mccd=row["mccd"],
            att=row["attention"], mode=row["attention_mode"], ds=row["dataset"],
            evw="—" if row["evidence_weight"] is None else row["evidence_weight"],
            f1="—" if row["f1"] is None else f"{row['f1']:.2f}",
            rp="—" if row["recall"] is None else f"{row['recall']:.2f} / {row['precision']:.2f}",
            ep="—" if row["best_epoch"] is None else row["best_epoch"],
            p="—" if row["deploy_params_m"] is None else f"{row['deploy_params_m']:.4f}",
        ))
    lines += ["", "## Paired deltas (pp, left − right)", "",
              "| contrast | " + " | ".join(C.DATASETS) + " |",
              "|---|" + "|".join("---:" for _ in C.DATASETS) + "|"]
    for name, values in comparisons.items():
        cells = ["—" if values.get(ds) is None else f"{values[ds]:+.3f}"
                 for ds in C.DATASETS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    missing = [f"{row['arm']}/{row['dataset']}" for row in rows if row["f1"] is None]
    if missing:
        lines += ["", "Missing/incomplete jobs: " + ", ".join(missing) + "."]
    if issues:
        lines += ["", "## Metadata issues", ""]
        lines += [f"- {issue}" for issue in issues]
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if issues:
        raise SystemExit("Run6 comparison metadata validation failed")


if __name__ == "__main__":
    main()
