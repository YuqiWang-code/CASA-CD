"""Compare the CASA-TAR-Ablation / Run2 arms with the pre-registered verdicts.

Every gate in ``config.LIMITS`` is evaluated **per seed and per dataset**: the
protocol pre-registers a threshold for each library, and a contrast passes only
when every (dataset, seed) cell clears its threshold.  Averages are reported for
reading but never decide a verdict, so one run cannot mask the other.

Sections
--------
* validation F1 table (raw values, per seed);
* the TAR contrasts (content context, learned gate, propagation) with the per-seed
  deltas and their verdict;
* edge protection (BF1@2 gain and BF1@1 floor, per seed and library);
* tiny-object protection (component/pixel recall and background FP, per seed);
* the validity roll-up: the primary contrast passes only when the mechanism
  guide, value and final gates and both protection gates pass;
* the descriptive TEST table parsed from the log's own ``TEST RESULTS`` block.

A missing result is ``pending``: it never becomes a pass, and the TEST table is
descriptive only -- it cannot select or promote an arm.
"""
import argparse
import json
import re
from pathlib import Path

import config as C

BLOCK = re.compile(r"=== TEST RESULTS ===(.*?)=== END TEST RESULTS ===", re.S)
METRIC_LINE = re.compile(
    r"Recall=(?P<recall>[0-9.]+) \| Precision=(?P<precision>[0-9.]+) \| "
    r"OA=(?P<oa>[0-9.]+) \| F1=(?P<f1>[0-9.]+) \| IoU=(?P<iou>[0-9.]+) \| "
    r"Kappa=(?P<kappa>[0-9.]+)")
TOTAL_PARAMS = re.compile(r"\[TOTAL-PARAMS\]\s*([0-9.]+)")
TRAINABLE_PARAMS = re.compile(r"\[TRAINABLE-PARAMS\]\s*([0-9.]+)")
BEST_EPOCH = re.compile(r"\[BEST-EPOCH\]\s*(\d+)")
SMALL_METRICS = ("component_recall", "pixel_recall", "background_fp")
STATUS_ORDER = {"pass": 0, "pending": 1, "fail": 2}


def _json(directory, name):
    path = Path(directory) / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pp(value):
    return None if value is None else round(float(value) * 100, 4)


def read_validation(directory):
    """Best validation epoch of this run, or None when the artifact is incomplete."""
    payload = _json(directory, "result.json")
    if payload is None or payload.get("best_selection_f1") is None:
        return None
    if payload.get("selection_split") != "val":
        return None
    spatial = (payload.get("validation_spatial_diagnostics")
               or payload.get("spatial_diagnostics") or {})
    # The trainer records boundary/interior diagnostics only; the 1-16 px
    # stratum and the background FP rate come from diagnose_small_objects.py.
    offline = _json(directory, "small_object.json") or {}
    components = spatial.get("components") or offline.get("components") or {}
    stratum = (components.get("by_area") or {}).get(C.SMALL_OBJECT_GATE["stratum"]) or {}
    background = components.get("background") or offline.get("background") or {}
    return dict(
        val_f1=round(float(payload["best_selection_f1"]) * 100, 4),
        best_epoch=payload.get("best_epoch"),
        protocol=payload.get("protocol"),
        independent_test=payload.get("independent_test"),
        boundary={radius: _pp((spatial.get(f"boundary_{radius}px") or {}).get("F1"))
                  for radius in C.EDGE_GATE["radii"]},
        tiny=dict(component_recall=_pp(stratum.get("component_recall")),
                  pixel_recall=_pp(stratum.get("pixel_recall")),
                  background_fp=_pp(background.get("fp_rate"))),
        detected=stratum.get("detected"), total=stratum.get("total"),
        coverage=stratum.get("coverage"))


def read_test(directory):
    """Descriptive TEST block of the same run; parsed only when complete."""
    path = Path(directory) / "train_log.txt"
    payload = _json(directory, "result.json")
    if not path.is_file() or payload is None:
        return None
    blocks = BLOCK.findall(path.read_text(encoding="utf-8", errors="replace"))
    if not blocks:
        return None
    block = blocks[-1]
    metrics = METRIC_LINE.search(block)
    total = TOTAL_PARAMS.search(block)
    trainable = TRAINABLE_PARAMS.search(block)
    epoch = BEST_EPOCH.search(block)
    if metrics is None or total is None or trainable is None or epoch is None:
        return None
    if payload.get("protocol") != C.TRAINER_PROTOCOL:
        return None
    return dict(test_f1=round(float(metrics.group("f1")) * 100, 4),
                recall=round(float(metrics.group("recall")) * 100, 4),
                precision=round(float(metrics.group("precision")) * 100, 4),
                oa=round(float(metrics.group("oa")) * 100, 4),
                iou=round(float(metrics.group("iou")) * 100, 4),
                kappa=round(float(metrics.group("kappa")) * 100, 4),
                deploy_params_m=float(total.group(1)),
                trainable_params_m=float(trainable.group(1)),
                best_epoch=int(epoch.group(1)),
                threshold=payload.get("test_threshold"))


def _system(arm):
    """The two structural fields every run must reproduce: module and TAR variant."""
    return ("manifold", C.BASE_ARMS[C.base_of(arm)]["tar"])


def read_run(root, arm, dataset, seed):
    """One (arm, dataset, seed) cell, plus the structural problems of its manifest."""
    directory = Path(root) / arm / dataset
    problems = []
    manifest = _json(directory, "run_manifest.json")
    if manifest is not None:
        module, tar_variant = _system(arm)
        if manifest.get("protocol") != C.TRAINER_PROTOCOL:
            problems.append(f"protocol {manifest.get('protocol')!r}")
        if manifest.get("module") != module:
            problems.append(f"module {manifest.get('module')!r}")
        architecture = _json(directory, "arch.json") or {}
        if architecture.get("tar_variant") != tar_variant:
            problems.append(f"tar_variant {architecture.get('tar_variant')!r}")
        if int(manifest.get("seed", -1)) != seed:
            problems.append(f"seed {manifest.get('seed')!r}")
        if manifest.get("selection_split") != "val":
            problems.append(f"selection_split {manifest.get('selection_split')!r}")
        steps = int(manifest.get("actual_steps") or 0)
        if steps < C.steps_for(arm):
            problems.append(f"actual_steps {steps} < {C.steps_for(arm)}")
    return dict(arm=arm, validation=read_validation(directory), test=read_test(directory),
                manifest=manifest, problems=problems)


def collect(root):
    rows = {}
    for dataset in C.DATASETS:
        for base in C.BASE_ORDER:
            cells = {}
            for seed in C.SEEDS:
                arm = C.arm_name(base, seed)
                cells[seed] = read_run(root, arm, dataset, seed)
                if cells[seed]["manifest"] is None:
                    cells[seed]["problems"].append("missing run_manifest.json")
            rows[(base, dataset)] = cells
    return rows


def _value(cell, reader):
    entry = cell["validation"]
    if entry is None:
        return None
    return reader(entry)


def val_f1(entry):
    return entry["val_f1"]


def boundary(radius):
    return lambda entry: entry["boundary"][radius]


def tiny(metric):
    return lambda entry: entry["tiny"][metric]


def per_seed(rows, candidate, versus, dataset, reader):
    """Candidate-minus-reference for every seed; ``None`` where a run is missing."""
    deltas = {}
    for seed in C.SEEDS:
        left = _value(rows[(candidate, dataset)][seed], reader)
        right = _value(rows[(versus, dataset)][seed], reader)
        deltas[seed] = None if left is None or right is None else round(left - right, 4)
    return deltas


def _format(deltas):
    return " / ".join("pending" if value is None else f"{value:+.2f}"
                      for value in deltas.values())


def contrast(rows_holder, item):
    """Per-seed evaluation of one pre-registered contrast."""
    rows = rows_holder
    name = item["name"]
    limits = C.LIMITS[name]
    cells, failures, pending = {}, [], []
    for dataset, threshold in zip(C.DATASETS, limits):
        deltas = per_seed(rows, item["candidate"], item["versus"], dataset, val_f1)
        cells[dataset] = deltas
        for seed, value in deltas.items():
            if value is None:
                pending.append(f"{dataset}/{seed}")
            elif value < threshold:
                failures.append(f"{dataset}/{seed} {value:+.2f} < {threshold:+.2f}")
    status = "pending" if pending else ("fail" if failures else "pass")
    return dict(name=name, candidate=item["candidate"], versus=item["versus"],
                minimum=item["minimum"], limits=limits, cells=cells,
                failures=failures, pending=pending, status=status)


def edge(rows_holder):
    """Boundary protection, per seed and library, from ``EDGE_GATE.limits``."""
    gate = C.EDGE_GATE
    cells, failures, pending = {}, [], []
    for metric, limits in gate["limits"].items():
        radius = int(metric.rsplit("_", 1)[-1])
        cells[metric] = {}
        for dataset, threshold in zip(C.DATASETS, limits):
            deltas = per_seed(rows_holder, gate["candidate"], gate["versus"], dataset,
                              boundary(radius))
            cells[metric][dataset] = deltas
            for seed, value in deltas.items():
                if value is None:
                    pending.append(f"{metric}/{dataset}/{seed}")
                elif value < threshold:
                    failures.append(f"{dataset}/{seed} {metric} {value:+.2f} < {threshold:+.2f}")
    status = "pending" if pending else ("fail" if failures else "pass")
    return dict(cells=cells, failures=failures, pending=pending, status=status)


def small_object(rows_holder, candidate):
    """Tiny-object protection of *candidate* relative to ``SMALL_OBJECT_GATE.versus``.

    The two recall metrics are floors (the candidate may lose up to
    ``recall_floor`` pp, so a delta below the floor fails) and the background FP
    rate is a ceiling (the candidate may not raise it by more than
    ``background_fp_ceiling`` pp).
    """
    gate = C.SMALL_OBJECT_GATE
    limits = dict(component_recall=(gate["recall_floor"], "floor"),
                  pixel_recall=(gate["recall_floor"], "floor"),
                  background_fp=(gate["background_fp_ceiling"], "ceiling"))
    cells, failures, pending = {name: {} for name in SMALL_METRICS}, [], []
    for metric, (threshold, direction) in limits.items():
        for dataset in C.DATASETS:
            deltas = per_seed(rows_holder, candidate, gate["versus"], dataset, tiny(metric))
            cells[metric][dataset] = deltas
            for seed, value in deltas.items():
                if value is None:
                    pending.append(f"{metric}/{dataset}/{seed}")
                elif (value < threshold) if direction == "floor" else (value > threshold):
                    bound = "floor" if direction == "floor" else "ceiling"
                    failures.append(f"{dataset}/{seed} {metric} {value:+.2f} breaches {bound} "
                                    f"{threshold:+.2f}")
    status = "pending" if pending else ("fail" if failures else "pass")
    return dict(cells=cells, failures=failures, pending=pending, status=status,
                coverage=gate["coverage"])


def _rollup(*statuses):
    if "fail" in statuses:
        return "fail"
    if "pending" in statuses:
        return "pending"
    return "pass"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(C.ROOT), help="directory holding <arm>/<dataset>/")
    args = parser.parse_args()

    rows = collect(args.root)
    print(f"[COMPARE] protocol={C.PROTOCOL} root={args.root}")
    print("Verdicts are per seed and per dataset; an average never decides a gate.")
    missing = [f"{C.arm_name(base, seed)}/{dataset}"
               for dataset in C.DATASETS for base in C.BASE_ORDER
               for seed in C.SEEDS if rows[(base, dataset)][seed]["validation"] is None]
    print(f"Validation cells present: {len(C.DATASETS) * len(C.BASE_ORDER) * len(C.SEEDS) - len(missing)}"
          f" / {len(C.DATASETS) * len(C.BASE_ORDER) * len(C.SEEDS)}")
    if missing:
        print("Pending cells: " + ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else ""))

    print("\n## Validation F1 (%) of the selected epoch")
    header = "| arm | " + " | ".join(f"{dataset} {seed}" for dataset in C.DATASETS
                                     for seed in C.SEEDS) + " |"
    print(header)
    print("|" + "---|" * (1 + len(C.DATASETS) * len(C.SEEDS)))
    for base in C.BASE_ORDER:
        cells = []
        for dataset in C.DATASETS:
            for seed in C.SEEDS:
                entry = rows[(base, dataset)][seed]["validation"]
                cells.append("pending" if entry is None else f"{entry['val_f1']:.2f}")
        print(f"| {base} | " + " | ".join(cells) + " |")

    print("\n## Pre-registered contrasts (candidate minus reference, pp)")
    results = {}
    for item in C.CONTRASTS:
        result = contrast(rows, item)
        results[item["name"]] = result
        print(f"\n### {item['name']}: {item['candidate']} - {item['versus']} "
              f"(SYSU >= {result['limits'][0]:+.2f}, LEVIR >= {result['limits'][1]:+.2f})")
        print("| dataset | " + " | ".join(f"seed {seed}" for seed in C.SEEDS) + " | verdict |")
        print("|---|" + "---|" * (len(C.SEEDS) + 1))
        for dataset, threshold in zip(C.DATASETS, result["limits"]):
            deltas = result["cells"][dataset]
            verdict = "pending" if any(v is None for v in deltas.values()) else (
                "pass" if all(v >= threshold for v in deltas.values()) else "fail")
            print(f"| {dataset} | " + " | ".join(
                "pending" if v is None else f"{v:+.2f}" for v in deltas.values())
                + f" | {verdict} (>= {threshold:+.2f}) |")
        if result["failures"]:
            print("Failures: " + "; ".join(result["failures"]))
        print(f"Verdict: {result['status']}")

    edge_result = edge(rows)
    print("\n## Edge protection (boundary F1, pp)")
    print("| metric | dataset | " + " | ".join(f"seed {seed}" for seed in C.SEEDS) + " |")
    print("|---|---|" + "---|" * len(C.SEEDS))
    for metric in C.EDGE_GATE["limits"]:
        for dataset in C.DATASETS:
            deltas = edge_result["cells"][metric][dataset]
            print(f"| {metric} | {dataset} | " + " | ".join(
                "pending" if v is None else f"{v:+.2f}" for v in deltas.values()) + " |")
    if edge_result["failures"]:
        print("Failures: " + "; ".join(edge_result["failures"]))
    print(f"Verdict: {edge_result['status']}")

    protect = small_object(rows, C.EDGE_GATE["candidate"])
    print("\n## Tiny-object protection (1-16 px stratum, pp, candidate minus reference)")
    print("| metric | dataset | " + " | ".join(f"seed {seed}" for seed in C.SEEDS) + " |")
    print("|---|---|" + "---|" * len(C.SEEDS))
    for metric in SMALL_METRICS:
        for dataset in C.DATASETS:
            deltas = protect["cells"][metric][dataset]
            print(f"| {metric} | {dataset} | " + " | ".join(
                "pending" if v is None else f"{v:+.2f}" for v in deltas.values()) + " |")
    if protect["failures"]:
        print("Failures: " + "; ".join(protect["failures"]))
    print(f"Verdict: {protect['status']}")

    print("\n## TAR validity roll-up")
    validity = C.VALIDITY
    primary = results[validity["primary"]]["status"]
    mechanisms = {name: results[name]["status"] for name in validity["mechanisms"]}
    guards = {name: results[name]["status"] for name in validity["guards"]}
    mechanism_passes = sum(1 for status in mechanisms.values() if status == "pass")
    mechanism_required = (len(mechanisms) // 2) + 1
    statuses = [primary, *mechanisms.values(), *guards.values(), edge_result["status"], protect["status"]]
    overrides = [results[validity["primary"]]["status"], edge_result["status"], protect["status"]]
    if any(status == "pending" for status in statuses):
        overall = "pending"
    elif primary != "pass" or any(status != "pass" for status in guards.values()):
        overall = "fail"
    elif mechanism_passes < mechanism_required:
        overall = "fail"
    elif any(status == "fail" for status in overrides):
        overall = "fail"
    else:
        overall = "pass"
    print(f"- primary contrast ({validity['primary']}): {primary}")
    print("- mechanism isolates: " + ", ".join(f"{name}={status}" for name, status in mechanisms.items())
          + f" ({mechanism_passes}/{len(mechanisms)} pass, {mechanism_required} required)")
    print("- guards: " + ", ".join(f"{name}={status}" for name, status in guards.items()))
    print(f"- edge protection: {edge_result['status']}")
    print(f"- tiny-object protection: {protect['status']}")
    print(f"- overall TAR validity: {overall}")
    if overall == "pass":
        print("  The rebuilt Sym-CG TAR is accepted: primary plus both mechanism isolates pass on every seed and both libraries, and no guard or protection gate failed.")
    elif overall == "fail":
        print("  TAR validity is not established; do not describe the arm as accepted.")
    else:
        print("  Some runs or measurements are missing; wait for the full matrix.")

    print("\n## TEST (descriptive only; validation decided the gates)")
    print("| dataset | arm | seed | test F1 | recall | precision | OA | IoU | Kappa | train M | deploy M |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for dataset in C.DATASETS:
        for base in C.BASE_ORDER:
            for seed in C.SEEDS:
                cell = rows[(base, dataset)][seed]
                entry = cell["test"]
                if entry is None:
                    print(f"| {dataset} | {base} | {seed} | pending | | | | | | | |")
                    continue
                print(f"| {dataset} | {base} | {seed} | {entry['test_f1']:.2f} | "
                      f"{entry['recall']:.2f} | {entry['precision']:.2f} | {entry['oa']:.2f} | "
                      f"{entry['iou']:.2f} | {entry['kappa']:.2f} | "
                      f"{entry['trainable_params_m']:.6f} | {entry['deploy_params_m']:.6f} |")

    print("\n## Structural notes")
    noted = False
    for dataset in C.DATASETS:
        for base in C.BASE_ORDER:
            for seed in C.SEEDS:
                cell = rows[(base, dataset)][seed]
                if cell["problems"]:
                    noted = True
                    print(f"- {C.arm_name(base, seed)}/{dataset}: " + "; ".join(cell["problems"]))
    if not noted:
        print("- every present manifest matches the protocol, arm system, seed and step budget")


if __name__ == "__main__":
    main()
