"""Pre-registered Run13 verdict computed on validation, never on TEST.

The training protocol selects the best epoch by validation F1 at 0.5 and stores
``best_selection_f1`` in ``result.json``.  Structural decisions therefore use
that number; TEST is reported for the frozen checkpoint only.

Gates (both seeds must move in the same direction):

* ``E_LOW - CTRL``  >= 0.59 pp   does the regional low-pass change help at all?
* ``E_FULL - E_LOW`` >= 0.36 pp  single axis: the local-detail block
* ``H_FULL - E_FULL`` >= 0.36 pp single axis: Lorentz centroid / Log / transport,
  both seeds positive on the primary library and the other library no worse than
  -0.36 pp (``GEOMETRY_GATE``);
* ``candidate - CTRL`` >= 0.59 pp (both seeds positive) on the primary library
  and >= -0.36 pp on the other library (``FINAL_GATE``);
* tiny-object protection on validation (``SMALL_OBJECT_GATE``): component and
  pixel recall of the 1-16 px stratum may drop by at most 1.00 pp and the
  background false-positive rate may rise by at most 0.05 pp against CTRL on
  both libraries.  A candidate that clears the F1 gates but fails this one is
  reported as blocked, never as a pass.

Each delta is paired by ``(dataset, seed)``.  A missing seed is
``pending_or_unpaired`` and no verdict is invented.
"""
import argparse
import json
import re
from pathlib import Path

import config as C

BLOCK = re.compile(r"=== TEST RESULTS ===(.*?)=== END TEST RESULTS ===", re.S)
TEST_F1 = re.compile(r"F1=([0-9.]+)")
EPOCH = re.compile(r"\[BEST-EPOCH\]\s*(\d+)")
REQUIRED_SEEDS = set(C.SEEDS)


def _json(directory, name):
    path = Path(directory) / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_validation(directory):
    payload = _json(directory, "result.json")
    if payload is None or payload.get("best_selection_f1") is None:
        return None
    if payload.get("selection_split") != "val":
        return None
    return dict(val_f1=round(float(payload["best_selection_f1"]) * 100, 4),
                best_epoch=payload.get("best_epoch"),
                protocol=payload.get("protocol"),
                independent_test=payload.get("independent_test"),
                spatial=payload.get("validation_spatial_diagnostics"))


def read_test(directory):
    """TEST description of the frozen checkpoint (0.5 threshold)."""
    path = Path(directory) / "train_log.txt"
    result = _json(directory, "result.json") or {}
    if not path.is_file():
        return None
    blocks = BLOCK.findall(path.read_text(encoding="utf-8", errors="replace"))
    if not blocks:
        return None
    f1 = TEST_F1.search(blocks[-1])
    if f1 is None:
        return None
    epoch = EPOCH.search(blocks[-1])
    metrics = result.get("metrics") or {}
    return dict(test_f1=round(float(f1.group(1)) * 100, 4),
                best_epoch=int(epoch.group(1)) if epoch else result.get("best_epoch"),
                threshold=result.get("test_threshold"),
                recall=round(float(metrics.get("recall", metrics.get("Recall", 0))) * 100, 2),
                precision=round(float(metrics.get("precision", metrics.get("Precision", 0))) * 100, 2),
                oa=round(float(metrics.get("OA", 0)) * 100, 2),
                iou=round(float(metrics.get("IoU", 0)) * 100, 2),
                kappa=round(float(metrics.get("Kappa", 0)) * 100, 2),
                total_params_m=result.get("total_params_m"),
                deploy_params_m=result.get("deploy_params_m"))


def collect(root):
    rows = {}
    for dataset in C.DATASETS:
        for base in C.BASE_ORDER:
            per_seed = {}
            for seed in C.SEEDS:
                arm = C.arm_name(base, seed)
                directory = Path(root) / arm / dataset
                per_seed[seed] = dict(arm=arm, validation=read_validation(directory),
                                      test=read_test(directory))
            rows[(base, dataset)] = per_seed
    return rows


def paired_delta(rows, base, dataset, versus):
    candidate, reference = rows[(base, dataset)], rows[(versus, dataset)]
    deltas, missing = {}, []
    for seed in C.SEEDS:
        left, right = candidate[seed]["validation"], reference[seed]["validation"]
        if left is None or right is None:
            missing.append(seed)
            continue
        deltas[seed] = round(left["val_f1"] - right["val_f1"], 4)
    if missing:
        return dict(deltas=deltas, mean=None, same_positive=False, pending=missing,
                    status="pending_or_unpaired")
    mean = round(sum(deltas.values()) / len(deltas), 4)
    return dict(deltas=deltas, mean=mean, same_positive=all(value > 0 for value in deltas.values()),
                pending=[], status="paired")


def verdict(delta, gate):
    if delta["status"] != "paired":
        return "pending_or_unpaired"
    mean = delta["mean"]
    if mean >= gate["minimum"] and delta["same_positive"]:
        return f"pass (mean {mean:+.2f} >= {gate['minimum']:.2f}, both seeds positive)"
    if abs(mean) <= gate["noise"]:
        return f"inside noise (|{mean:+.2f}| <= {gate['noise']:.2f})"
    if mean <= -gate["minimum"]:
        return f"worse (mean {mean:+.2f} <= -{gate['minimum']:.2f})"
    return f"directional only (mean {mean:+.2f}, seeds not both positive)"


SMALL_METRICS = ("component_recall", "pixel_recall", "background_fp")


def _small_object_values(rows, base, dataset, seed):
    """Tiny-object metrics (pp) of the selected val epoch, or None if absent."""
    item = rows[(base, dataset)][seed]["validation"]
    if not item:
        return None
    spatial = item.get("spatial") or {}
    components = spatial.get("components") or {}
    stratum = (components.get("by_area") or {}).get(C.SMALL_OBJECT_GATE["stratum"])
    background = components.get("background") or {}
    if not stratum:
        return None

    def percent(value):
        return None if value is None else round(float(value) * 100, 4)

    return dict(component_recall=percent(stratum.get("component_recall")),
                pixel_recall=percent(stratum.get("pixel_recall")),
                background_fp=percent(background.get("fp_rate")))


def small_object_delta(rows, base, dataset, versus="CTRL"):
    """Paired candidate-minus-control deltas of the tiny-object metrics."""
    deltas = {name: {} for name in SMALL_METRICS}
    for seed in C.SEEDS:
        left = _small_object_values(rows, base, dataset, seed)
        right = _small_object_values(rows, versus, dataset, seed)
        if (left is None or right is None
                or any(left[name] is None or right[name] is None for name in SMALL_METRICS)):
            return dict(deltas=deltas, mean={name: None for name in SMALL_METRICS},
                        pending=list(C.SEEDS), status="pending_or_unpaired")
        for name in SMALL_METRICS:
            deltas[name][seed] = round(left[name] - right[name], 4)
    mean = {name: round(sum(values.values()) / len(values), 4)
            for name, values in deltas.items()}
    return dict(deltas=deltas, mean=mean, pending=[], status="paired")


def small_object_verdict(rows, base):
    """The tiny-object gate has to hold on every library."""
    gate = C.SMALL_OBJECT_GATE
    per_dataset = {dataset: small_object_delta(rows, base, dataset)
                   for dataset in C.DATASETS}
    if any(item["status"] != "paired" for item in per_dataset.values()):
        return per_dataset, "pending_or_unpaired"
    failures = []
    for dataset, item in per_dataset.items():
        if item["mean"]["component_recall"] < gate["recall_floor"]:
            failures.append(f"{dataset} component recall {item['mean']['component_recall']:+.2f} < "
                            f"{gate['recall_floor']:+.2f}")
        if item["mean"]["pixel_recall"] < gate["recall_floor"]:
            failures.append(f"{dataset} pixel recall {item['mean']['pixel_recall']:+.2f} < "
                            f"{gate['recall_floor']:+.2f}")
        if item["mean"]["background_fp"] > gate["background_fp_ceiling"]:
            failures.append(f"{dataset} background FP {item['mean']['background_fp']:+.2f} > "
                            f"{gate['background_fp_ceiling']:+.2f}")
    if failures:
        return per_dataset, "fail: " + "; ".join(failures)
    return per_dataset, "pass (both libraries stay within the tiny-object floor)"


def columns(rows, base, dataset):
    seeds = rows[(base, dataset)]
    available = [seeds[seed]["validation"] for seed in C.SEEDS
                 if seeds[seed]["validation"] is not None]
    if len(available) != len(C.SEEDS):
        return "pending"
    return f"{sum(item['val_f1'] for item in available) / len(available):.4f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(C.ROOT))
    parser.add_argument("--json", default=str(C.ROOT / "comparison_val.json"))
    parser.add_argument("--markdown", default=str(C.ROOT / "comparison_val.md"))
    parser.add_argument("--test-json", default=str(C.ROOT / "comparison_test.json"))
    parser.add_argument("--test-markdown", default=str(C.ROOT / "comparison_test.md"))
    args = parser.parse_args()
    rows = collect(args.root)

    lines = ["# Run13 HRA-LSD: pre-registered verdict", "",
             "Verdicts use validation F1 of the selected epoch (`best_selection_f1`);",
             "TEST is descriptive only. Every delta is paired by (dataset, seed).",
             "Gates: E_LOW vs CTRL 0.59 pp, E_FULL vs E_LOW 0.36 pp, H_FULL vs E_FULL",
             "0.36 pp, final candidate vs CTRL 0.59 pp; noise sigma 0.39 pp.", ""]
    payload = dict(protocol=C.PROTOCOL, selection="val", reference="CTRL", rows=[])
    for dataset in C.DATASETS:
        lines += [f"## {dataset}", "",
                  "| arm | val F1 (%) | vs | per-seed delta (pp) | mean delta (pp) | verdict |",
                  "|---|---|---|---|---|---|"]
        for base in C.BASE_ORDER:
            value = columns(rows, base, dataset)
            gate = C.GATES.get(base)
            if gate is None:
                lines.append(f"| {base} | {value} | - | - | - | reference |")
                payload["rows"].append(dict(dataset=dataset, arm=base, val_f1=value,
                                            versus=None, deltas=None, mean=None,
                                            verdict="reference"))
                continue
            delta = paired_delta(rows, base, dataset, gate["versus"])
            cells = ", ".join(f"{seed}:{value:+.3f}" for seed, value in delta["deltas"].items()) or "-"
            mean_text = f"{delta['mean']:+.4f}" if delta["mean"] is not None else "pending"
            note = verdict(delta, gate)
            lines.append(f"| {base} | {value} | {gate['versus']} | {cells} | {mean_text} | {note} |")
            payload["rows"].append(dict(dataset=dataset, arm=base, val_f1=value,
                                        versus=gate["versus"], deltas=delta["deltas"],
                                        mean=delta["mean"], same_positive=delta["same_positive"],
                                        verdict=note))
        lines.append("")
    # geometry axis: H_FULL vs E_FULL on both libraries.  The primary library
    # needs both seeds positive; the other library must stay above the floor.
    geom = C.GEOMETRY_GATE
    geom_delta = {dataset: paired_delta(rows, geom["candidate"], dataset, geom["versus"])
                  for dataset in C.DATASETS}
    lines += ["## Geometry gate (H_FULL vs E_FULL)", "",
              "| dataset | per-seed delta (pp) | mean delta (pp) |", "|---|---|---|"]
    for dataset in C.DATASETS:
        delta = geom_delta[dataset]
        cells = ", ".join(f"{seed}:{value:+.3f}" for seed, value in delta["deltas"].items()) or "-"
        mean_text = f"{delta['mean']:+.4f}" if delta["mean"] is not None else "pending"
        lines.append(f"| {dataset} | {cells} | {mean_text} |")
    primary = geom_delta[geom["primary"]]
    other = geom_delta[geom["other"]]
    floor = geom["other_dataset_floor"]
    if primary["status"] != "paired" or other["status"] != "paired":
        geometry_note = "pending_or_unpaired"
    elif other["mean"] < floor:
        geometry_note = (f"fail: {geom['other']} delta {other['mean']:+.2f} < {floor:+.2f}")
    elif primary["mean"] >= geom["minimum"] and primary["same_positive"]:
        geometry_note = (f"pass (mean {primary['mean']:+.2f} >= {geom['minimum']:.2f} "
                         f"on {geom['primary']}, both seeds positive; "
                         f"{geom['other']} {other['mean']:+.2f})")
    elif abs(primary["mean"]) <= geom["noise"]:
        geometry_note = f"inside noise (mean {primary['mean']:+.2f})"
    else:
        geometry_note = (f"directional only (mean {primary['mean']:+.2f}, "
                         f"both seeds positive: {primary['same_positive']})")
    lines += ["", f"**Verdict:** {geometry_note}", ""]
    payload["geometry_gate"] = dict(percent=geometry_note,
                                    primary=geom["primary"], other=geom["other"],
                                    primary_delta=primary, other_delta=other)

    # small-object protection gate (val): an F1 gain that costs tiny-object recall
    # must not pass, so it is checked before the module-level gate.
    gate = C.SMALL_OBJECT_GATE
    small_notes, small_payload = {}, {}
    lines += ["## Small-object gate (val, candidate minus CTRL)",
              "",
              f"Stratum {gate['stratum']} px, coverage >= {gate['coverage']:.2f}; "
              f"component/pixel recall floors {gate['recall_floor']:+.2f} pp, "
              f"background FP ceiling {gate['background_fp_ceiling']:+.2f} pp; "
              "both libraries must hold.",
              "",
              "| arm | dataset | comp recall (pp) | pixel recall (pp) | background FP (pp) | verdict |",
              "|---|---|---|---|---|---|"]
    for base in C.BASE_ORDER[1:]:
        per_dataset, note = small_object_verdict(rows, base)
        small_notes[base] = note
        small_payload[base] = dict(per_dataset=per_dataset, verdict=note)
        for dataset in C.DATASETS:
            item = per_dataset[dataset]
            cells = []
            for name in SMALL_METRICS:
                value = item["mean"][name]
                cells.append("pending" if value is None else f"{value:+.3f}")
            lines.append(f"| {base} | {dataset} | {cells[0]} | {cells[1]} | {cells[2]} | "
                         f"{note if dataset == C.DATASETS[0] else ''} |")
    lines.append("")
    payload["small_object_gate"] = small_payload

    # final module-level gate: every candidate against CTRL, plus cross-library floor
    lines += ["## Final gate (candidate vs CTRL)", "",
              "| arm | SYSU mean | SYSU both seeds positive | LEVIR mean | verdict |",
              "|---|---|---|---|---|"]
    final = {}
    for base in C.BASE_ORDER[1:]:
        deltas = {dataset: paired_delta(rows, base, dataset, "CTRL") for dataset in C.DATASETS}
        means = {dataset: deltas[dataset]["mean"] for dataset in C.DATASETS}
        primary, other = means[C.DATASETS[0]], means[C.DATASETS[1]]
        same_positive = deltas[C.DATASETS[0]]["same_positive"]
        small_note = small_notes[base]
        small_ok = small_note.startswith("pass")
        if primary is None or other is None:
            note = "pending_or_unpaired"
        elif primary >= C.FINAL_GATE["minimum"] and same_positive and other >= floor and small_ok:
            note = (f"pass (SYSU {primary:+.2f} >= 0.59, both seeds positive; "
                    f"LEVIR {other:+.2f} >= {floor:+.2f}; tiny objects hold)")
        elif primary >= C.FINAL_GATE["minimum"] and same_positive and other >= floor:
            note = f"F1 gate met but blocked by small-object gate ({small_note})"
        elif abs(primary) <= C.FINAL_GATE["noise"]:
            note = f"inside noise (SYSU {primary:+.2f})"
        elif primary >= C.FINAL_GATE["minimum"] and not same_positive:
            note = f"directional only (SYSU {primary:+.2f}, seeds not both positive)"
        else:
            note = f"fail (SYSU {primary:+.2f}, LEVIR {other:+.2f})"
        final[base] = dict(sums=means, same_positive=same_positive,
                           small_object=small_note, verdict=note)
        left = f"{means[C.DATASETS[0]]:+.4f}" if means[C.DATASETS[0]] is not None else "pending"
        right = f"{means[C.DATASETS[1]]:+.4f}" if means[C.DATASETS[1]] is not None else "pending"
        lines.append(f"| {base} | {left} | {same_positive} | {right} | {note} |")
    payload["final_gate"] = final
    print("\n".join(lines))
    Path(args.markdown).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # TEST: descriptive per-seed table, never a decision input
    test_lines = ["# Run13 TEST (descriptive only, threshold 0.5)", "",
                  "| dataset | arm | seed | test F1 | recall | precision | OA | IoU | Kappa | params (M) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
    test_rows = []
    for dataset in C.DATASETS:
        for base in C.BASE_ORDER:
            for seed in C.SEEDS:
                entry = rows[(base, dataset)][seed]["test"]
                if entry is None:
                    test_lines.append(f"| {dataset} | {base} | {seed} | pending | - | - | - | - | - | - |")
                    continue
                test_lines.append(
                    f"| {dataset} | {base} | {seed} | {entry['test_f1']:.4f} | {entry['recall']:.2f} | "
                    f"{entry['precision']:.2f} | {entry['oa']:.2f} | {entry['iou']:.2f} | "
                    f"{entry['kappa']:.2f} | {entry['total_params_m']:.6f} |")
                test_rows.append(dict(dataset=dataset, arm=base, seed=seed, **entry))
    print("\n".join(test_lines))
    Path(args.test_markdown).write_text("\n".join(test_lines) + "\n", encoding="utf-8")
    Path(args.test_json).write_text(json.dumps(dict(protocol=C.PROTOCOL,
                                                    note="descriptive only; threshold 0.5",
                                                    rows=test_rows), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
