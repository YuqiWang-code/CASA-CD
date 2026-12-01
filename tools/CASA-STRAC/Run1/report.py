"""Aggregate the Run1 preflight and diagnostics JSON into one markdown report.

Reads (all optional):
  ROOT/analysis/preflight/*.json          -- per-arm short-train measurements
  ROOT/analysis/diagnostics/*.json        -- branch / token / discrimination probes
  ROOT/<arm>/<dataset>/result.json        -- training results, once they exist

Writes ROOT/analysis/diagnostics/REPORT.md.  Nothing is inferred from TEST beyond
the descriptive columns the trainer already labelled.
"""
import json
from pathlib import Path

import common

ROOT = common.ROOT


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def preflight_section():
    lines = ["## Preflight (real batch-32 short train + full validation)", "",
             "| arm | dataset | steps | ms/step | peak MiB | val F1 | val s |",
             "|---|---|---|---|---|---|---|"]
    files = sorted((ROOT / "analysis" / "preflight").glob("*.json"))
    for path in files:
        value = read_json(path) or {}
        lines.append(f"| {value.get('arm')} | {value.get('dataset')} | {value.get('steps')} | "
                     f"{1000 * (value.get('step_seconds') or 0):.0f} | "
                     f"{value.get('peak_memory_mib')} | "
                     f"{(value.get('validation') or {}).get('f1', float('nan')):.4f} | "
                     f"{(value.get('validation') or {}).get('seconds')} |")
    if not files:
        lines.append("| — | — | — | — | — | — | — |")
    return lines


def branch_section():
    lines = ["", "## Branch counterfactuals", "",
             "| arm | dataset | variant | val F1 | ΔF1 vs full | mean \\|Δlogit\\| |",
             "|---|---|---|---|---|---|"]
    for path in sorted((ROOT / "analysis" / "diagnostics").glob("branch-*.json")):
        value = read_json(path) or {}
        full = (value.get("variants") or {}).get("full") or {}
        for variant, item in (value.get("variants") or {}).items():
            delta = item["f1"] - full.get("f1", item["f1"])
            lines.append(f"| {value.get('arm')} | {value.get('dataset')} | {variant} | "
                         f"{item['f1']:.4f} | {delta:+.4f} | "
                         f"{item.get('mean_logit_delta', float('nan')):.2e} |")
    return lines


def token_section():
    lines = ["", "## Prototype / KV usage", "",
             "| arm | dataset | level | entropy | separation | degenerate | participation (1..n) |",
             "|---|---|---|---|---|---|---|"]
    for path in sorted((ROOT / "analysis" / "diagnostics").glob("token-*.json")):
        value = read_json(path) or {}
        for scale, item in (value.get("levels") or {}).items():
            lines.append(f"| {value.get('arm')} | {value.get('dataset')} | {scale} | "
                         f"{item['entropy']:.3f} | {item['separation']:.3f} | "
                         f"{item['degenerate']:.3f} | {item.get('participation_mean', float('nan')):.2f} |")
    return lines


def discrimination_section():
    lines = ["", "## Change discrimination at 128²", "",
             "| arm | dataset | signal | pooled AUC |", "|---|---|---|---|"]
    for path in sorted((ROOT / "analysis" / "diagnostics").glob("discrimination-*.json")):
        value = read_json(path) or {}
        for name, auc in (value.get("pooled") or {}).items():
            lines.append(f"| {value.get('arm')} | {value.get('dataset')} | {name} | {auc:.4f} |")
    return lines


def baseline_section():
    lines = ["", "## Arm comparison on the shared validation split", "",
             "| run | arm | F1 | precision | recall |", "|---|---|---|---|---|"]
    for path in sorted((ROOT / "analysis" / "diagnostics").glob("baseline-*.json")):
        value = read_json(path) or {}
        for name, item in (value.get("images") or {}).items():
            lines.append(f"| {name} | {item['arm']} | {item['f1']:.4f} | "
                         f"{item['precision']:.4f} | {item['recall']:.4f} |")
        for contrast, stats in (value.get("bootstrap") or {}).items():
            lines.append(f"| {contrast} | paired ΔF1 | {stats['mean']:+.4f} "
                         f"({stats['low']:+.4f}, {stats['high']:+.4f}) | | |")
    return lines


def training_section():
    lines = ["", "## Training results (present only after the queue finishes)", "",
             "| arm | dataset | seed | F1 | best epoch | selection |", "|---|---|---|---|---|---|"]
    for result in sorted(ROOT.glob("*/*/result.json")):
        value = read_json(result) or {}
        lines.append(f"| {result.parent.parent.name} | {result.parent.name} | "
                     f"{value.get('seed')} | {value.get('test_f1', float('nan')):.4f} | "
                     f"{value.get('best_epoch')} | {value.get('selection_split')} |")
    return lines


def main():
    target = ROOT / "analysis" / "diagnostics" / "REPORT.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# CASA-STRAC Run1 — preflight and diagnostics", ""]
    lines += preflight_section() + branch_section() + token_section()
    lines += discrimination_section() + baseline_section() + training_section()
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[REPORT] {target}")


if __name__ == "__main__":
    main()
