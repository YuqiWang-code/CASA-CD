"""Verdict fixtures for ``compare.py``.

The gates must be per seed and per dataset: an average that passes while one
seed fails is not a pass, and a missing run is pending rather than zero.  These
fixtures build tiny fake artifacts, so the comparator is tested without any
checkpoint or dataset.
"""
import json
import shutil
import tempfile
from pathlib import Path

import compare
import config as C


def _fake_run(root, arm, dataset, seed, val_f1, boundary=(90.0, 80.0, 70.0),
              tiny=(0.60, 0.55, 0.02), test_f1=90.0, extra_test_lines=""):
    spec = C.BASE_ARMS[C.base_of(arm)]
    directory = Path(root) / arm / dataset
    directory.mkdir(parents=True, exist_ok=True)
    modules = dict(module=spec["module"])
    if spec.get("kv_mode"):
        modules["kv_mode"] = spec["kv_mode"]
    if spec.get("source_rep"):
        modules["source_rep"] = spec["source_rep"]
    manifest = dict(protocol=C.PROTOCOL, seed=seed, selection_split="val",
                    actual_steps=C.steps_for(arm), dataset=dataset, **modules)
    (directory / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    spatial = {
        "boundary_1px": dict(F1=boundary[0]),
        "boundary_2px": dict(F1=boundary[1]),
        "boundary_3px": dict(F1=boundary[2]),
        "components": {
            "by_area": {C.SMALL_OBJECT_GATE["stratum"]: dict(
                component_recall=tiny[0], pixel_recall=tiny[1],
                detected=5, total=8, coverage=0.5)},
            "background": dict(fp_rate=tiny[2]),
        },
    }
    result = dict(protocol=C.PROTOCOL, best_selection_f1=val_f1, best_epoch=7,
                  selection_split="val", independent_test=True,
                  validation_spatial_diagnostics=spatial, test_threshold=0.5)
    (directory / "result.json").write_text(json.dumps(result), encoding="utf-8")
    block = "\n".join([
        "=== TEST RESULTS ===",
        f"[MODE] casa_pyramid_{spec['module']}",
        "[TOTAL-PARAMS] 2.025667 M",
        "[TRAINABLE-PARAMS] 2.072276 M",
        f"Recall=0.900000 | Precision=0.900000 | OA=0.990000 | F1={test_f1 / 100:.6f} | "
        "IoU=0.800000 | Kappa=0.800000",
        "[BEST-EPOCH] 7",
        extra_test_lines,
        "=== END TEST RESULTS ===",
    ])
    (directory / "train_log.txt").write_text(block + "\n", encoding="utf-8")


def _matrix(root, value_by_arm):
    """Build every cell; ``value_by_arm(base, dataset, seed)`` returns val F1 pp."""
    for dataset in C.DATASETS:
        for base in C.BASE_ORDER:
            for seed in C.SEEDS:
                _fake_run(root, C.arm_name(base, seed), dataset, seed,
                          value_by_arm(base, dataset, seed))


def test_contrast_passes_only_when_every_seed_clears_its_threshold():
    root = Path(tempfile.mkdtemp())
    try:
        _matrix(root, lambda base, dataset, seed: 80.0 if base != "LEGACY" else 79.0)
        rows = compare.collect(root)
        item = next(entry for entry in C.CONTRASTS if entry["name"] == "SSR")
        assert compare.contrast(rows, item)["status"] == "pass"
    finally:
        shutil.rmtree(root)


def test_a_positive_mean_with_one_failing_seed_is_not_a_pass():
    root = Path(tempfile.mkdtemp())
    try:
        def value(base, dataset, seed):
            if base == "REFINE" and dataset == C.DATASETS[0] and seed == C.SEEDS[1]:
                return 79.5          # +0.50 on seed 2334, +0.50 mean, but -0.50 here
            if base == "REFINE":
                return 80.5
            if base == "LEGACY":
                return 80.0
            return 80.0
        _matrix(root, value)
        rows = compare.collect(root)
        item = next(entry for entry in C.CONTRASTS if entry["name"] == "SSR")
        result = compare.contrast(rows, item)
        assert result["status"] == "fail", result
        assert any("SYSU" in failure for failure in result["failures"])
    finally:
        shutil.rmtree(root)


def test_a_missing_run_is_pending_not_zero():
    root = Path(tempfile.mkdtemp())
    try:
        _matrix(root, lambda base, dataset, seed: 80.0)
        shutil.rmtree(Path(root) / C.arm_name("STRAC_FULL", C.SEEDS[0]) / C.DATASETS[1])
        rows = compare.collect(root)
        item = next(entry for entry in C.CONTRASTS if entry["name"] == "attention")
        assert compare.contrast(rows, item)["status"] == "pending"
        final = next(entry for entry in C.CONTRASTS if entry["name"] == "final")
        assert compare.contrast(rows, final)["status"] == "pending"
    finally:
        shutil.rmtree(root)


def test_edge_gate_fails_when_one_seed_loses_bf1_at_2():
    root = Path(tempfile.mkdtemp())
    try:
        def boundary(base, dataset, seed):
            base_boundary = (90.0, 80.0, 70.0)
            if base == "STRAC_FULL":
                delta = 0.2 if seed == C.SEEDS[0] else -0.2
                return (90.0, 80.0 + delta, 70.0)
            return base_boundary
        for dataset in C.DATASETS:
            for base in C.BASE_ORDER:
                for seed in C.SEEDS:
                    _fake_run(root, C.arm_name(base, seed), dataset, seed, 80.0,
                              boundary=boundary(base, dataset, seed))
        rows = compare.collect(root)
        assert compare.edge(rows)["status"] == "fail"
    finally:
        shutil.rmtree(root)


def test_tiny_object_gate_fails_when_recall_drops_more_than_one_point():
    root = Path(tempfile.mkdtemp())
    try:
        for dataset in C.DATASETS:
            for base in C.BASE_ORDER:
                for seed in C.SEEDS:
                    tiny = (0.60, 0.55, 0.02)
                    if base == "STRAC_FULL" and dataset == C.DATASETS[0] and seed == C.SEEDS[1]:
                        tiny = (0.40, 0.55, 0.02)
                    _fake_run(root, C.arm_name(base, seed), dataset, seed, 80.0, tiny=tiny)
        rows = compare.collect(root)
        assert compare.small_object(rows, "STRAC_FULL")["status"] == "fail"
    finally:
        shutil.rmtree(root)


def test_incomplete_test_block_is_pending_and_structural_problems_are_reported():
    root = Path(tempfile.mkdtemp())
    try:
        _matrix(root, lambda base, dataset, seed: 80.0)
        arm = C.arm_name("LEGACY", C.SEEDS[0])
        directory = Path(root) / arm / C.DATASETS[0]
        log = directory / "train_log.txt"
        log.write_text("=== TEST RESULTS ===\n[BEST-EPOCH] 7\n=== END TEST RESULTS ===\n",
                       encoding="utf-8")
        manifest_path = directory / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["protocol"] = "casa_minor_run13_lsd_v1"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        rows = compare.collect(root)
        cell = rows[("LEGACY", C.DATASETS[0])][C.SEEDS[0]]
        assert cell["test"] is None
        assert any("protocol" in problem for problem in cell["problems"])
    finally:
        shutil.rmtree(root)


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print(f"[OK] {name}")
    print("[TESTS] compare fixtures passed")
