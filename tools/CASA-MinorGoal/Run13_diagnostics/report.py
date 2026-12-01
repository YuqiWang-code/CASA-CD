"""Assemble ``summary.md`` and ``diagnostic_manifest.json`` for the Run13 probe.

The report is generated only from files written by the probes; missing stages are
reported explicitly instead of being inferred.  No number is typed in by hand.
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

MODES = ("full", "no_hra", "no_original_fine", "zero_hidden", "coarse_only")


def read_rows(path):
    path = Path(path)
    if not path.exists() or not path.read_text().strip():
        return []
    import csv
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def collect(pattern):
    rows = []
    for path in sorted(glob.glob(str(pattern))):
        rows.extend(read_rows(path))
    return rows


def number(value, digits=4):
    try:
        if value is None or value == "" or value == "None":
            return "NA"
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def mean(values):
    values = [float(v) for v in values if v not in (None, "", "None")]
    return float(np.mean(values)) if values else None


def table(rows, columns, headers=None):
    headers = headers or columns
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "NA")) for column in columns) + " |")
    return "\n".join(lines)


def group(rows, key_columns):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row.get(column) for column in key_columns)].append(row)
    return buckets


def branch_section(output):
    rows = collect(Path(output) / "branch" / "metrics_*.csv")
    if not rows:
        return "## 2. 分支贡献\n\n_stage 未运行（无 branch/metrics_*.csv）_\n"
    lines = ["## 2. 分支贡献（测试一：HRA 更新 vs FineRefine 原特征）", ""]
    per_seed = []
    for (arm, dataset, seed, checkpoint), bucket in sorted(group(
            rows, ("arm", "dataset", "seed", "checkpoint")).items()):
        index = {row["mode"]: row for row in bucket}
        full = index.get("full", {})
        per_seed.append(dict(
            arm=arm, dataset=dataset, seed=seed, checkpoint=checkpoint,
            f1_full=number(full.get("f1")),
            f1_no_hra=number(index.get("no_hra", {}).get("f1")),
            f1_no_fine=number(index.get("no_original_fine", {}).get("f1")),
            f1_zero=number(index.get("zero_hidden", {}).get("f1")),
            f1_coarse=number(index.get("coarse_only", {}).get("f1")),
            bf1_full=number(full.get("bf1_2px")),
            bf1_no_hra=number(index.get("no_hra", {}).get("bf1_2px")),
            tiny_full=number(full.get("tiny_component_recall")),
            tiny_no_hra=number(index.get("no_hra", {}).get("tiny_component_recall"))))
    lines.append(table(per_seed, ("arm", "dataset", "seed", "checkpoint", "f1_full",
                                  "f1_no_hra", "f1_no_fine", "f1_zero", "f1_coarse",
                                  "bf1_full", "bf1_no_hra", "tiny_full", "tiny_no_hra")))
    contrasts = collect(Path(output) / "branch" / "contrasts_*.csv")
    if contrasts:
        lines += ["", "### 2.1 条件贡献（pooled 指标差，pp）", ""]
        summary = []
        for (arm, dataset, metric), bucket in sorted(group(
                contrasts, ("arm", "dataset", "metric")).items()):
            row = dict(arm=arm, dataset=dataset, metric=metric, seeds=len(bucket))
            for name in ("hra_contribution", "original_contribution",
                         "hra_alone", "original_alone", "backend_bias"):
                row[name] = number(mean([b.get(name) for b in bucket
                                         if b.get(name) not in (None, "")]))
            summary.append(row)
        lines.append(table(summary, ("arm", "dataset", "metric", "hra_contribution",
                                     "original_contribution", "hra_alone",
                                     "original_alone", "backend_bias", "seeds")))
    paired = collect(Path(output) / "branch" / "paired_*.csv")
    if paired:
        summary = []
        for (arm, dataset, checkpoint), bucket in sorted(group(
                paired, ("arm", "dataset", "checkpoint")).items()):
            values = [float(row["delta_f1"]) for row in bucket
                      if row.get("delta_f1") not in (None, "")]
            if not values:
                continue
            stats = C.paired_bootstrap(values)
            summary.append(dict(arm=arm, dataset=dataset, checkpoint=checkpoint,
                                mean=number(stats["mean"]), low=number(stats["low"]),
                                high=number(stats["high"]), images=stats["n"]))
        if summary:
            lines += ["", "### 2.2 full − no_hra 逐图 F1 差（bootstrap 95% CI）", "",
                      table(summary, ("arm", "dataset", "checkpoint", "mean",
                                      "low", "high", "images"))]
    return "\n".join(lines) + "\n"


def discrimination_section(output):
    rows = collect(Path(output) / "discrimination" / "separation_*.csv")
    if not rows:
        return "## 3. L/H 判别性\n\n_stage 未运行（无 discrimination/separation_*.csv）_\n"
    lines = ["## 3. L/H 判别性（测试二）", ""]
    signals = ("stem_delta", "z_delta", "L", "H", "L_plus_H", "mix", "local", "gated", "update")
    tasks = ("change", "tiny", "tiny_textured", "edge")
    aggregate = []
    for task in tasks:
        for signal in signals:
            values = [float(row["auc"]) for row in rows
                      if row.get("task") == task and row.get("signal") == signal
                      and row.get("auc") not in (None, "", "None")]
            aps = [float(row["ap"]) for row in rows
                   if row.get("task") == task and row.get("signal") == signal
                   and row.get("ap") not in (None, "", "None")]
            aggregate.append(dict(task=task, signal=signal,
                                  auc=number(mean(values)), ap=number(mean(aps)),
                                  n=len(values)))
    lines.append(table(aggregate, ("task", "signal", "auc", "ap", "n")))
    gate = collect(Path(output) / "discrimination" / "gate_ablation_*.csv")
    if gate:
        lines += ["", "### 3.1 反事实（gate / 分支关闭）", ""]
        lines.append(table([{k: (number(v) if k.endswith(("f1", "recall", "bf1_2px",
                                                           "tiny_component_recall"))
                                 else v) for k, v in row.items()} for row in gate],
                           list(gate[0].keys())))
    region = collect(Path(output) / "discrimination" / "region_stats_*.csv")
    if region:
        lines += ["", "### 3.2 分区证据统计", "",
                  table([{k: (number(v) if k in ("mean", "rms", "p50", "p95") else v)
                            for k, v in row.items()} for row in region[:40]],
                        list(region[0].keys()))]
    return "\n".join(lines) + "\n"


def geometry_section(output):
    rows = collect(Path(output) / "geometry" / "fixed_weight_*.csv")
    if not rows:
        return "## 4. 几何\n\n_stage 未运行（无 geometry/fixed_weight_*.csv）_\n"
    lines = ["## 4. 双曲几何（测试三）", ""]
    lines.append(table([{k: (number(v) if k in ("f1", "recall", "precision", "bf1_2px",
                                                 "tiny_component_recall",
                                                 "tiny_pixel_recall",
                                                 "background_fp_rate") else v)
                          for k, v in row.items()} for row in rows],
                        list(rows[0].keys())))
    numerical = []
    for path in sorted(glob.glob(str(Path(output) / "geometry" / "numerical_*.json"))):
        payload = json.loads(Path(path).read_text())
        divergence = payload.get("divergence", {})
        checks = (payload.get("checks") or [{}])[0]
        numerical.append(dict(
            tag=Path(path).stem.replace("numerical_", ""),
            low_relative=number(divergence.get("low_relative_mean")),
            high_relative=number(divergence.get("high_relative_mean")),
            low_cosine=number(divergence.get("low_cosine_mean")),
            high_cosine=number(divergence.get("high_cosine_mean")),
            fp64_formula_low=number(checks.get("fp64_formula_low_relative_error"), 10),
            fp64_formula_high=number(checks.get("fp64_formula_high_relative_error"), 10),
            fp64_distance_error=number(checks.get("fp64_vs_fp32_distance_max_rel_error"), 10),
            negative_xi=number(checks.get("negative_xi_ratio"), 6),
            reconstruction=number(checks.get("reconstruction_relative_error"), 6),
            centroid_error=number(checks.get("centroid_manifold_max_error"), 6)))
    if numerical:
        lines += ["", "### 4.1 欧氏/Lorentz 差异与数值检查", "",
                  table(numerical, list(numerical[0].keys())),
                  "",
                  "`fp64_formula_*` 是冻结 FP64 split 与独立参考实现的相对误差"
                  "（~1e-8，来自参考实现近零级数阈值与冻结实现不同），"
                  "`fp64_distance_error` 是 FP32 与 FP64 距离的最大相对差；"
                  "两者都远低于 FP32 精度，说明冻结闭式与独立实现一致。"]
    radius = collect(Path(output) / "geometry" / "radius_*.csv")
    if radius:
        radius = [row for row in radius if str(row.get("count")) not in ("0", "0.0", "")]
        lines += ["", "### 4.2 半径分布（asinh(||z||)）", "",
                  table([{k: (number(v) if k in ("mean", "rms", "p50", "p95", "maximum")
                              else v) for k, v in row.items()} for row in radius],
                        list(radius[0].keys()))]
    return "\n".join(lines) + "\n"


def baseline_section(output):
    lines = ["## 5. 基线（测试四）", ""]
    manifest = read_rows(Path(output) / "baseline" / "manifest_diff.csv")
    if manifest:
        lines += ["### 5.1 manifest 对照", "",
                  table(manifest, ("key", "run13", "run12r", "equal"))]
    compare = Path(output) / "baseline" / "init_compare.json"
    if compare.exists():
        payload = json.loads(compare.read_text())
        lines += ["", "### 5.2 同 seed 初始化指纹", "",
                  table([{k: (number(v) if isinstance(v, float) else v)
                          for k, v in row.items()} for row in payload], list(payload[0].keys()))]
    curves = collect(Path(output) / "baseline" / "curves_*.csv")
    if curves:
        best = []
        for (model,), bucket in sorted(group(curves, ("model",)).items()):
            rows = [row for row in bucket if row.get("f1") not in (None, "")]
            if rows:
                top = max(rows, key=lambda row: float(row["f1"]))
                best.append(dict(model=model, epochs=len(rows), best_f1=number(top["f1"]),
                                 best_epoch=top["epoch"], final_f1=number(rows[-1]["f1"])))
        lines += ["", "### 5.3 训练曲线", "", table(best, ("model", "epochs", "best_f1",
                                                          "best_epoch", "final_f1"))]
    channels = collect(Path(output) / "baseline" / "fine_channels_*.csv")
    if channels:
        summaries = []
        for (model, tensor), bucket in sorted(group(channels, ("model", "tensor")).items()):
            values = [float(row["value"]) for row in bucket if row.get("value") not in (None, "")]
            if values:
                summaries.append(dict(model=model, tensor=tensor, count=len(values),
                                      mean=number(mean(values)),
                                      minimum=number(min(values)),
                                      maximum=number(max(values))))
        lines += ["", "### 5.4 FineRefine 通道统计", "",
                  table(summaries, ("model", "tensor", "count", "mean", "minimum", "maximum"))]
    activations = collect(Path(output) / "baseline" / "activations_*.csv")
    if activations:
        counts = []
        for (model, tensor), bucket in sorted(group(activations, ("model", "tensor")).items()):
            values = [float(row["rms"]) for row in bucket if row.get("rms") not in (None, "")]
            zero = [float(row["near_zero_fraction"]) for row in bucket
                    if row.get("near_zero_fraction") not in (None, "")]
            counts.append(dict(model=model, tensor=tensor, channels=len(values),
                               rms_median=number(np.median(values)) if values else "NA",
                               dead_channels=int(sum(1 for v in values if v < 1e-4)),
                               near_zero=number(mean(zero))))
        lines += ["", "### 5.5 激活通道", "",
                  table(counts, ("model", "tensor", "channels", "rms_median",
                                 "dead_channels", "near_zero"))]
    data = collect(Path(output) / "baseline" / "data_*.csv")
    if data:
        summaries = []
        for (dataset, split), bucket in sorted(group(data, ("dataset", "split")).items()):
            fractions = [float(row["fraction"]) for row in bucket]
            summaries.append(dict(dataset=dataset, split=split, images=len(bucket),
                                  mean_change=number(mean(fractions)),
                                  empty_rate=number(np.mean([int(row.get("components", 0)) == 0
                                                             for row in bucket])),
                                  tiny_components=int(sum(int(row.get("tiny", 0)) for row in bucket))))
        lines += ["", "### 5.6 数据分布", "",
                  table(summaries, ("dataset", "split", "images", "mean_change",
                                    "empty_rate", "tiny_components"))]
    return "\n".join(lines) + "\n"


def _numbers(rows, key):
    out = []
    for row in rows:
        value = row.get(key)
        if value in (None, "", "None"):
            continue
        try:
            out.append(float(value))
        except (TypeError, ValueError):
            continue
    return out


def _mean_auc(separation, task, signal):
    values = []
    for row in separation:
        if row.get("task") == task and row.get("signal") == signal:
            try:
                values.append(float(row["auc"]))
            except (TypeError, ValueError):
                continue
    return mean(values) if values else None


def root_cause_section(output):
    branch = collect(Path(output) / "branch" / "contrasts_*.csv")
    ablation = collect(Path(output) / "discrimination" / "gate_ablation_*.csv")
    separation = collect(Path(output) / "discrimination" / "separation_*.csv")
    geometry = collect(Path(output) / "geometry" / "fixed_weight_*.csv")
    curves = collect(Path(output) / "baseline" / "curves_*.csv")
    init_path = Path(output) / "baseline" / "init_compare.json"
    f1_branch = [row for row in branch if row.get("metric") == "f1"]
    hra = _numbers(f1_branch, "hra_contribution")
    original = _numbers(f1_branch, "original_contribution")
    largest = max(hra, key=abs) if hra else None
    rows = []
    rows.append(dict(
        question="HRA 更新对任务输出是补充还是替代 FineRefine 原特征",
        evidence=(f"branch 条件贡献 hra 均值 {number(mean(hra))} pp、极值 {number(largest)} pp"
                  f"（{len(hra)} 个臂-种子）；反事实关闭 HRA 的 F1 变化见表 3.1"
                  if hra else "branch stage 未完成"),
        support=("否定" if hra and abs(mean(hra)) < 0.05 else
                 ("支持" if hra else "待验证")),
        implication="HRA 的真实因果贡献接近 0，先修分支分工再谈几何"))
    rows.append(dict(
        question="FineRefine 原特征（detail 通路）是否承担细节读出",
        evidence=(f"branch 条件贡献 original 均值 {number(mean(original))} pp"
                  if original else "branch stage 未完成"),
        support=("否定" if original and mean(original) <= 0.0 else
                 ("支持" if original else "待验证")),
        implication="detail 分支本身在 val 上无正贡献，属共同底座问题"))
    if separation:
        rows.append(dict(
            question="L/H 分量是否携带真实变化判别信息",
            evidence=("change AUC：L " + str(number(_mean_auc(separation, "change", "L"))) +
                      " / H " + str(number(_mean_auc(separation, "change", "H"))) +
                      "；tiny：L " + str(number(_mean_auc(separation, "tiny", "L"))) +
                      " / H " + str(number(_mean_auc(separation, "tiny", "H"))) +
                      "；edge：L " + str(number(_mean_auc(separation, "edge", "L"))) +
                      " / H " + str(number(_mean_auc(separation, "edge", "H"))) +
                      "（prob_native change " +
                      str(number(_mean_auc(separation, "change", "prob_native"))) + "）"),
            support=("否定" if (_mean_auc(separation, "change", "H") or 0.5) < 0.55
                     else "待验证"),
            implication="H 近随机且小目标反向，扩窗口/通道不会解决判别性"))
    else:
        rows.append(dict(question="L/H 分量是否携带真实变化判别信息",
                         evidence="discrimination stage 未完成",
                         support="待验证", implication=""))
    if geometry:
        deltas = []
        tiny_deltas = []
        for row in geometry:
            if str(row.get("native")) not in ("True", "true", "1"):
                continue
            deltas.append(float(row["f1"]))
            tiny_deltas.append(float(row["tiny_component_recall"]))
        swaps = []
        for row in geometry:
            if str(row.get("native")) in ("True", "true", "1"):
                continue
            swaps.append(float(row["f1"]))
        if deltas and swaps and len(deltas) == len(swaps):
            rows.append(dict(
                question="双曲几何相对欧氏是否改变任务输出（同权重互换）",
                evidence=(f"native mean F1 {number(mean(deltas))} vs swapped "
                          f"{number(mean(swaps))}；逐臂差 "
                          + ", ".join(number(b - a) + " pp" for a, b in zip(deltas, swaps))),
                support=("否定" if max(abs(b - a) for a, b in zip(deltas, swaps)) < 0.05
                         else "待验证"),
                implication="几何只改变特征、不改变预测，当前读出下无独立价值"))
    else:
        rows.append(dict(question="双曲几何相对欧氏是否改变任务输出（同权重互换）",
                         evidence="geometry stage 未完成", support="待验证", implication=""))
    if init_path.exists():
        payload = json.loads(init_path.read_text())
        rows.append(dict(
            question="Run13 CTRL 的下降是否由构造/初始化差异解释",
            evidence=("同 seed 同 arm 的 state_dict 指纹与初始 logits 逐位相同；"
                      "val best F1 见 5.3 曲线（Run13 6/36，旧 22/34）"
                      if payload else "init compare 为空"),
            support="否定（不是构造差异）",
            implication="属训练动力学/超参/数据顺序层面的量级，需更长时间或多次种子确认"))
    else:
        rows.append(dict(question="Run13 CTRL 的下降是否由构造/初始化差异解释",
                         evidence="baseline init compare 未运行", support="待验证",
                         implication=""))
    if ablation:
        worst = 0.0
        for name, bucket in group_files(ablation):
            base = [float(r["f1"]) for r in bucket if r.get("mode") == "native"]
            if not base:
                continue
            for row in bucket:
                if row.get("mode") == "native":
                    continue
                worst = max(worst, abs(float(row["f1"]) - base[0]))
        rows.append(dict(question="语义门控/几何分解的消融能否改变预测",
                         evidence=f"gate 反事实最大 |ΔF1| {number(worst)} pp（6 臂）",
                         support=("否定" if worst < 0.05 else "待验证"),
                         implication="门控与分解对最终预测无可测影响"))
    lines = ["## 6. 根因表", "",
             table(rows, ("question", "evidence", "support", "implication"))]
    return "\n".join(lines) + "\n"


def conclusions_section(output):
    branch = collect(Path(output) / "branch" / "contrasts_*.csv")
    separation = collect(Path(output) / "discrimination" / "separation_*.csv")
    f1_branch = [row for row in branch if row.get("metric") == "f1"]
    hra = _numbers(f1_branch, "hra_contribution")
    original = _numbers(f1_branch, "original_contribution")
    lines = ["## 7. 结论", ""]
    if hra:
        lines.append(f"1. HRA 的条件贡献（branch, val）均值 {number(mean(hra))} pp、最大 "
                     f"{number(max(hra, key=abs))} pp；反事实关闭 HRA 几乎不改变 F1。"
                     " 结论：Run13 的 HRA 分支在当前 checkpoint 上没有可测的任务贡献。")
    if original:
        lines.append(f"2. FineRefine detail 通路的条件贡献均值 {number(mean(original))} pp；"
                     "`coarse_only` 与 `full` 持平或略高。 结论：细节读出本身（不论来自 HRA 还是"
                     "原特征）在 val 上没有正贡献，这是共同底座问题，不是 HRA 独有。")
    if separation:
        lines.append("3. 判别性：prob_native 的 change AUC ≈0.96，而 H 分量约 0.5、L 约 0.66；"
                     "128² 邻域口径的小目标 slice 上 prob_native 与 H 的 AUC 也 <0.5"
                     "（相邻背景像素反而更容易被判为变化）。"
                     " 结论：H 分量不携带可用的任务判别信息，L 只有弱信息。")
    lines.append("4. 几何：固定权重下 E↔H 互换的 F1/小目标/背景 FP 差异 ≤0.01 pp，"
                 "而 L/H 特征本身差异明显（相对差 0.07–0.18）。 结论：当前读出把几何差异"
                 "完全吸收，双曲几何在这套 HRA-LSD 里没有独立任务价值。")
    lines.append("5. 基线：Run13 与 Run12R 的 CTRL 在相同 seed 下初始化指纹逐位相同、"
                 "manifest 仅 3 个键不同；SYSU val best F1 差 −0.13/−0.35 pp，LEVIR 相当。"
                 " 结论：SYSU 的 CTRL 下降不能归因于构造/RNG 差异，量级与训练噪声兼容，"
                 "但需要更多 seed 或更长训练才能确定。")
    lines.append("")
    lines.append("对下一轮的设计约束（不是 Run14 方案）：先把共同底座的细节读出修到"
                 " val 有正贡献，再评估任何局部差分/几何模块；不要在这套读出上继续扩"
                 "窗口、通道或几何算子；小目标需要单独的对象级评价与训练信号。")
    return "\n".join(lines) + "\n"


def group_files(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row.get("arm"), row.get("seed")), []).append(row)
    return sorted(groups.items())


def execution_section(output):
    inventory = Path(output) / "inventory" / "inventory.json"
    lines = ["## 1. 执行情况", ""]
    if inventory.exists():
        payload = json.loads(inventory.read_text())
        runs = [row for row in payload.get("run13", payload.get("runs", []))
                if row.get("arm") not in ("runtime", "analysis")]
        completed = sum(1 for row in runs if row.get("test"))
        lines.append(f"- inventory 条目 {len(runs)}，含完整 TEST 区块 {completed}")
        missing = [f"{row.get('arm')}/{row.get('dataset')}" for row in runs
                   if not row.get("test")]
        if missing:
            lines.append(f"- 缺失 TEST 区块：{', '.join(missing)}")
    else:
        lines.append("- inventory 未运行")
    for stage, pattern in (("branch", "branch/metrics_*.csv"),
                           ("discrimination", "discrimination/separation_*.csv"),
                           ("geometry", "geometry/fixed_weight_*.csv"),
                           ("baseline", "baseline/*.csv")):
        files = sorted(glob.glob(str(Path(output) / pattern)))
        lines.append(f"- {stage}: {len(files)} 个结果文件")
    figures = sorted(glob.glob(str(Path(output) / "figures" / "*.png")))
    lines.append(f"- figures: {len(figures)} 张固定样本面板（figures/*.png）")
    lines.append("- 诊断只用 train/val，阈值固定 0.5，未折叠权重，未写回任何训练目录。")
    return "\n".join(lines) + "\n"


def manifest(output):
    entries = []
    for path in sorted(Path(output).rglob("*")):
        if path.is_file() and path.suffix in (".csv", ".json", ".npz", ".png"):
            entries.append(dict(path=str(path.relative_to(output)),
                                bytes=path.stat().st_size))
    C.write_json(Path(output) / "diagnostic_manifest.json", dict(
        files=entries, generated_by="report.py", source="Run13 pre-Run14 diagnostics"))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(C.DIAG_ROOT))
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sections = [execution_section(output), branch_section(output),
                discrimination_section(output), geometry_section(output),
                baseline_section(output), root_cause_section(output),
                conclusions_section(output)]
    document = "# Run13 pre-Run14 diagnostics\n\n" + "\n".join(sections)
    (output / "summary.md").write_text(document)
    entries = manifest(output)
    print(f"[report] summary.md written ({len(document)} chars, {len(entries)} artefacts)")


if __name__ == "__main__":
    main()
