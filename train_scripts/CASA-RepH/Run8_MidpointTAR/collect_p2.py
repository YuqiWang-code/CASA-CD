#!/usr/bin/env python3
"""Collect P2 (40K, 3 seeds) val-probe results with paired per-seed readings.

Every job in jobs_P2.json is resolved from its own run_manifest.json and
val_probe_result.json; per-baseline paired deltas (CG, H-Plain, E-Rep, H-O-Rep)
are computed only on seeds where both arms have valid results.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run8_common as C  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=C.DEFAULT_ROOT)
    parser.add_argument("--stage", default="P2")
    parser.add_argument("--jobs", default="")
    parser.add_argument("--protocol", default=C.PROTOCOL)
    parser.add_argument("--out", default=str(HERE / "results" / "p2_summary.csv"))
    parser.add_argument("--out-means", default=str(HERE / "results" / "p2_means.csv"))
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args(argv)
    jobs_path = Path(args.jobs) if args.jobs else HERE / f"jobs_{args.stage}.json"
    jobs = C.read_json(jobs_path)
    if not isinstance(jobs, list) or not jobs:
        print(f"jobs file missing or empty: {jobs_path}", file=sys.stderr)
        return 2
    rows = []
    missing = []
    for job in jobs:
        resolved = C.resolve_completed_attempt(args.root, args.stage, job, args.protocol)
        if resolved is not None:
            row = C.make_row(job, "ok", resolved)
        else:
            reason = C.latest_attempt_reason(args.root, args.stage, job, args.protocol)
            row = C.make_row(job, "missing", reason=reason or "no valid completed attempt")
            missing.append((C.job_key(job), row["reason"]))
        rows.append(row)
    C.add_pair_deltas(rows)
    summary = C.summarize_rows(rows, jobs)
    C.write_csv(Path(args.out), rows)
    C.write_csv(Path(args.out_means), summary)
    print(f"[collect_{args.stage}] valid {len(jobs) - len(missing)}/{len(jobs)}; "
          f"wrote {args.out} and {args.out_means}")
    for row in summary:
        if row["n_valid"]:
            pairs = ", ".join(
                f'{label}:n={row[f"delta_pp_vs_{label}_n"]} '
                f'mean={row[f"delta_pp_vs_{label}_mean"]}'
                for label, _ in C.BASELINE_LABELS)
            print(f"[collect_{args.stage}] {row['dataset']} {row['arm']}: "
                  f"seeds={row['seeds_valid']} F1={row['F1_mean']} paired({pairs})")
    for key, reason in missing:
        print(f"[collect_{args.stage}] MISSING {key}: {reason}")
    if missing:
        print(f"[collect_{args.stage}] {len(missing)} job(s) missing/invalid", file=sys.stderr)
        if not args.allow_missing:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
