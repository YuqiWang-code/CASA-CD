"""Launch one Run1 job: ``run_one.py <arm> <dataset> --gpu N [--resume]``.

A failed job keeps its log and checkpoint: re-launching without ``--resume`` is
refused when either exists, so an accidental second start cannot overwrite the
evidence of the first attempt.  Resuming also loads ``run_manifest.json`` and
refuses a different protocol.
"""
import argparse
import json
import os

import config as C


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=tuple(C.ARMS))
    parser.add_argument("dataset", choices=("SYSU-CD-256", "LEVIR-CD-256"))
    parser.add_argument("--gpu", type=int, default=C.GPUS[0])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (args.arm, args.dataset) not in C.experiments():
        raise SystemExit(f"{(args.arm, args.dataset)} is not in the Run1 job matrix")

    out = C.run_dir(args.arm, args.dataset)
    ckpt = C.checkpoint_dir(args.arm, args.dataset)
    last = ckpt / "last.pth"
    log_path = out / "train_log.txt"
    manifest_path = out / "run_manifest.json"
    if not args.resume and (last.exists() or log_path.exists() or manifest_path.exists()):
        raise SystemExit(
            f"{out} already holds a run (log={log_path.exists()}, "
            f"manifest={manifest_path.exists()}, checkpoint={last.exists()}); "
            f"pass --resume to continue it")
    if args.resume:
        if not last.exists():
            raise SystemExit(f"{args.arm}/{args.dataset} has no checkpoint to resume from")
        if not manifest_path.is_file():
            raise SystemExit(f"{args.arm}/{args.dataset} has no run_manifest.json to verify")
        protocol = json.loads(manifest_path.read_text(encoding="utf-8")).get("protocol")
        if protocol != C.PROTOCOL:
            raise SystemExit(f"checkpoint protocol {protocol!r} is not {C.PROTOCOL!r}")
    for path in (out, ckpt):
        path.mkdir(parents=True, exist_ok=True)

    command = [
        os.sys.executable, str(C.train_script()),
        "--dataset-root", str(C.DATA / args.dataset),
        "--output-dir", str(out),
        "--checkpoint-dir", str(ckpt),
        "--pretrained", str(C.PRETRAINED),
        *C.model_options(args.arm),
        "--seed", str(C.seed_for(args.arm)),
        "--context-seed", str(C.seed_for(args.arm)),
        "--batch-size", str(C.batch_for(args.arm)),
        "--max-steps", str(C.steps_for(args.arm)),
        "--num-workers", "1",
        "--per-image-metrics",
    ]
    if args.resume:
        command.append("--resume")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    # Appending on resume keeps the epoch history of the interrupted session.
    log = open(log_path, "a" if args.resume else "w")
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
