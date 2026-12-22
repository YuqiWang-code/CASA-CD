"""Launch one Run6 job: ``run_one.py <arm> <dataset> --gpu N [--resume]``."""
import argparse
import os

import config as C


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=tuple(C.ARMS))
    parser.add_argument("dataset", choices=C.DATASETS)
    parser.add_argument("--gpu", type=int, default=C.GPUS[0])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.gpu not in C.GPUS:
        raise SystemExit(f"GPU {args.gpu} is not in the authorized Run6 GPU list {C.GPUS}")
    if (args.arm, args.dataset) not in C.experiments():
        raise SystemExit(f"{(args.arm, args.dataset)} is not in the Run6 job matrix")

    out = C.run_dir(args.arm, args.dataset)
    ckpt = C.checkpoint_dir(args.arm, args.dataset)
    if args.resume and not (ckpt / "last.pth").is_file():
        raise SystemExit(
            f"--resume requested but checkpoint is missing: {ckpt / 'last.pth'}")
    if not args.resume and (ckpt / "last.pth").exists():
        raise SystemExit(
            "existing Run6 checkpoint without --resume; use --resume to continue: "
            f"{ckpt / 'last.pth'}")
    out.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)

    command = [
        os.sys.executable, str(C.train_script()),
        "--dataset-root", str(C.DATA / args.dataset),
        "--output-dir", str(out),
        "--checkpoint-dir", str(ckpt),
        "--pretrained", str(C.PRETRAINED),
        *C.model_options(args.arm),
        "--seed", str(C.seed_for(args.arm)),
        "--attention-seed", str(C.seed_for(args.arm)),
        "--guide-weight", str(C.GUIDE_WEIGHT),
        "--batch-size", "32",
        "--max-steps", str(C.TRAIN_STEPS),
        "--num-workers", "1",
        "--selection-split", C.SELECTION,
        "--device", "cuda",
    ]
    if args.resume:
        command.append("--resume")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    log = open(out / "train_log.txt", "a" if args.resume else "w")
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
