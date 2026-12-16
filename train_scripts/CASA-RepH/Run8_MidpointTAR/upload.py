#!/usr/bin/env python3
"""Stage and upload the frozen RepH v8 Midpoint-TAR runtime.

The runtime is content-addressed: the same Code + scripts always map to the same
`runtime/v8-midtar-<sha12>` directory on the server.  An existing directory is
verified against its SHA256SUMS and kept untouched; nothing is deleted.
"""
import argparse
import gzip
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
PROTOCOL = "rep_h_v8_midtar_v1"
DEFAULT_ROOT = "/home/yqwang/outputs/CASA-CD/CASA-RepH/Run8"
TEXT_SUFFIXES = {".py", ".sh", ".json", ".md", ".txt", ".yaml", ".yml", ".cfg", ".ini"}
SKIP_NAMES = {"__pycache__", ".DS_Store", ".pytest_cache"}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_text_lf(path, text):
    """Write UTF-8 text with LF endings regardless of host platform."""
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def normalize_bytes(path, data):
    """Return (runtime_bytes, source_sha256, runtime_sha256, normalized)."""
    source_sha = sha256_bytes(data)
    if path.suffix.lower() in TEXT_SUFFIXES:
        normalized = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    else:
        normalized = data
    return normalized, source_sha, sha256_bytes(normalized), normalized != data


def collect_sources():
    """Yield (runtime_arcname, source_path, source_label)."""
    code = REPO_ROOT / "models_RepH" / "Code"
    if not code.is_dir():
        raise SystemExit(f"missing code directory: {code}")
    for path in sorted(code.rglob("*")):
        if not path.is_file() or any(part in SKIP_NAMES for part in path.parts):
            continue
        if path.suffix == ".pyc":
            continue
        rel = path.relative_to(code).as_posix()
        yield f"Code/{rel}", path, f"models_RepH/Code/{rel}"
    for path in sorted(HERE.iterdir()):
        if not path.is_file() or any(part in SKIP_NAMES for part in path.parts):
            continue
        if path.suffix.lower() not in {".py", ".sh", ".json"}:
            continue
        if path.name == "runtime_current.json":
            continue
        yield f"scripts/{path.name}", path, (
            f"train_scripts/CASA-RepH/Run8_MidpointTAR/{path.name}")


def git_commit():
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=30)
        if out.returncode != 0:
            return None
        commit = out.stdout.strip()
        status = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=30)
        dirty = bool(status.stdout.strip())
        return {"head": commit, "worktree_dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return None


def stage_runtime(staging_root):
    entries = []
    hash_input = []
    for arcname, source, source_label in collect_sources():
        data = source.read_bytes()
        runtime_bytes, src_sha, run_sha, normalized = normalize_bytes(source, data)
        entries.append({
            "arcname": arcname,
            "source": source,
            "source_label": source_label,
            "source_sha256": src_sha,
            "runtime_sha256": run_sha,
            "normalized_lf": normalized,
            "bytes": runtime_bytes,
        })
        hash_input.append(f"{arcname}\0{run_sha}\n")
    combined = sha256_bytes("".join(sorted(hash_input)).encode("utf-8"))
    name = f"v8-midtar-{combined[:12]}"
    stage_dir = staging_root / name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)
    files = {}
    manifest_rows = []
    for entry in entries:
        target = stage_dir / entry["arcname"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(entry["bytes"])
        if entry["arcname"] == "scripts/run_one.sh":
            target.chmod(0o755)
        files[entry["arcname"]] = entry["runtime_sha256"]
        manifest_rows.append((entry["runtime_sha256"], entry["arcname"]))
    for entry in entries:
        if entry["arcname"] == "scripts/run_one.sh":
            raw = entry["bytes"]
            if b"\r" in raw or not raw.startswith(b"#!/bin/bash\n"):
                raise SystemExit("run_one.sh must start with #!/bin/bash and use LF endings")
    runtime_manifest = {
        "protocol": PROTOCOL,
        "runtime_name": name,
        "source_digest": combined,
        "files": files,
        "count": len(files),
    }
    write_text_lf(stage_dir / "runtime_manifest.json",
                  json.dumps(runtime_manifest, indent=2, ensure_ascii=False) + "\n")
    sums = "".join(f"{digest}  {arcname}\n" for digest, arcname in sorted(manifest_rows, key=lambda x: x[1]))
    write_text_lf(stage_dir / "SHA256SUMS", sums)
    source_manifest = {
        "protocol": PROTOCOL,
        "runtime_name": name,
        "runtime_manifest_sha256": sha256_bytes(
            (stage_dir / "runtime_manifest.json").read_bytes()),
        "git": git_commit(),
        "datasets": ["LEVIR-CD-256", "SYSU-CD-256"],
        "arms": ["cg", "cg_mid_e_plain", "cg_mid_h_plain", "cg_mid_e_rep",
                 "cg_mid_h_rep", "cg_mid_o_rep"],
        "stages": {"P1": {"steps": 8000, "seeds": [2333, 2334], "jobs": 24},
                   "P2": {"steps": 40000, "seeds": [2333, 2334, 2335], "jobs": 36},
                   "P1S": {"steps": 8000, "seeds": [2333], "jobs": 10}},
        "selection_split": "val",
        "test_primary_threshold": 0.5,
        "files": [{
            "runtime_path": row["arcname"],
            "source_path": row["source_label"],
            "source_sha256": row["source_sha256"],
            "runtime_sha256": row["runtime_sha256"],
            "normalized_lf": row["normalized_lf"],
        } for row in entries],
    }
    write_text_lf(stage_dir / "source_manifest.json",
                  json.dumps(source_manifest, indent=2, ensure_ascii=False) + "\n")

    bundle_path = staging_root / f"{name}.tar.gz"
    with bundle_path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tar:
                for path in sorted(stage_dir.rglob("*")):
                    if path.is_file():
                        arcname = f"{name}/{path.relative_to(stage_dir).as_posix()}"
                        info = tar.gettarinfo(str(path), arcname=arcname)
                        info.mtime = 0
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        if path.name == "run_one.sh":
                            info.mode = 0o755
                        with path.open("rb") as handle:
                            tar.addfile(info, handle)
    bundle_sha = sha256_bytes(bundle_path.read_bytes())
    return {
        "name": name,
        "stage_dir": stage_dir,
        "bundle_path": bundle_path,
        "bundle_sha256": bundle_sha,
        "file_count": len(files),
        "runtime_manifest_sha256": source_manifest["runtime_manifest_sha256"],
    }


def remote_run(client, command, timeout=900):
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    if rc != 0:
        raise RuntimeError(f"remote command failed (rc={rc}): {command}\nSTDOUT:\n{out}\nSTDERR:\n{err}")
    return out


def connect():
    codex_dir = str(REPO_ROOT / ".codex")
    if codex_dir not in sys.path:
        sys.path.insert(0, codex_dir)
    import ssh as project_ssh  # .codex/ssh.py
    return project_ssh._conn()


def publish(info, root, set_current=True, client=None):
    name = info["name"]
    own_client = client is None
    if client is None:
        client = connect()
    try:
        remote_run(client, (f"mkdir -p '{root}/runtime' '{root}/runtime_bundles' '{root}/scales' "
                            f"'{root}/outputs' '{root}/checkpoints' '{root}/logs'"),
                   timeout=120)
        target = f"{root}/runtime/{name}"
        exists = remote_run(client, f"test -f '{target}/runtime_manifest.json' && echo yes || echo no").strip()
        sftp = client.open_sftp()
        try:
            bundle_remote = f"{root}/runtime_bundles/{name}.tar.gz"
            current = remote_run(client, f"sha256sum '{bundle_remote}' 2>/dev/null || true").strip()
            need_upload = not current.startswith(info["bundle_sha256"])
            if exists == "yes":
                verify = f"cd '{target}' && sha256sum -c SHA256SUMS >/dev/null 2>&1 && echo OK || echo FAIL"
                status = remote_run(client, verify, timeout=300).strip()
                if status != "OK":
                    raise RuntimeError(f"existing runtime {name} failed SHA256SUMS verification; refusing to touch it")
                if not need_upload:
                    print(f"[skip] runtime {name} already frozen and verified on server")
                else:
                    sftp.put(str(info["bundle_path"]), bundle_remote)
                    print(f"[keep] runtime {name} already frozen; bundle archive refreshed")
                remote_run(client, f"chmod 755 '{target}/scripts/run_one.sh'")
            else:
                sftp.put(str(info["bundle_path"]), bundle_remote)
                tmp = f"{root}/runtime/.unpack-{name}"
                cmd = (
                    f"set -e; rm -rf '{tmp}'; mkdir -p '{tmp}'; "
                    f"tar -xzf '{bundle_remote}' -C '{tmp}'; "
                    f"cd '{tmp}/{name}' && sha256sum -c SHA256SUMS >/dev/null; "
                    f"chmod 755 'scripts/run_one.sh'; "
                    f"mv '{tmp}/{name}' '{target}'; rmdir '{tmp}'"
                )
                remote_run(client, cmd, timeout=1200)
                # verify after placement as well
                verify = f"cd '{target}' && sha256sum -c SHA256SUMS >/dev/null 2>&1 && echo OK || echo FAIL"
                if remote_run(client, verify, timeout=300).strip() != "OK":
                    raise RuntimeError(f"runtime {name} failed verification after upload")
                print(f"[upload] runtime {name} frozen at {target}")
            if set_current:
                pointer = (info["stage_dir"] / "runtime_current.json")
                write_text_lf(pointer, json.dumps({
                    "protocol": PROTOCOL,
                    "runtime_name": name,
                    "runtime_dir": f"runtime/{name}",
                    "code_dir": f"runtime/{name}/Code",
                    "runtime_manifest": f"runtime/{name}/runtime_manifest.json",
                    "schedule_scripts": f"runtime/{name}/scripts",
                    "bundle": f"runtime_bundles/{name}.tar.gz",
                    "bundle_sha256": info["bundle_sha256"],
                    "runtime_manifest_sha256": info["runtime_manifest_sha256"],
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }, indent=2, ensure_ascii=False) + "\n")
                tmp_pointer = f"{root}/runtime_current.json.tmp"
                sftp.put(str(pointer), tmp_pointer)
                remote_run(client, f"mv '{tmp_pointer}' '{root}/runtime_current.json'")
                print(f"[current] {root}/runtime_current.json -> runtime/{name}")
        finally:
            sftp.close()
    finally:
        if own_client:
            try:
                client.close()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT, help="remote Run8 root")
    parser.add_argument("--stage-only", action="store_true",
                        help="only build the local staging directory and bundle")
    parser.add_argument("--no-set-current", action="store_true",
                        help="upload the runtime but do not update runtime_current.json")
    parser.add_argument("--staging-root", default=None,
                        help="local staging parent (default outputs/CASA-RepH/Run8/staging)")
    args = parser.parse_args()
    staging_root = Path(args.staging_root) if args.staging_root else (
        REPO_ROOT / "outputs" / "CASA-RepH" / "Run8" / "staging")
    staging_root.mkdir(parents=True, exist_ok=True)
    info = stage_runtime(staging_root)
    print(json.dumps({
        "runtime_name": info["name"],
        "stage_dir": str(info["stage_dir"]),
        "bundle_path": str(info["bundle_path"]),
        "bundle_sha256": info["bundle_sha256"],
        "file_count": info["file_count"],
        "runtime_manifest_sha256": info["runtime_manifest_sha256"],
    }, indent=2, ensure_ascii=False))
    if args.stage_only:
        return 0
    publish(info, args.root, set_current=not args.no_set_current)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
