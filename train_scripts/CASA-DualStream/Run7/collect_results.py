"""Download Run7 artifacts, compare the 8 jobs, and rebuild docs snapshots."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import config as C

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("CASA_REPO", str(HERE.parents[2])))
TAG = "CASA-DualStream"
RUN = "Run7"


def run(command):
    print("$", " ".join(str(item) for item in command), flush=True)
    subprocess.run([str(item) for item in command], check=True, cwd=REPO)


def _load_json(path, label):
    if not path.is_file():
        raise SystemExit(f"missing {label}: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"invalid {label} {path}: {error}")
    if not isinstance(data, dict):
        raise SystemExit(f"{label} is not a JSON object: {path}")
    return data


def _tar_members(archive):
    members = archive.getmembers()
    files = {}
    for member in members:
        name = member.name
        path = Path(name)
        if (not name or path.is_absolute() or ".." in path.parts
                or "\\" in name or not member.isfile()):
            raise SystemExit(f"unsafe source archive member: {name!r}")
        if name in files:
            raise SystemExit(f"duplicate source archive member: {name!r}")
        files[name] = member
    return files


def validate_source_archive(local_root):
    """Verify the remote source snapshot against the frozen runtime manifest."""
    archive_path = local_root / "source_code.tar.gz"
    if not archive_path.is_file() or archive_path.stat().st_size == 0:
        raise SystemExit(f"missing remote source archive: {archive_path}")
    source_manifest = _load_json(
        local_root / "source_manifest.json", "source_manifest.json")
    runtime_manifest = _load_json(
        local_root / "runtime_manifest.json", "runtime_manifest.json")
    if (source_manifest.get("protocol") != C.PROTOCOL
            or runtime_manifest.get("protocol") != C.PROTOCOL):
        raise SystemExit("source/runtime manifest protocol mismatch")
    if source_manifest.get("source_archive") != "source_code.tar.gz":
        raise SystemExit("source manifest does not name source_code.tar.gz")
    if source_manifest.get("runtime_manifest") != "runtime_manifest.json":
        raise SystemExit("source manifest runtime_manifest mismatch")
    expected = runtime_manifest.get("files")
    if not isinstance(expected, dict) or not expected:
        raise SystemExit("runtime_manifest.json has no source files map")
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            members = _tar_members(archive)
            if set(members) != set(expected):
                missing = sorted(set(expected) - set(members))[:5]
                extra = sorted(set(members) - set(expected))[:5]
                raise SystemExit(
                    f"source archive/manifest file set mismatch: missing={missing} "
                    f"extra={extra}")
            for name, member in members.items():
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise SystemExit(f"cannot read source archive member {name}")
                digest = hashlib.sha256(extracted.read()).hexdigest()
                if digest != expected[name]:
                    raise SystemExit(
                        f"source archive member differs from frozen runtime manifest: {name}")
    except (OSError, tarfile.TarError) as error:
        raise SystemExit(f"invalid remote source archive {archive_path}: {error}")
    return archive_path


def fetch_remote_source(local_root):
    """Download and validate the remote frozen source archive before Excel."""
    remote_source = f"{C.DEFAULT_ROOT.as_posix()}/source_code.tar.gz"
    sys.path.insert(0, str(REPO / ".codex"))
    from ssh import _conn

    with _conn() as client:
        stdin, stdout, stderr = client.exec_command(
            f"test -f '{remote_source}'")
        code = stdout.channel.recv_exit_status()
        if code:
            raise SystemExit(
                f"remote frozen source archive is unavailable: {remote_source}")
        target = local_root / "source_code.tar.gz.tmp"
        with client.open_sftp() as sftp:
            sftp.get(remote_source, str(target))
        target.replace(local_root / "source_code.tar.gz")
    return validate_source_archive(local_root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-excel", action="store_true")
    parser.add_argument("--skip-snapshot", action="store_true")
    args = parser.parse_args()
    local_root = REPO / "outputs" / TAG / RUN
    local_root.mkdir(parents=True, exist_ok=True)
    if not args.skip_download:
        run([sys.executable, "tools/download_training_results.py", "--tag", TAG, "--run", RUN])
    source_archive = fetch_remote_source(local_root)
    run([sys.executable, str(HERE / "compare.py"), "--root", str(local_root)])
    comparison = json.loads(
        (local_root / "comparison.json").read_text(encoding="utf-8"))
    if not comparison.get("complete") or comparison.get("issues"):
        raise SystemExit(
            "Run7 comparison is incomplete or has artifact issues; "
            "refusing to generate Excel/TXT deliverables")
    if not args.skip_excel:
        run([sys.executable, "tools/extract_metrics_to_excel.py"])
    if not args.skip_snapshot:
        snapshot = REPO / "docs" / "temporary" / TAG / RUN / f"models_and_metrics_{TAG}_{RUN}.txt"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        source_tree = local_root / "source_snapshot"
        if source_tree.exists():
            if source_tree.resolve().parent != local_root.resolve():
                raise SystemExit(f"refusing to remove unexpected path: {source_tree}")
            shutil.rmtree(source_tree)
        source_tree.mkdir(parents=True)
        with tarfile.open(source_archive, "r:gz") as archive:
            _tar_members(archive)
            archive.extractall(source_tree)
        models_dir = source_tree / "models"
        if not models_dir.is_dir():
            raise SystemExit(
                f"source archive has no models/ tree: {source_archive}")
        relative_models = os.path.relpath(models_dir, REPO).replace("\\", "/")
        run([sys.executable, "tools/models_to_txt.py", "--tag", TAG, "--run", RUN,
             "--models-dir", relative_models,
             "--out", str(snapshot)])
    print(f"[COLLECTED] {local_root}")


if __name__ == "__main__":
    main()
