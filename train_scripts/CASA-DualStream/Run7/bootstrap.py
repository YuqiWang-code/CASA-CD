"""Stage the Run7 runtime (clean DualStream models tree) and record fingerprints."""
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / '.codex'))
from ssh import _conn

from config import (ARMS, CHECKPOINTS, DATASETS, DEFAULT_ROOT, GPUS, JOBS,
                    PROTOCOL, SELECTION, SEED)

REMOTE_ROOT = DEFAULT_ROOT
RUNTIME = REMOTE_ROOT / 'runtime'

SCRIPTS = HERE
SCRIPT_SUFFIXES = {'.py', '.md', '.txt', '.sh'}
MODEL_SUFFIXES = {'.py', '.md', '.txt'}


def payload():
    tree = REPO / 'models'
    for path in sorted(tree.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix in MODEL_SUFFIXES:
            yield path, f'models/{path.relative_to(tree).as_posix()}'
    for path in sorted(SCRIPTS.iterdir()):
        if path.is_file() and path.suffix in SCRIPT_SUFFIXES:
            yield path, f'train_scripts/CASA-DualStream/Run7/{path.name}'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remote_path(path):
    return path.as_posix()


def add(tar, source, name):
    info = tar.gettarinfo(str(source), arcname=name)
    data = source.read_bytes()
    if source.suffix == '.sh':
        # local files may be CRLF; bash rejects the trailing \r
        data = data.replace(b'\r\n', b'\n')
    if len(data) != info.size:
        info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def run(client, command):
    stdin, stdout, stderr = client.exec_command(command)
    out, err = stdout.read().decode(), stderr.read().decode()
    code = stdout.channel.recv_exit_status()
    if out.strip():
        print(out.strip())
    if code:
        raise RuntimeError(f'remote command failed ({code}): {command}\n{err}')


def main():
    staging = REPO / 'outputs/CASA-DualStream/Run7'
    staging.mkdir(parents=True, exist_ok=True)
    source = staging / 'source_code.tar.gz'
    entries = list(payload())
    commit = subprocess.check_output(
        ['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO, text=True).strip()

    with _conn() as client:
        remote_root = remote_path(REMOTE_ROOT)
        remote_runtime = remote_path(RUNTIME)
        remote_checkpoints = remote_path(CHECKPOINTS)
        # Refuse before touching local staging if the remote runtime is frozen.
        run(client, f'test ! -f {remote_root}/readiness.json')

        # Only after confirming the remote is still unfrozen do we overwrite
        # the local source archive and manifests.
        with tarfile.open(source, 'w:gz') as tar:
            for path, name in entries:
                add(tar, path, name)
        manifest = dict(
            protocol=PROTOCOL, base_commit=commit, source_archive='source_code.tar.gz',
            runtime=str(RUNTIME), authorized_physical_gpus=list(GPUS),
            datasets=list(DATASETS), arms=list(ARMS), jobs=['/'.join(job) for job in JOBS],
            selection_split=SELECTION, seed=SEED,
            test_primary_threshold=0.5,
            initialized_from='fresh MobileNetV2 pretrained weights',
            runtime_manifest='runtime_manifest.json', experiments=len(JOBS),
        )
        (staging / 'source_manifest.json').write_text(json.dumps(manifest, indent=2))
        fingerprint = {name: digest(path) for path, name in entries}
        (staging / 'runtime_manifest.json').write_text(json.dumps(dict(
            protocol=PROTOCOL, base_commit=commit, files=fingerprint,
            count=len(fingerprint)), indent=2))

        bundle = staging / 'runtime_bundle.tar.gz'
        with tarfile.open(bundle, 'w:gz') as tar:
            for path, name in entries:
                add(tar, path, f'runtime/{name}')
            add(tar, source, 'source_code.tar.gz')
            add(tar, staging / 'source_manifest.json', 'source_manifest.json')
            add(tar, staging / 'runtime_manifest.json', 'runtime_manifest.json')

        run(client, f'mkdir -p {remote_root} {remote_runtime} {remote_checkpoints}')
        with client.open_sftp() as sftp:
            sftp.put(str(bundle), f'{remote_root}/runtime_bundle.tar.gz')
        run(client, f'tar -xzf {remote_root}/runtime_bundle.tar.gz -C {remote_root} '
                    f'&& rm {remote_root}/runtime_bundle.tar.gz')
        run(client, f'cd {remote_runtime}/train_scripts/CASA-DualStream/Run7 && '
                    f'bash -lc "source environment.sh && python environment_probe.py"')
        run(client, f'cd {remote_runtime}/train_scripts/CASA-DualStream/Run7 && '
                    f'bash -lc "source environment.sh && python -c \'import config;'
                    f'print(len(config.experiments()), config.GPUS, config.ARM_ORDER)\'"')
    print(f'[STAGED] {RUNTIME} from {commit}; bundle {bundle.stat().st_size} bytes; '
          f'{len(fingerprint)} files fingerprinted')


if __name__ == '__main__':
    main()
