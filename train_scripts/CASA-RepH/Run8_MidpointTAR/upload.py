"""Push the Run8 runtime (Code) and the scheduler files to the server."""
import json
import subprocess
import sys
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[3]
SFTP = json.loads((ROOT / '.vscode' / 'sftp.json').read_text(encoding='utf-8'))
DEST = '/home/yqwang/outputs/CASA-CD/CASA-RepH/Run8'
HERE = Path(__file__).resolve().parent
CODE = ROOT / 'models_RepH' / 'Code'
TARBALL = ROOT / '.tmp' / 'v8-midtar.tar.gz'


def main():
    TARBALL.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['tar', '--exclude=__pycache__', '--exclude=*.pyc',
                    '-czf', str(TARBALL), '-C', str(CODE), '.'], check=True)
    print('tarball', TARBALL.stat().st_size)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SFTP['host'], port=SFTP.get('port', 22), username=SFTP['username'],
                   password=SFTP['password'], timeout=30)
    ssh = client.exec_command
    ssh(f'mkdir -p {DEST}/runtime/v8-midtar/Code {DEST}/scales {DEST}/logs {DEST}/checkpoints')[1].read()
    sftp = client.open_sftp()
    sftp.put(str(TARBALL), f'{DEST}/runtime/v8-midtar.tar.gz')
    for name in ('pipeline.py', 'run_one.sh', 'jobs_P1.json', 'jobs_P2.json'):
        sftp.put(str(HERE / name), f'{DEST}/{name}')
    sftp.chmod(f'{DEST}/run_one.sh', 0o755)
    sftp.close()
    cmd = (f'cd {DEST}/runtime && rm -rf v8-midtar/Code && mkdir -p v8-midtar/Code && '
           f'tar -xzf v8-midtar.tar.gz -C v8-midtar/Code && ls v8-midtar/Code | head')
    out = ssh(cmd)[1].read().decode(errors='replace')
    print(out)
    client.close()


if __name__ == '__main__':
    main()
