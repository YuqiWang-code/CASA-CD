"""Upload models_RepH/Code to the server runtime and install the launcher."""
import argparse
import json
import os
import posixpath
import sys
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[3]
SFTP = json.loads((ROOT / '.vscode' / 'sftp.json').read_text(encoding='utf-8'))
LOCAL = ROOT / 'models_RepH' / 'Code'
REMOTE = '/home/yqwang/outputs/CASA-CD/CASA-RepH/Run2/runtime/Code'
SKIP_DIRS = {'__pycache__', '.pytest_cache'}
SKIP_SUFFIX = ('.pyc', '.pyo')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--remote', default=REMOTE)
    args = ap.parse_args()
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SFTP['host'], port=SFTP.get('port', 22),
                   username=SFTP['username'], password=SFTP['password'], timeout=30)
    sftp = client.open_sftp()

    def makedirs(path):
        parts = path.strip('/').split('/')
        cur = ''
        for part in parts:
            cur += '/' + part
            try:
                sftp.stat(cur)
            except IOError:
                sftp.mkdir(cur)

    n = 0
    for base, dirs, files in os.walk(LOCAL):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        rel = Path(base).relative_to(LOCAL)
        rdir = posixpath.join(args.remote, rel.as_posix()) if rel.as_posix() != '.' else args.remote
        makedirs(rdir)
        for f in files:
            if f.endswith(SKIP_SUFFIX):
                continue
            sftp.put(str(Path(base) / f), posixpath.join(rdir, f))
            n += 1
    sftp.close()
    client.close()
    return n


if __name__ == '__main__':
    print('uploaded', main())
