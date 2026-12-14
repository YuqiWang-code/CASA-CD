"""Push the Run6 scheduler files to the server."""
import json
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[3]
SFTP = json.loads((ROOT / '.vscode' / 'sftp.json').read_text(encoding='utf-8'))
DEST = '/home/yqwang/outputs/CASA-CD/CASA-RepH/Run6'
HERE = Path(__file__).resolve().parent

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(SFTP['host'], port=SFTP.get('port', 22), username=SFTP['username'],
               password=SFTP['password'], timeout=30)
sftp = client.open_sftp()
for name in ('pipeline.py', 'run_one.sh', 'jobs_P1.json'):
    sftp.put(str(HERE / name), f'{DEST}/{name}')
sftp.chmod(f'{DEST}/run_one.sh', 0o755)
sftp.close()
client.close()
print('uploaded Run6 scheduler files')
