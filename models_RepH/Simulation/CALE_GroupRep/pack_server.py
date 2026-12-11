"""Pack CALE core modules + a task script into one self-contained server file.

Usage: python pack_server.py <script.py> [output.py]

The task scripts import `from core import geometry as G` / `metrics as M`.
When bundled, both module bodies are inlined at module level and the script's
core imports are replaced with `G = globals()` / `M = globals()`.
Keep name clashes between core files absent (checked by tests/local import).
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def strip_future(src: str) -> str:
    return re.sub(r'^from __future__ import annotations\n', '', src, flags=re.M)


def main():
    script = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parents[1] / 'outputs' / 'remote_cmds' / ('bundle_' + script.name)
    geom = strip_future((HERE / 'core' / 'geometry.py').read_text(encoding='utf-8'))
    met = strip_future((HERE / 'core' / 'metrics.py').read_text(encoding='utf-8'))
    body = strip_future(script.read_text(encoding='utf-8'))
    body = re.sub(r'^from core import geometry as G.*$', 'import types\nG = types.SimpleNamespace(**globals())', body, flags=re.M)
    body = re.sub(r'^from core import metrics as M.*$', 'import types\nM = types.SimpleNamespace(**globals())', body, flags=re.M)
    header = ('from __future__ import annotations\n\n'
              'import torch  # noqa: F401\nimport numpy as np  # noqa: F401\n\n'
              '# ---- core/geometry.py ----\n')
    bundle = header + geom + '\n# ---- core/metrics.py ----\n' + met + '\n# ---- task ----\n' + body
    out.write_text(bundle, encoding='utf-8')
    print('wrote', out, len(bundle), 'chars')


if __name__ == '__main__':
    main()
