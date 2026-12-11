"""Run all R0 checks and print a compact summary."""
import subprocess, sys, pathlib
here = pathlib.Path(__file__).resolve().parent
names = ['verify_geometry.py', 'verify_init.py', 'verify_grad.py', 'verify_deploy.py']
failed = []
for n in names:
    print(f'--- {n} ---')
    r = subprocess.run([sys.executable, str(here / n)], capture_output=True, text=True, cwd=str(here.parent))
    print(r.stdout.strip())
    if r.returncode != 0:
        failed.append(n)
print('=== R0 ===' , 'ALL PASS' if not failed else f'FAILED: {failed}')
