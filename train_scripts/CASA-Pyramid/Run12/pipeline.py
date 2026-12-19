"""Schedule the Run12 matrix on physical GPU 1 using measured reservations."""
import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from config import DATASETS, GPU, HEADROOM, PROTOCOL, ROOT, VARIANTS, experiments

HERE = Path(__file__).resolve().parent


def free_memory():
    return int(subprocess.check_output(['nvidia-smi', '-i', str(GPU), '--query-gpu=memory.free',
                                        '--format=csv,noheader,nounits'], text=True).strip())


def fit(pending, active, budget, reservations):
    if len(active) >= 2 or not pending:
        return None
    available = min(budget - sum(x[2] for x in active.values()), free_memory() - HEADROOM)
    return next((n for n in pending if reservations[n.split('/')[0]] <= available), None)


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def stop(active):
    for process in active:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
    for process in active:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def complete(name):
    path = ROOT/name/'train_log.txt'
    return path.is_file() and bool(re.search(r'^=== TEST RESULTS ===\n.*?\n=== END TEST RESULTS ===$',
                                             path.read_text(encoding='utf-8'), re.M | re.S))


def pending_runs(previous):
    completed = [name for name in experiments() if complete(name)]
    pending = [name for name in experiments() if name not in completed]
    priority = set(previous.get('stopped', [])) | {job['run'] for job in previous.get('failed', [])}
    pending.sort(key=lambda name: name not in priority)
    return pending, completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='continue existing Run12 artifacts')
    args = parser.parse_args()
    status_file = ROOT / 'pipeline_status.json'
    with (ROOT / 'pipeline.pid').open('a+') as pidfile:
        fcntl.flock(pidfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = json.loads(status_file.read_text()) if status_file.exists() else {}
        if previous and not args.resume:
            raise RuntimeError('existing Run12 queue; use --resume to continue it')
        prior_children = dict(previous.get('active', {}))
        for name in experiments():
            placement = ROOT/name/'placement.json'
            if placement.is_file():
                prior_children[str(json.loads(placement.read_text())['pid'])] = name
        for pid, name in prior_children.items():
            try:
                cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
            except FileNotFoundError:
                continue
            if any(str(path).encode() in cmd for path in
                   (HERE/'run_one.py', ROOT/'runtime/models/train_CASA.py')):
                raise RuntimeError(f'existing Run12 child: {name} PID {pid}')
        readiness = json.loads((ROOT/'readiness.json').read_text())
        if readiness['protocol'] != PROTOCOL or not readiness['passed']:
            raise RuntimeError('Run12 requires passing server preflight')
        schedule = json.loads((ROOT/'scheduling.json').read_text())
        budget, reservations = schedule['gpu_budget_mib'][str(GPU)], schedule['variant_reserved_mib']
        pidfile.seek(0); pidfile.truncate(); pidfile.write(str(os.getpid())); pidfile.flush()
        pending, completed = pending_runs(previous)
        active, failed, stopped = {}, [], []

        def save(status):
            write_json(status_file, dict(status=status, protocol=PROTOCOL, completed=completed,
                       active={str(pid): job[0] for pid, job in active.items()},
                       active_gpus={str(pid): GPU for pid in active},
                       failed=failed, stopped=stopped, variants=list(VARIANTS), experiments=experiments(),
                       dataset_priority=DATASETS, gpu_budget_mib=schedule['gpu_budget_mib'],
                       variant_reserved_mib=reservations, updated=time.strftime('%F %T')))

        def interrupted(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupted)
        save('running')
        try:
            while pending or active:
                for pid, (name, process, _) in list(active.items()):
                    code = process.poll()
                    if code is None:
                        continue
                    active.pop(pid)
                    if not complete(name):
                        failed.append(dict(run=name, gpu=GPU, exit_code=code))
                        print(f'[FAILED] {name} exit={code}; continuing other arms', flush=True)
                    else:
                        completed.append(name)
                        print(f'[DONE] {name}', flush=True)
                    save('running')
                name = fit(pending, active, budget, reservations)
                if name is not None:
                    pending.remove(name)
                    variant, dataset = name.split('/')
                    command = [sys.executable, str(HERE/'run_one.py'), variant, dataset]
                    if args.resume:
                        command.append('--resume')
                    process = subprocess.Popen(command, start_new_session=True)
                    reserved = reservations[variant]
                    active[process.pid] = (name, process, reserved)
                    folder = ROOT / name
                    folder.mkdir(parents=True, exist_ok=True)
                    write_json(folder/'placement.json', dict(pid=process.pid, physical_gpu=GPU, logical_gpu=0,
                               reserved_mib=reserved, started=time.strftime('%F %T')))
                    print(f'[START] {name} gpu={GPU} reserved={reserved} MiB', flush=True)
                    save('running')
                time.sleep(3)
        except BaseException as error:
            stopped.extend(job[0] for job in active.values())
            stop([job[1] for job in active.values()])
            active.clear()
            save('stopped' if isinstance(error, KeyboardInterrupt) else 'failed')
            raise
        save('failed' if failed else 'complete')
        print(f'[QUEUE-END] {len(completed)} complete, {len(failed)} failed', flush=True)


if __name__ == '__main__':
    main()
