"""Schedule the eight Run4 jobs on the authorized GPU (ALL first)."""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import config as C
from config import GPUS, HEADROOM, PROTOCOL, ROOT, SLOTS, experiments, reservation_mib

HERE = Path(__file__).resolve().parent
DATASET_ORDER = tuple(C.DATASETS)
ARM_ORDER = tuple(C.ARM_ORDER)
FORECAST_HOURS = {f"{arm}/{dataset}": hours
                  for (arm, dataset), hours in C.FORECAST_HOURS.items()}


def free_memory(gpu):
    return int(subprocess.check_output(
        ['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free',
         '--format=csv,noheader,nounits'], text=True).strip())


def job_key(job):
    return '/'.join(job)


def forecast(jobs):
    slots = [0.0] * SLOTS
    plan = []
    for job in sorted(jobs, key=lambda item: (
            ARM_ORDER.index(item[0]) if item[0] in ARM_ORDER else 9,
            DATASET_ORDER.index(item[1]) if item[1] in DATASET_ORDER else 9)):
        index = min(range(SLOTS), key=lambda slot: slots[slot])
        start = slots[index]
        finish = start + FORECAST_HOURS.get(job_key(job), 3.0)
        slots[index] = finish
        plan.append((job_key(job), start, finish))
    return plan, max(slots)


def valid_calibration_decision(dataset):
    """Return whether ALL left a valid val calibration decision for WO_MCCD."""
    path = ROOT / 'ALL' / dataset / 'calibration_decision.json'
    if not path.is_file():
        return False
    try:
        decision = json.loads(path.read_text(encoding='utf-8'))
        if decision.get('protocol') != PROTOCOL:
            return False
        if decision.get('dataset_name') != dataset or decision.get('arm') != 'ALL':
            return False
        if decision.get('split') != 'val':
            return False
        strictly_better = decision.get('strictly_better')
        if not isinstance(strictly_better, bool):
            return False
        scale = float(decision['external_scale'])
        if abs(float(decision['coefficient_primary']) - 1.0) > 1e-9:
            return False
        if abs(float(decision['coefficient_candidate']) - 0.75) > 1e-9:
            return False
        primary_f1 = float(decision['primary_val_f1'])
        candidate_f1 = float(decision['candidate_val_f1'])
        if not (float('-inf') < primary_f1 < float('inf')):
            return False
        if not (float('-inf') < candidate_f1 < float('inf')):
            return False
        return (strictly_better == (candidate_f1 > primary_f1)
                and ((abs(scale - 0.75) <= 1e-9 and strictly_better)
                     or (abs(scale - 1.0) <= 1e-9 and not strictly_better)))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def command_is_run4_child(cmd):
    return (str(ROOT).encode() in cmd
            and (b'run_one.py' in cmd or b'train_CASA.py' in cmd))


def active_run4_children():
    """Find surviving Run4 train workers even after run_one exec()s train_CASA."""
    proc = Path('/proc')
    if not proc.is_dir():
        return []
    found = []
    own = os.getpid()
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == own:
            continue
        try:
            cmd = (entry / 'cmdline').read_bytes()
        except OSError:
            continue
        if command_is_run4_child(cmd):
            found.append(pid)
    return sorted(found)


def fit(pending, active, budget, gpu, reservations, can_start=None):
    if not pending or len(active) >= SLOTS:
        return None
    if can_start is None:
        can_start = lambda job: True
    available = min(budget - sum(item['reserved'] for item in active.values()),
                    free_memory(gpu) - HEADROOM)
    for job in pending:
        if not can_start(job):
            continue
        if reservations.get(job[0], reservation_mib(job[0])) <= available:
            return job
    return None


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def stop(active):
    for job in active.values():
        if job['process'].poll() is None:
            os.killpg(job['process'].pid, signal.SIGTERM)
    for job in active.values():
        try:
            job['process'].wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(job['process'].pid, signal.SIGKILL)
            job['process'].wait()


def complete(job):
    path = ROOT.joinpath(*job) / 'train_log.txt'
    return path.is_file() and bool(re.search(
        r'^=== TEST RESULTS ===\n.*?\n=== END TEST RESULTS ===$',
        path.read_text(encoding='utf-8'), re.M | re.S))


def pending_runs(previous):
    completed = [job for job in experiments() if complete(job)]
    pending = [job for job in experiments() if job not in completed]
    priority = {tuple(name.split('/')) for name in previous.get('stopped', [])}
    priority |= {tuple(job['run'].split('/')) for job in previous.get('failed', [])}

    def rank(job):
        arm = ARM_ORDER.index(job[0]) if job[0] in ARM_ORDER else 9
        dataset = DATASET_ORDER.index(job[1]) if job[1] in DATASET_ORDER else 9
        return (job not in priority, arm, dataset)

    pending.sort(key=rank)
    return pending, ['/'.join(job) for job in completed]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='continue existing Run4 artifacts')
    parser.add_argument('--dry-run', action='store_true',
                        help='print the matrix, forecast and commands, then exit')
    args = parser.parse_args()

    plan, makespan = forecast(experiments())
    if args.dry_run:
        print(f'[DRY-RUN] protocol={PROTOCOL} gpus={GPUS} slots={SLOTS} headroom={HEADROOM} MiB')
        for name, start, finish in plan:
            arm, dataset = name.split('/')
            print(f'  {name:28s} start=+{start:4.1f}h finish=+{finish:4.1f}h '
                  f'reserved={reservation_mib(arm)} MiB')
        print(f'[DRY-RUN] makespan={makespan:.1f}h; example run_one command:')
        print('  ' + ' '.join([sys.executable, str(HERE / 'run_one.py'), 'ALL', 'LEVIR-CD-256',
                               '--gpu', str(GPUS[0])]))
        return

    import fcntl

    status_file = ROOT / 'pipeline_status.json'
    with (ROOT / 'pipeline.pid').open('a+') as pidfile:
        fcntl.flock(pidfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = json.loads(status_file.read_text()) if status_file.exists() else {}
        if previous and not args.resume:
            raise RuntimeError('existing Run4 queue; use --resume to continue it')
        children = active_run4_children()
        if children:
            raise RuntimeError(
                'existing Run4 child: PID ' + ', '.join(map(str, children)))
        readiness = json.loads((ROOT / 'readiness.json').read_text())
        if readiness['protocol'] != PROTOCOL or not readiness['passed']:
            raise RuntimeError('Run4 requires passing server preflight')
        schedule = json.loads((ROOT / 'scheduling.json').read_text())
        budgets = {gpu: schedule['gpu_budget_mib'][str(gpu)] for gpu in GPUS}
        reservations = schedule['variant_reserved_mib']
        pidfile.seek(0)
        pidfile.truncate()
        pidfile.write(str(os.getpid()))
        pidfile.flush()
        pending, completed = pending_runs(previous)
        per_gpu = {gpu: {} for gpu in GPUS}
        failed, stopped = [], []

        def can_start(job):
            if job[0] != 'WO_MCCD':
                return True
            return (f'ALL/{job[1]}' in completed
                    and valid_calibration_decision(job[1]))

        def all_inflight(job):
            target = ('ALL', job[1])
            return (target in pending or any(
                item['job'] == target
                for gpu in GPUS for item in per_gpu[gpu].values()))

        def save(status):
            write_json(status_file, dict(
                status=status, protocol=PROTOCOL, completed=completed,
                active={str(pid): job_key(item['job'])
                        for gpu in GPUS for pid, item in per_gpu[gpu].items()},
                active_gpus={str(pid): gpu for gpu in GPUS for pid in per_gpu[gpu]},
                failed=failed, stopped=stopped,
                experiments=[job_key(job) for job in experiments()],
                gpu_budget_mib=schedule['gpu_budget_mib'],
                variant_reserved_mib=reservations, slots_per_gpu=SLOTS,
                updated=time.strftime('%F %T')))

        def interrupted(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupted)
        save('running')
        try:
            while pending or any(per_gpu.values()):
                for gpu in GPUS:
                    for pid, item in list(per_gpu[gpu].items()):
                        code = item['process'].poll()
                        if code is None:
                            continue
                        del per_gpu[gpu][pid]
                        name = job_key(item['job'])
                        if not complete(item['job']):
                            failed.append(dict(run=name, gpu=gpu, exit_code=code))
                            print(f'[FAILED] {name} gpu={gpu} exit={code}; continuing', flush=True)
                        else:
                            completed.append(name)
                            print(f'[DONE] {name} gpu={gpu}', flush=True)
                        save('running')
                for job in list(pending):
                    if can_start(job) or all_inflight(job):
                        continue
                    pending.remove(job)
                    reason = (
                        'ALL calibration_decision.json missing or invalid'
                        if f'ALL/{job[1]}' in completed
                        else 'ALL dependency failed or incomplete')
                    failed.append(dict(
                        run=job_key(job), gpu=None, exit_code=None,
                        reason=reason))
                    print(f'[BLOCKED] {job_key(job)}: {reason}', flush=True)
                    save('running')
                for gpu in GPUS:
                    job = fit(pending, per_gpu[gpu], budgets[gpu], gpu,
                              reservations, can_start=can_start)
                    if job is None:
                        continue
                    pending.remove(job)
                    arm, dataset = job
                    command = [sys.executable, str(HERE / 'run_one.py'), arm, dataset,
                               '--gpu', str(gpu)]
                    checkpoint = C.checkpoint_dir(arm, dataset) / "last.pth"
                    if args.resume and checkpoint.is_file():
                        command.append('--resume')
                    process = subprocess.Popen(command, start_new_session=True)
                    reserved = reservations.get(arm, reservation_mib(arm))
                    per_gpu[gpu][process.pid] = dict(job=job, process=process, reserved=reserved)
                    folder = ROOT.joinpath(*job)
                    folder.mkdir(parents=True, exist_ok=True)
                    write_json(folder / 'placement.json', dict(
                        pid=process.pid, physical_gpu=gpu, logical_gpu=0,
                        reserved_mib=reserved, started=time.strftime('%F %T')))
                    print(f'[START] {job_key(job)} gpu={gpu} reserved={reserved} MiB', flush=True)
                    save('running')
                time.sleep(3)
        except BaseException as error:
            stopped.extend(job_key(item['job']) for gpu in GPUS
                           for item in per_gpu[gpu].values())
            stop({pid: item for gpu in GPUS for pid, item in per_gpu[gpu].items()})
            for gpu in GPUS:
                per_gpu[gpu].clear()
            save('stopped' if isinstance(error, KeyboardInterrupt) else 'failed')
            raise
        save('failed' if failed else 'complete')
        print(f'[QUEUE-END] {len(completed)} complete, {len(failed)} failed', flush=True)


if __name__ == '__main__':
    main()
