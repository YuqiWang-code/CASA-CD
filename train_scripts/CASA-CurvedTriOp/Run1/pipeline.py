"""Schedule the eight CASA-CurvedTriOp Run1 jobs on the single authorized GPU.

Two slots run concurrently on physical GPU 1.  The two ALL jobs (SYSU, LEVIR)
are the only jobs dispatched in phase 1; no ablation job starts until both ALL
jobs have complete TEST RESULTS blocks.  The barrier also holds on resume.
"""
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
from config import (GPUS, HEADROOM, PROTOCOL, ROOT, SLOTS, experiments,
                    reservation_mib)

HERE = Path(__file__).resolve().parent
DATASET_ORDER = tuple(C.DATASETS)
ARM_ORDER = tuple(C.ARM_ORDER)
FIRST_ARM = C.FIRST_ARM
FORECAST_HOURS = {f"{arm}/{dataset}": hours
                  for (arm, dataset), hours in C.FORECAST_HOURS.items()}


def free_memory(gpu):
    return int(subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free',
                                        '--format=csv,noheader,nounits'], text=True).strip())


def job_key(job):
    return '/'.join(job)


def job_order(job):
    return (ARM_ORDER.index(job[0]) if job[0] in ARM_ORDER else 9,
            DATASET_ORDER.index(job[1]) if job[1] in DATASET_ORDER else 9)


def forecast(jobs):
    """Two-slot forecast with the ALL-phase barrier (phase 2 starts after both ALL jobs)."""
    plan = []
    clock = 0.0
    ordered = sorted(jobs, key=job_order)
    groups = ([job for job in ordered if job[0] == FIRST_ARM],
              [job for job in ordered if job[0] != FIRST_ARM])
    for group in groups:
        slots = [clock] * SLOTS
        for job in group:
            index = min(range(SLOTS), key=lambda slot: slots[slot])
            start = slots[index]
            finish = start + FORECAST_HOURS.get(job_key(job), 3.0)
            slots[index] = finish
            plan.append((job_key(job), start, finish))
        clock = max(slots)
    return plan, clock


def fit(pending, active, budget, gpu):
    """Pick the first eligible pending job that fits this GPU's slots and memory."""
    if not pending or len(active) >= SLOTS:
        return None
    available = min(budget - sum(item['reserved'] for item in active.values()),
                    free_memory(gpu) - HEADROOM)
    for job in pending:
        if reservation_mib(job[0]) <= available:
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


def all_phase_complete():
    return all(complete(job) for job in experiments() if job[0] == FIRST_ARM)


def pending_runs(previous):
    completed = [job for job in experiments() if complete(job)]
    pending = [job for job in experiments() if job not in completed]
    priority = {tuple(name.split('/')) for name in previous.get('stopped', [])}
    priority |= {tuple(job['run'].split('/')) for job in previous.get('failed', [])}

    def rank(job):
        return (job not in priority, *job_order(job))

    pending.sort(key=rank)
    return pending, ['/'.join(job) for job in completed]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true',
                        help='continue existing CASA-CurvedTriOp Run1 artifacts')
    parser.add_argument('--dry-run', action='store_true',
                        help='print the matrix, forecast and per-job commands, then exit')
    args = parser.parse_args()

    plan, makespan = forecast(experiments())
    if args.dry_run:
        print(f'[DRY-RUN] protocol={PROTOCOL} gpus={GPUS} slots={SLOTS} headroom={HEADROOM} MiB')
        for name, start, finish in plan:
            arm, _ = name.split('/')
            print(f'  {name:28s} start=+{start:4.1f}h finish=+{finish:4.1f}h '
                  f'reserved={reservation_mib(arm)} MiB')
        print(f'[DRY-RUN] makespan={makespan:.1f}h; ALL barrier: phase 2 waits for both ALL jobs')
        print('  ' + ' '.join([sys.executable, str(HERE / 'run_one.py'), 'ALL',
                               'SYSU-CD-256', '--gpu', str(GPUS[0])]))
        return

    import fcntl

    status_file = ROOT / 'pipeline_status.json'
    with (ROOT / 'pipeline.pid').open('a+') as pidfile:
        fcntl.flock(pidfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = json.loads(status_file.read_text()) if status_file.exists() else {}
        if previous and not args.resume:
            raise RuntimeError('existing CASA-CurvedTriOp Run1 queue; use --resume to continue it')
        for pid in previous.get('active', {}):
            try:
                cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
            except FileNotFoundError:
                continue
            if (b'run_one.py' in cmd and b'CASA-CurvedTriOp' in cmd
                    and b'Run1' in cmd):
                raise RuntimeError(f'existing CASA-CurvedTriOp Run1 child: PID {pid}')
        readiness = json.loads((ROOT / 'readiness.json').read_text())
        if readiness['protocol'] != PROTOCOL or not readiness['passed']:
            raise RuntimeError('CASA-CurvedTriOp Run1 requires passing server preflight')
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

        def save(status):
            write_json(status_file, dict(
                status=status, protocol=PROTOCOL, completed=completed,
                active={str(pid): job_key(item['job']) for gpu in GPUS
                        for pid, item in per_gpu[gpu].items()},
                active_gpus={str(pid): gpu for gpu in GPUS for pid in per_gpu[gpu]},
                failed=failed, stopped=stopped,
                experiments=[job_key(job) for job in experiments()],
                gpu_budget_mib=schedule['gpu_budget_mib'],
                variant_reserved_mib=reservations, slots_per_gpu=SLOTS,
                all_first_barrier=True, updated=time.strftime('%F %T')))

        def interrupted(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupted)
        save('running')
        try:
            while pending or any(bool(per_gpu[gpu]) for gpu in GPUS):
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
                phase_done = all_phase_complete()
                eligible = [job for job in pending
                            if job[0] == FIRST_ARM or phase_done]
                active_any = any(bool(per_gpu[gpu]) for gpu in GPUS)
                if not eligible and not active_any and pending:
                    print('[BLOCKED] ALL phase incomplete; refusing to start ablation jobs',
                          flush=True)
                    save('failed')
                    return
                for gpu in GPUS:
                    job = fit(eligible, per_gpu[gpu], budgets[gpu], gpu)
                    if job is None:
                        continue
                    pending.remove(job)
                    arm, dataset = job
                    command = [sys.executable, str(HERE / 'run_one.py'), arm, dataset,
                               '--gpu', str(gpu)]
                    if args.resume:
                        command.append('--resume')
                    process = subprocess.Popen(command, start_new_session=True)
                    reserved = reservation_mib(arm)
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
