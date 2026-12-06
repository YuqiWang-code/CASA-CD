"""Schedule the Run1 CASA-TAR-Ablation matrix on the authorized GPUs."""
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
from config import (GPUS, HEADROOM, PROTOCOL, ROOT, SLOTS, experiments, reservation_mib)

HERE = Path(__file__).resolve().parent
# SYSU first, then LEVIR, and the four arms inside each library.
DATASET_ORDER = tuple(C.DATASETS)
ARM_ORDER = tuple(C.ARM_ORDER)
# Measured wall-clock per job, used only for the dry-run forecast.
FORECAST_HOURS = {f"{arm}/{dataset}": hours
                   for (arm, dataset), hours in C.FORECAST_HOURS.items()}


STARTUP_GRACE = 240.0
WARMUP_FRACTION = 0.8


def free_memory(gpu):
    return int(subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free',
                                        '--format=csv,noheader,nounits'], text=True).strip())


def process_memory(pid):
    """Resident GPU memory of one PID; 0 while the process has not allocated yet."""
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                                      '--format=csv,noheader,nounits'], text=True)
    for line in output.splitlines():
        pid_text, memory_text = [part.strip() for part in line.split(',')]
        if pid_text.isdigit() and int(pid_text) == pid:
            return int(memory_text)
    return 0


def warming(active):
    """Reserve memory for jobs whose CUDA allocations are not visible yet.

    A freshly launched process passes the free-memory test before PyTorch has
    allocated anything, so a second launch on the same card can overcommit and
    both jobs die with CUDA OOM. Until a job shows up in nvidia-smi with most of
    its reservation, count that reservation against the card.
    """
    total = 0
    now = time.time()
    for item in active.values():
        if now - item['started'] >= STARTUP_GRACE:
            continue
        if process_memory(item['process'].pid) < WARMUP_FRACTION * item['reserved']:
            total += item['reserved']
    return total


def job_key(job):
    return '/'.join(job)


def forecast(jobs):
    """Two slots, priority-first packing; returns per-job start/finish offsets."""
    slots = [0.0] * SLOTS
    plan = []
    for job in sorted(jobs, key=lambda item: (DATASET_ORDER.index(item[1])
                                              if item[1] in DATASET_ORDER else 9,
                                              ARM_ORDER.index(item[0])
                                              if item[0] in ARM_ORDER else 9)):
        index = min(range(SLOTS), key=lambda slot: slots[slot])
        start = slots[index]
        finish = start + FORECAST_HOURS.get(job_key(job), 3.0)
        slots[index] = finish
        plan.append((job_key(job), start, finish))
    return plan, max(slots)


def fit(pending, active, budget, gpu):
    """Pick the first pending job that fits *this* GPU's slots and memory.

    ``active`` is the per-GPU table (not the global one), so the slot limit holds
    per card even when TARAB_GPUS lists more than one GPU.
    """
    if not pending or len(active) >= SLOTS:
        return None
    available = min(budget - sum(item['reserved'] for item in active.values()),
                    free_memory(gpu) - HEADROOM - warming(active))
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
    return path.is_file() and bool(re.search(r'^=== TEST RESULTS ===\n.*?\n=== END TEST RESULTS ===$',
                                             path.read_text(encoding='utf-8'), re.M | re.S))


def pending_runs(previous):
    completed = [job for job in experiments() if complete(job)]
    pending = [job for job in experiments() if job not in completed]
    priority = {tuple(name.split('/')) for name in previous.get('stopped', [])}
    priority |= {tuple(job['run'].split('/')) for job in previous.get('failed', [])}
    def rank(job):
        # dataset first so SYSU finishes as one block, then the arm order
        dataset = DATASET_ORDER.index(job[1]) if job[1] in DATASET_ORDER else 9
        arm = ARM_ORDER.index(job[0]) if job[0] in ARM_ORDER else 9
        return (job not in priority, dataset, arm)

    pending.sort(key=rank)
    return pending, ['/'.join(job) for job in completed]


def verify_readiness(readiness):
    """Refuse stale or partial readiness; the frozen tree must still be the one tested."""
    import hashlib

    if readiness.get('protocol') != PROTOCOL:
        raise RuntimeError(f"readiness protocol {readiness.get('protocol')!r} is not {PROTOCOL!r}")
    if not readiness.get('passed'):
        raise RuntimeError('Run1 requires passing server preflight')
    if readiness.get('preflight_skipped'):
        raise RuntimeError('readiness.json came from a rehearsal with --skip-preflight; '
                           'refusing to schedule untested arms')
    expected = [job_key(job) for job in experiments()]
    if sorted(readiness.get('jobs', [])) != sorted(expected):
        raise RuntimeError(f"readiness lists {len(readiness.get('jobs', []))} jobs, "
                           f"the matrix has {len(expected)}")
    failed = [name for name, value in (readiness.get('checks') or {}).items() if not value]
    if failed:
        raise RuntimeError(f"readiness checks failed: {failed}")
    if len(readiness.get('preflight') or []) != len(expected):
        raise RuntimeError('readiness must carry one production preflight per job')
    files = readiness.get('runtime_files') or {}
    if not files:
        raise RuntimeError('readiness was not written against a fingerprinted runtime')
    models = C.RUNTIME / 'models'
    if not models.is_dir():
        raise RuntimeError(f'the staged runtime is missing at {models}')
    for relative, digest in files.items():
        path = models / relative
        if not path.is_file():
            raise RuntimeError(f'the staged runtime lost {relative}')
        actual = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        if actual != digest:
            raise RuntimeError(f'the staged runtime changed after the preflight: {relative}')
    if not C.train_script().is_file():
        raise RuntimeError(f'the staged train script is missing at {C.train_script()}')
    print(f'[QUEUE] readiness verified for {len(expected)} jobs, '
          f'{len(files)} frozen files unchanged')


def resume_flag(job):
    """Resume only when a checkpoint exists; a fresh job must not inherit one."""
    checkpoint = C.checkpoint_dir(*job) / 'last.pth'
    log = ROOT.joinpath(*job) / 'train_log.txt'
    if checkpoint.exists():
        return True
    if log.exists():
        raise RuntimeError(f'{job_key(job)} has a log but no checkpoint; inspect it before retrying')
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='continue existing Run1 artifacts')
    parser.add_argument('--dry-run', action='store_true',
                        help='print the matrix, forecast and per-job commands, then exit')
    args = parser.parse_args()

    plan, makespan = forecast(experiments())
    if args.dry_run:
        print(f'[DRY-RUN] protocol={PROTOCOL} gpus={GPUS} slots={SLOTS} headroom={HEADROOM} MiB')
        for name, start, finish in plan:
            arm, dataset = name.split('/')
            free = free_memory(GPUS[0]) if not args.dry_run else -1
            print(f'  {name:28s} start=+{start:4.1f}h finish=+{finish:4.1f}h '
                  f'reserved={reservation_mib(arm)} MiB')
        print(f'[DRY-RUN] makespan={makespan:.1f}h; run_one command for one TAR arm:')
        print('  ' + ' '.join([sys.executable, str(HERE / 'run_one.py'), 'TARAB_FULL', 'SYSU-CD-256',
                               '--gpu', str(GPUS[0])]))
        return

    import fcntl  # POSIX only; imported here so --dry-run works on any host

    status_file = ROOT / 'pipeline_status.json'
    with (ROOT / 'pipeline.pid').open('a+') as pidfile:
        fcntl.flock(pidfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = json.loads(status_file.read_text()) if status_file.exists() else {}
        if previous and not args.resume:
            raise RuntimeError('existing Run1 queue; use --resume to continue it')
        for pid in previous.get('active', {}):
            try:
                cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
            except FileNotFoundError:
                continue
            if b'run_one.py' in cmd and b'CASA-TAR-Ablation' in cmd:
                raise RuntimeError(f'existing Run1 child: PID {pid}')
        readiness = json.loads((ROOT / 'readiness.json').read_text())
        verify_readiness(readiness)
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
                active={str(pid): job_key(item['job']) for gpu in GPUS for pid, item in per_gpu[gpu].items()},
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
                for gpu in GPUS:
                    job = fit(pending, per_gpu[gpu], budgets[gpu], gpu)
                    if job is None:
                        continue
                    pending.remove(job)
                    arm, dataset = job
                    command = [sys.executable, str(HERE / 'run_one.py'), arm, dataset, '--gpu', str(gpu)]
                    # Resume only jobs that already own a checkpoint; a fresh job must
                    # not be started with --resume (run_one refuses both wrong ways).
                    if resume_flag(job):
                        command.append('--resume')
                    process = subprocess.Popen(command, start_new_session=True)
                    reserved = reservation_mib(arm)
                    per_gpu[gpu][process.pid] = dict(job=job, process=process, reserved=reserved,
                                                     started=time.time())
                    folder = ROOT.joinpath(*job)
                    folder.mkdir(parents=True, exist_ok=True)
                    write_json(folder / 'placement.json', dict(
                        pid=process.pid, physical_gpu=gpu, logical_gpu=0,
                        reserved_mib=reserved, started=time.strftime('%F %T')))
                    print(f'[START] {job_key(job)} gpu={gpu} reserved={reserved} MiB', flush=True)
                    save('running')
                time.sleep(3)
        except BaseException as error:
            stopped.extend(job_key(item['job']) for gpu in GPUS for item in per_gpu[gpu].values())
            stop({pid: item for gpu in GPUS for item in per_gpu[gpu].items()})
            for gpu in GPUS:
                per_gpu[gpu].clear()
            save('stopped' if isinstance(error, KeyboardInterrupt) else 'failed')
            raise
        save('failed' if failed else 'complete')
        print(f'[QUEUE-END] {len(completed)} complete, {len(failed)} failed', flush=True)


if __name__ == '__main__':
    main()
