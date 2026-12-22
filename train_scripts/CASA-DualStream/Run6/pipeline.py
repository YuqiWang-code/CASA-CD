"""Schedule the ten Run6 jobs on the authorized physical GPU."""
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
    for job in jobs:
        index = min(range(SLOTS), key=lambda slot: slots[slot])
        start = slots[index]
        finish = start + FORECAST_HOURS.get(job_key(job), 3.0)
        slots[index] = finish
        plan.append((job_key(job), start, finish))
    return plan, max(slots)


def command_is_run6_child(cmd):
    return (str(ROOT).encode() in cmd
            and (b'run_one.py' in cmd or b'train_CASA.py' in cmd))


def active_run6_children():
    """Find surviving Run6 workers even after run_one exec()s train_CASA."""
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
        if command_is_run6_child(cmd):
            found.append(pid)
    return sorted(found)


def fit(pending, active, budget, gpu, reservations):
    if not pending or len(active) >= SLOTS:
        return None
    available = min(budget - sum(item['reserved'] for item in active.values()),
                    free_memory(gpu) - HEADROOM)
    for job in pending:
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
    if not path.is_file() or not re.search(
        r'^=== TEST RESULTS ===\n.*?\n=== END TEST RESULTS ===$',
        path.read_text(encoding='utf-8'), re.M | re.S):
        return False
    out = ROOT.joinpath(*job)
    result_path = out / 'result.json'
    if not result_path.is_file():
        return False
    try:
        result = json.loads(result_path.read_text(encoding='utf-8'))
    except ValueError:
        return False
    if (result.get('protocol') != PROTOCOL or result.get('arm') != job[0]
            or result.get('dataset_name') != job[1]
            or not isinstance(result.get('metrics'), dict)):
        return False
    return all((out / name).is_file() for name in (
        'deploy_check.json', 'evaluation_manifest.json', 'per_image_cm.npz'))


def pending_runs(previous):
    completed = [job for job in experiments() if complete(job)]
    pending = [job for job in experiments() if job not in completed]
    priority = {tuple(name.split('/')) for name in previous.get('stopped', [])}
    priority |= {tuple(job['run'].split('/')) for job in previous.get('failed', [])}

    order = {job: index for index, job in enumerate(experiments())}

    def rank(job):
        return (job not in priority, order.get(job, 99))

    pending.sort(key=rank)
    return pending, ['/'.join(job) for job in completed]


def validate_readiness(readiness):
    """Refuse CPU/synthetic or partial preflight records before scheduling."""
    if readiness.get('protocol') != PROTOCOL or not readiness.get('passed'):
        raise RuntimeError('Run6 requires passing server preflight')
    if readiness.get('real_data_checked') is not True:
        raise RuntimeError(
            'Run6 requires server preflight on both real datasets '
            '(real_data_checked=true), not a synthetic fixture run')
    if (readiness.get('selection_split') != C.SELECTION
            or readiness.get('independent_test') is not True):
        raise RuntimeError('Run6 readiness selection metadata is invalid')
    for key in ('fold_device', 'smoke_device'):
        if not str(readiness.get(key, '')).startswith('cuda'):
            raise RuntimeError(
                f'Run6 requires CUDA preflight for {key}; got {readiness.get(key)!r}')
    expected_jobs = {f'{arm}/{dataset}' for arm, dataset in C.experiments()}
    expected_pairs = set(C.experiments())
    expected_evidence = {
        arm: C.evidence_weight(arm) for arm in C.ARM_ORDER}
    if (set(readiness.get('arms', [])) != set(C.ARM_ORDER)
            or set(readiness.get('datasets', [])) != set(C.DATASETS)
            or set(readiness.get('jobs', [])) != expected_jobs):
        raise RuntimeError('Run6 readiness arm/dataset/job coverage is incomplete')
    smoke = readiness.get('smoke', [])
    if {(item.get('arm'), item.get('dataset')) for item in smoke} != expected_pairs:
        raise RuntimeError('Run6 readiness smoke does not cover all 10 jobs')
    if (readiness.get('evidence_weight') != expected_evidence
            or readiness.get('trainable_params') != C.TRAINABLE_PARAMS
            or readiness.get('deploy_params') != C.DEPLOY_PARAMS):
        raise RuntimeError('Run6 readiness configuration/parameter metadata mismatch')
    if (readiness.get('per_image_metrics') is not True
            or readiness.get('noop_guards') is not True
            or readiness.get('gradient_checks') is not True):
        raise RuntimeError('Run6 readiness verification flags are incomplete')
    evaluations = readiness.get('evaluation_smoke', [])
    if {item.get('dataset') for item in evaluations} != set(C.DATASETS):
        raise RuntimeError('Run6 readiness evaluation coverage is incomplete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='continue existing Run6 artifacts')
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
            raise RuntimeError('existing Run6 queue; use --resume to continue it')
        children = active_run6_children()
        if children:
            raise RuntimeError(
                'existing Run6 child: PID ' + ', '.join(map(str, children)))
        readiness = json.loads((ROOT / 'readiness.json').read_text())
        validate_readiness(readiness)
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
                for gpu in GPUS:
                    job = fit(pending, per_gpu[gpu], budgets[gpu], gpu, reservations)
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
