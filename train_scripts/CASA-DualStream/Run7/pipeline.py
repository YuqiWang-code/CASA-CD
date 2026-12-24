"""Schedule the eight Run7 jobs on the authorized physical GPU."""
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


def total_memory(gpu):
    return int(subprocess.check_output(
        ['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.total',
         '--format=csv,noheader,nounits'], text=True).strip())


def process_memory(gpu):
    """Return {pid: used MiB} for compute processes visible on this GPU."""
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid,used_gpu_memory',
             '--format=csv,noheader,nounits'], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return {}
    usage = {}
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(',')]
        if len(fields) != 2:
            continue
        try:
            pid = int(fields[0])
            mib = int(float(fields[1]))
        except ValueError:
            # Windows WDDM reports [N/A]; treat the exact usage as unknown.
            continue
        usage[pid] = usage.get(pid, 0) + max(mib, 0)
    return usage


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


def command_is_run7_child(cmd):
    return (str(ROOT).encode() in cmd
            and (b'run_one.py' in cmd or b'train_CASA.py' in cmd))


def active_run7_children():
    """Find surviving Run7 workers even after run_one exec()s train_CASA."""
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
        if command_is_run7_child(cmd):
            found.append(pid)
    return sorted(found)


def fit(pending, active, budget, gpu, reservations):
    if not pending or len(active) >= SLOTS:
        return None
    free = free_memory(gpu)
    try:
        total = total_memory(gpu)
    except (OSError, subprocess.CalledProcessError):
        total = budget + HEADROOM
    usage = process_memory(gpu)
    own_used = sum(usage.get(pid, 0) for pid in active)
    external_used = max(total - free - own_used, 0)
    reserved_total = sum(int(item['reserved']) for item in active.values())
    unspent_reserved = sum(
        max(int(item['reserved']) - int(usage.get(pid, 0)), 0)
        for pid, item in active.items())
    available = min(
        budget - external_used - reserved_total,
        free - unspent_reserved - HEADROOM,
    )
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
    from compare import validate_job
    row, issues = validate_job(job[0], job[1], ROOT.joinpath(*job))
    return bool(row.get('complete')) and not issues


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
        raise RuntimeError('Run7 requires passing server preflight')
    if readiness.get('real_data_checked') is not True:
        raise RuntimeError(
            'Run7 requires server preflight on both real datasets '
            '(real_data_checked=true), not a synthetic fixture run')
    if (readiness.get('selection_split') != C.SELECTION
            or readiness.get('independent_test') is not True):
        raise RuntimeError('Run7 readiness selection metadata is invalid')
    if readiness.get('server_ready') is not True:
        raise RuntimeError(
            'Run7 requires server_ready=true (real data and CUDA smoke/fold)')
    if readiness.get('runtime_prepared') is not True:
        raise RuntimeError(
            'Run7 requires a verified staged runtime before scheduling')
    for key in ('fold_device', 'smoke_device'):
        if not str(readiness.get(key, '')).startswith('cuda'):
            raise RuntimeError(
                f'Run7 requires CUDA preflight for {key}; got {readiness.get(key)!r}')
    expected_jobs = {f'{arm}/{dataset}' for arm, dataset in C.experiments()}
    expected_pairs = set(C.experiments())
    expected_rank = {
        job: C.rank_weight(job) for job in C.ARM_ORDER}
    if (set(readiness.get('arms', [])) != set(C.ARM_ORDER)
            or set(readiness.get('datasets', [])) != set(C.DATASETS)
            or set(readiness.get('jobs', [])) != expected_jobs):
        raise RuntimeError('Run7 readiness arm/dataset/job coverage is incomplete')
    smoke = readiness.get('smoke', [])
    if {(item.get('arm'), item.get('dataset')) for item in smoke} != expected_pairs:
        raise RuntimeError('Run7 readiness smoke does not cover all 8 jobs')
    for item in smoke:
        label = f"{item.get('arm')}/{item.get('dataset')}"
        if (item.get('updated_deploy_max_diff') is None
                or item.get('updated_deploy_max_diff') > 2e-4
                or item.get('updated_deploy_binary_disagreement') != 0
                or item.get('gradient_checks') is not True
                or (C.model_arm(item.get('arm')) != 'B'
                    and item.get('interaction_bypass_passed') is not True)):
            raise RuntimeError(
                f'Run7 readiness updated-weight smoke incomplete: {label}')
    if (readiness.get('rank_weight') != expected_rank
            or readiness.get('trainable_params') != C.TRAINABLE_PARAMS
            or readiness.get('deploy_params') != C.DEPLOY_PARAMS):
        raise RuntimeError('Run7 readiness configuration/parameter metadata mismatch')
    if (readiness.get('per_image_metrics') is not True
            or readiness.get('noop_guards') is not True
            or readiness.get('gradient_checks') is not True):
        raise RuntimeError('Run7 readiness verification flags are incomplete')
    evaluations = readiness.get('evaluation_smoke', [])
    if {item.get('dataset') for item in evaluations} != set(C.DATASETS):
        raise RuntimeError('Run7 readiness evaluation coverage is incomplete')
    for item in evaluations:
        if (not item.get('per_image_summary')
                or not item.get('per_image_npz')
                or not item.get('evaluation_manifest')
                or not Path(item['per_image_npz']).is_file()
                or not Path(item['evaluation_manifest']).is_file()):
            raise RuntimeError(
                f"Run7 readiness per-image preflight is incomplete: "
                f"{item.get('dataset')!r}")
    expected_datasets = set(C.DATASETS)
    pretrained = readiness.get('pretrained_source', {})
    if (set(pretrained) != expected_datasets
            or any(not isinstance(value, str) or not value
                   for value in pretrained.values())):
        raise RuntimeError('Run7 readiness pretrained weight metadata is incomplete')
    folding = readiness.get('accelerated_folding', {})
    if set(folding) != expected_datasets:
        raise RuntimeError('Run7 readiness folding coverage is incomplete')
    for dataset in C.DATASETS:
        arms = folding.get(dataset, {})
        if set(arms) != set(C.ARM_ORDER):
            raise RuntimeError(
                f'Run7 readiness folding arms incomplete for {dataset}')
        for arm, report in arms.items():
            max_diff = report.get('max_diff')
            if (not isinstance(max_diff, (int, float))
                    or not 0.0 <= float(max_diff) <= 2e-4
                    or report.get('binary_diff') != 0
                    or report.get('deploy_params') != C.DEPLOY_PARAMS[arm]):
                raise RuntimeError(
                    f'Run7 readiness folding invalid: {dataset}/{arm}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='continue existing Run7 artifacts')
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
        print('  ' + ' '.join([sys.executable, str(HERE / 'run_one.py'), 'B', 'SYSU-CD-256',
                               '--gpu', str(GPUS[0])]))
        return

    import fcntl

    status_file = ROOT / 'pipeline_status.json'
    with (ROOT / 'pipeline.pid').open('a+') as pidfile:
        fcntl.flock(pidfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = json.loads(status_file.read_text()) if status_file.exists() else {}
        if previous and not args.resume:
            raise RuntimeError('existing Run7 queue; use --resume to continue it')
        children = active_run7_children()
        if children:
            raise RuntimeError(
                'existing Run7 child: PID ' + ', '.join(map(str, children)))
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
                        if code != 0 or not complete(item['job']):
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
        if failed:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
