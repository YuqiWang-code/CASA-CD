"""Validate models, benchmark, profile, and run healthy real-data probes."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from config import DATA, GPU, HEADROOM, PRETRAINED, PROBES, PROFILE_ARMS, PROTOCOL, ROOT, RUNTIME, VARIANTS, detail_target, model_options
from pipeline import fit, free_memory, stop, write_json
from summarize_audit import summarize

HERE = Path(__file__).resolve().parent


def command(*args, env=None):
    subprocess.run([sys.executable, '-u', *map(str, args)], check=True, env=env)


def profile():
    reports = {}
    directory = ROOT / 'profiles'
    directory.mkdir(exist_ok=True)
    for name in PROFILE_ARMS:
        module = VARIANTS[name][0]
        file = directory / f'{name}.json'
        command(RUNTIME/'models/profile_CASA.py', '--dataset-root', DATA/'WHU-CD-256',
                '--pretrained', PRETRAINED, '--output', file, '--modules', module, *model_options(name))
        reports[name] = json.loads(file.read_text())[module]
    write_json(ROOT/'profile.json', reports)
    by_spec = {(VARIANTS[k], detail_target(k)): math.ceil(report['process_memory_mib'] + 256)
               for k,report in reports.items()}
    return {name: by_spec[spec, detail_target(name)] for name,spec in VARIANTS.items()}


def probe(budget, requirements):
    pending = [f'{name}/{dataset}' for name, dataset in PROBES]
    active, reports = {}, {}
    try:
        while pending or active:
            for pid,(name, process, _) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                del active[pid]
                if code:
                    raise RuntimeError(f'probe failed: {name}; see probes/{name}/probe.log')
                report = json.loads((ROOT/'probes'/name/'health_result.json').read_text())
                if not report['passed'] or report['protocol'] != PROTOCOL or report['epochs'] != 2:
                    raise RuntimeError(f'invalid probe report: {name}')
                reports[name] = report
                print('[PROBE-DONE]', name, flush=True)
            name = fit(pending, active, budget, requirements)
            if name:
                pending.remove(name)
                variant,dataset = name.split('/')
                out = ROOT/'probes'/name
                out.mkdir(parents=True, exist_ok=True)
                with (out/'probe.log').open('w') as stream:
                    child = subprocess.Popen([sys.executable,'-u',str(HERE/'health_probe.py'),variant,dataset],
                                             stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                active[child.pid] = (name,child,requirements[variant])
                print('[PROBE-START]', name, child.pid, flush=True)
            time.sleep(3)
    finally:
        stop([job[1] for job in active.values()])
    return reports


def end_to_end():
    import torch

    # Use 36 train-list pairs in separate temporary splits for a one-step I/O smoke test.
    target = ROOT/'smoke'
    data = target/'data'
    (data/'list').mkdir(parents=True, exist_ok=True)
    source = DATA/'WHU-CD-256'
    images = (source/'list/train.txt').read_text().splitlines()[:36]
    for name in ('A','B','label'):
        (data/name).symlink_to(source/name, target_is_directory=True)
    for split, names in (('train',images[:32]), ('val',images[32:34]), ('test',images[34:])):
        (data/f'list/{split}.txt').write_text('\n'.join(names)+'\n')
    args = (RUNTIME/'models/train_CASA.py','--dataset-root',data,'--output-dir',target/'logs',
            '--checkpoint-dir',target/'weights','--pretrained',PRETRAINED,'--module','none',
            '--detail-head','--detail-target','nearest-exact','--max-steps',1,'--num-workers',0)
    command(*args)
    result = json.loads((target/'logs/result.json').read_text())
    point = json.loads((target/'logs/operating_point.json').read_text())
    assert result['optimizer_steps'] == 1 and result['selection_split'] == 'test' and not result['independent_test']
    assert point['selection_split'] == 'test' and point['calibration_split'] == 'val'
    assert len(point['validation']['curve']) == 121
    assert point['validation']['curve'][0]['threshold'] == .1
    assert point['test_calibrated']['threshold'] == point['validation']['best']['threshold']
    assert result['deploy_binary_disagreement'] == 0
    weights = target/'weights'
    (weights/'best_model.pth').rename(weights/'best_model_before_resume.pth')
    command(*args, '--resume')
    recovered = json.loads((target/'logs/result.json').read_text())
    assert recovered['optimizer_steps'] == 1 and recovered['session_optimizer_steps'] == 0
    assert recovered['continuation']['rng_state'] == 'restored'
    assert recovered['best_epoch'] == result['best_epoch'] and recovered['best_selection_f1'] == result['best_selection_f1']
    before = torch.load(weights/'best_model_before_resume.pth', map_location='cpu', weights_only=True)
    after = torch.load(weights/'best_model.pth', map_location='cpu', weights_only=True)
    assert before.keys() == after.keys() and all(torch.equal(before[name], after[name]) for name in before)
    assert recovered['deploy_binary_disagreement'] == 0
    # This smoke artifact is outside the declared formal experiment matrix.
    return dict(optimizer_steps=1, selection_split='test', calibration_split='val', independent_test=False,
                details=True, fold=result['deploy_max_diff'],
                resume_recovered_best=True)


def main():
    if (ROOT/'readiness.json').exists() or (ROOT/'pipeline_status.json').exists():
        raise RuntimeError('Run12 preflight or formal queue already exists')
    audit = summarize(ROOT/'analysis')
    write_json(ROOT/'analysis/frozen_summary.json',audit)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES':'', 'OMP_NUM_THREADS':'4', 'MKL_NUM_THREADS':'4'}
    command(HERE/'validate.py',env=env)
    for test in ('test_direct_geometry.py','test_centered_readout.py','test_hyperbolic_context.py',
                 'test_context_geometry.py','test_CASA_resume.py','test_data_pipeline.py'):
        command(RUNTIME/'models'/test,env=env)
    command(HERE/'benchmark.py')
    reservations = profile()
    budget = free_memory() - HEADROOM
    if max(reservations.values()) > budget:
        raise RuntimeError('GPU1 cannot fit a measured Run12 job')
    write_json(ROOT/'scheduling.json',dict(protocol=PROTOCOL,gpu_budget_mib={str(GPU):budget},
              variant_reserved_mib=reservations,free_headroom_mib=HEADROOM))
    smoke = end_to_end()
    probes = probe(budget,reservations)
    write_json(ROOT/'readiness.json',dict(protocol=PROTOCOL,passed=True,frozen_audit='analysis/frozen_summary.json',
              independent_split_check=True, end_to_end=smoke, probes=probes,
              selection_split='test', calibration_split='val', independent_test=False, test_primary_threshold=.5))
    print('[READY] Run12 CPU audit and GPU preflight passed',flush=True)


if __name__ == '__main__':
    main()
