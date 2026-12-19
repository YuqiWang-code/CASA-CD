"""Exercise the new detail, head, threshold, and split paths before GPU training."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from config import DATA, DATASETS, RUNTIME, experiments, seed_for
from pipeline import pending_runs

sys.path.insert(0, str(RUNTIME/'models'))
from model.casa_net import CASANet
from operating_point import ThresholdCounts
from train_CASA import SpatialMetrics, training_losses, verify_deployment


def main():
    torch.set_num_threads(4)
    assert len(experiments()) == len(set(experiments())) == 26
    assert seed_for('A_H') == 2333 and seed_for('A_H_S2334') == 2334
    with TemporaryDirectory() as directory:
        complete, stopped, unstarted = experiments()[:3]
        path = Path(directory)/complete
        path.mkdir(parents=True)
        (path/'train_log.txt').write_text('=== TEST RESULTS ===\nF1=0.9\n=== END TEST RESULTS ===\n')
        with patch('pipeline.ROOT', Path(directory)):
            pending, finished = pending_runs({'stopped':[stopped]})
            assert finished == [complete] and pending[0] == stopped and unstarted in pending
    for dataset in DATASETS:
        directory = DATA/dataset/'list'
        train, val, test = [(directory/f'{split}.txt').read_text().split() for split in ('train','val','test')]
        assert all(len(x) == len(set(x)) for x in (train,val,test))
        assert not (set(train)&set(val) or set(train)&set(test) or set(val)&set(test))

    p = np.array([0., .3, .5, .5001, .7, 1.], dtype=np.float32)
    y = np.array([0, 0, 1, 1, 0, 1])
    sweep = ThresholdCounts()
    sweep.update(p, y)
    for row in sweep.curve():
        pred = p > np.float32(row['threshold'])
        assert (row['tp'],row['fp']) == (int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()))
    target = torch.zeros(1, 1, 16, 16)
    target[..., 4:12, 5:11] = 1
    metric = SpatialMetrics(torch.device('cpu'))
    metric.update(target, target)
    assert all(metric.scores()[f'boundary_{r}px']['F1'] == 1 for r in metric.radii)

    image = torch.randn(1, 6, 256, 256)
    target = (torch.randn(1, 1, 256, 256) > 0).float()
    torch.manual_seed(2333)
    baseline = CASANet()
    torch.manual_seed(2333)
    model = CASANet(detail_head=True)
    assert sum(p.numel() for p in model.detail.parameters()) == 2689
    assert all(torch.equal(baseline.state_dict()[k], v) for k,v in model.state_dict().items()
               if not k.startswith('detail.'))
    with torch.no_grad():
        baseline.eval(); model.eval()
        torch.testing.assert_close(baseline.predict(image[:, :3], image[:, 3:]),
                                   model.predict(image[:, :3], image[:, 3:]), rtol=0, atol=0)
    for module in ('hyperbolic','matched'):
        for heads in (2,4):
            network = CASANet(module=module, context_heads=heads).eval()
            assert (network.context.heads, network.context.head_dim, network.context.qk.out_channels) == (heads,16,heads*16)
            assert sum(network.context.tokens_per_scale) == 224
            with torch.no_grad():
                network.context.gamma_context.fill_(.2)
                network.context.collect_diag = True
                verify_deployment(network, image)
                assert all(stage['finite'] for stage in network.diagnostics().values())

    model.train()
    with torch.no_grad():
        model.detail[-1].weight.fill_(.005)
    logits, aux = model(image[:, :3], image[:, 3:], return_aux=True)
    assert aux['detail_logits'].shape == (1,1,128,128) and logits[0].shape == target.shape
    loss = training_losses(logits, aux, target)[0]
    hard_loss = training_losses(logits, dict(aux, detail_target='nearest-exact'), target)[0]
    assert not torch.isclose(loss, hard_loss)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
               for p in model.detail.parameters())
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(image[:, :3], image[:, 3:])[0], model.predict(image[:, :3], image[:, 3:]))
        verify_deployment(model, image)
    print('Run12 matrix, independent splits, threshold counts, boundary radii, four-head and detail paths PASS', flush=True)


if __name__ == '__main__':
    main()
