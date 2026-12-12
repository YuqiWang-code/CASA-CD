"""LR6-B step 1: cache frozen TAR-level features (S2 = 32x32, 32-d) for SYSU/LEVIR."""
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

REPO = '/home/yqwang/projects/CASA-CD'
DATA = Path('/share_datasets/CD')
sys.path.insert(0, str(Path(REPO) / 'models' / 'model'))
from mobilenet_v2 import MobileNetV2  # noqa: E402

CK = {
    'SYSU-CD-256': '/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run7/CTRL/SYSU-CD-256/best_model.pth',
    'LEVIR-CD-256': '/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run7/CTRL/LEVIR-CD-256/best_model.pth',
}
OUT = Path('/home/yqwang/outputs/CASA-CD/CASA-LRepOpt/Run1/lr6b')
OUT.mkdir(parents=True, exist_ok=True)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
LEVEL = 2


def load(p):
    im = Image.open(p).convert('RGB')
    x = torchvision.transforms.functional.pil_to_tensor(im).float() / 255.0
    return (x - MEAN) / STD


def main():
    torch.set_grad_enabled(False)
    for dataset, ck in CK.items():
        net = MobileNetV2()
        sd = torch.load(ck, map_location='cpu', weights_only=False)
        sd = sd.get('model', sd) if isinstance(sd, dict) else sd
        enc = {k[len('encoder.'):]: v for k, v in sd.items() if k.startswith('encoder.')}
        net.load_state_dict(enc, strict=False)
        net.eval()
        for split, n in (('train', 256), ('val', 128)):
            root = DATA / dataset
            names = [r.strip() for r in (root / 'list' / f'{split}.txt').read_text().splitlines() if r.strip()][:n]
            fa_l, fb_l, mk_l = [], [], []
            for name in names:
                fa = net(load(root / 'A' / name).unsqueeze(0))[LEVEL][0]
                fb = net(load(root / 'B' / name).unsqueeze(0))[LEVEL][0]
                m = torchvision.transforms.functional.pil_to_tensor(
                    Image.open(root / 'label' / name).convert('L')).float() / 255.0
                m = torch.nn.functional.adaptive_avg_pool2d(m.view(1, 1, *m.shape[-2:]), fa.shape[-2:])[0, 0]
                fa_l.append(fa); fb_l.append(fb); mk_l.append((m > 0.5).float())
            out = OUT / f'{dataset}_{split}.npz'
            np.savez_compressed(out, fa=torch.stack(fa_l).half().numpy(),
                                fb=torch.stack(fb_l).half().numpy(),
                                mask=torch.stack(mk_l).numpy())
            print(f'{dataset}/{split}: n={len(names)} shape={tuple(torch.stack(fa_l).shape)} -> {out} ({out.stat().st_size/1e6:.1f} MB)', flush=True)


if __name__ == '__main__':
    main()
