"""Run12 single-factor width/head and spatial-resolution comparisons."""
from pathlib import Path


ROOT = Path('/home/yqwang/outputs/CASA-CD/CASA-Pyramid/Run12')
RUNTIME = ROOT / 'runtime'
DATA = Path('/share_datasets/CD')
CHECKPOINTS = Path('/share_datasets/yqwang/checkpoints/CASA-CD/CASA-Pyramid/Run12')
PRETRAINED = '/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth'
PROTOCOL = 'casa_pyramid_40k_testselect_heads_detail_v12r3'
GPU = 1
HEADROOM = 1024
SEED = 2333
DATASETS = ('WHU-CD-256', 'SYSU-CD-256', 'LEVIR-CD-256')
VARIANTS = {
    'A_H': ('hyperbolic', 4, False), 'A_E': ('matched', 4, False),
    'CTRL_ANCHOR': ('none', 1, False),
    'H_REPEAT': ('hyperbolic', 1, False), 'E_REPEAT': ('matched', 1, False),
    'CTRL_REPEAT': ('none', 1, False),
    'DETAIL_OFF': ('none', 1, False), 'DETAIL_ON': ('none', 1, True),
    'H2': ('hyperbolic', 2, False), 'E2': ('matched', 2, False),
    'DETAIL_HARD': ('none', 1, True),
    'DETAIL_H': ('hyperbolic', 1, True), 'DETAIL_E': ('matched', 1, True),
    'A_H_S2334': ('hyperbolic', 4, False), 'A_E_S2334': ('matched', 4, False),
    'H_REPEAT_S2334': ('hyperbolic', 1, False), 'E_REPEAT_S2334': ('matched', 1, False),
    'CTRL_S2334': ('none', 1, False),
}
GEOMETRY_ARMS = tuple(VARIANTS)[:6]
DETAIL_ARMS = ('DETAIL_OFF', 'DETAIL_ON')
MATRIX = {DATASETS[0]: tuple(VARIANTS), DATASETS[1]: GEOMETRY_ARMS,
          DATASETS[2]: DETAIL_ARMS}
PROFILE_ARMS = ('A_H', 'A_E', 'H_REPEAT', 'E_REPEAT', 'CTRL_ANCHOR', 'DETAIL_ON',
                'H2', 'E2', 'DETAIL_HARD', 'DETAIL_H', 'DETAIL_E')
PROBES = (('A_H', DATASETS[0]), ('A_E', DATASETS[0]), ('CTRL_ANCHOR', DATASETS[0]),
          ('DETAIL_ON', DATASETS[0]), ('H2', DATASETS[0]), ('DETAIL_HARD', DATASETS[0]),
          ('DETAIL_H', DATASETS[0]), ('A_H', DATASETS[1]))
WINDOWS = {'WHU-CD-256': {'plateau': (150, 216)},
           'SYSU-CD-256': {'early': (0, 15), 'late': (61, 106)},
           'LEVIR-CD-256': {'plateau': (120, 180)}, 'CDD-CD-256': {'plateau': (60, 127)}}


def experiments():
    return [f'{arm}/{dataset}' for dataset, arms in MATRIX.items() for arm in arms]


def model_options(variant):
    _, heads, detail = VARIANTS[variant]
    options = ['--context-heads', str(heads)]
    if detail:
        options += ['--detail-head', '--detail-target', detail_target(variant)]
    return options


def detail_target(variant):
    return 'nearest-exact' if variant == 'DETAIL_HARD' else 'area'


def seed_for(variant):
    return 2334 if variant.endswith('_S2334') else SEED
