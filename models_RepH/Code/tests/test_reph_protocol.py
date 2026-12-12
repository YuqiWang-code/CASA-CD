"""RepH v2 protocol tests (R3 data split, arm table, manifest fields)."""
from pathlib import Path
from types import SimpleNamespace

import pytest

import train_CASA
from model.layers.lgr_geometry import REPH_ARMS, build_local


class _FakeLoader:
    def __init__(self, split):
        self.split = split
        self.generator = None
        self.sampler = SimpleNamespace(generator=None)

    def __len__(self):
        return 2


def _args(**kw):
    base = dict(val_only=False, dataset_root=Path("."), batch_size=4,
                num_workers=0, selection_split="val")
    base.update(kw)
    return SimpleNamespace(**base)


def test_r3_val_only_never_touches_test(monkeypatch):
    calls = []

    def fake(root, split, batch_size=32, workers=1):
        calls.append(split)
        return _FakeLoader(split)

    monkeypatch.setattr(train_CASA, "make_loader", fake)
    train, val, test, select = train_CASA.build_loaders(_args(val_only=True))
    assert test is None and select is val and train is not val
    assert calls == ["train", "val"], calls


def test_r3_standard_split():
    calls = []

    def fake(root, split, batch_size=32, workers=1):
        calls.append(split)
        return _FakeLoader(split)

    import train_CASA as tc
    old = tc.make_loader
    tc.make_loader = fake
    try:
        train, val, test, select = tc.build_loaders(_args(selection_split="val"))
        assert calls == ["train", "test", "val"] and select is val
        train, val, test, select = tc.build_loaders(_args(selection_split="test"))
        assert select is test
    finally:
        tc.make_loader = old


def test_r4_arm_table_explicit():
    expected = {
        "legacy", "e-tar-v2-id", "h-tar-v2-id",
        "e-lgr-v2-plain", "h-lgr-v2-plain", "e-lgr-v2-rep", "h-lgr-v2-rep",
        "e-lgr-v2-matchedstep", "h-lgr-v2-matchedstep",
        "e-lgr-v2-rep-rms", "h-lgr-v2-rep-rms", "h-lgr-v2-plain-rms",
        "h-lgr-v2-frozen-rms", "h-lgr-v2-plain-dc", "e-lgr-v2-plain-dc",
    }
    assert expected <= set(REPH_ARMS)
    assert REPH_ARMS["legacy"] is None
    for cfg in REPH_ARMS.values():
        if cfg is None:
            continue
        assert set(cfg) == {"family", "kind", "rms", "dc", "matched_step"}
        assert cfg["family"] in ("e", "h")
        assert cfg["kind"] in ("id", "plain", "rep")
        assert cfg["rms"] in (None, "dynamic", "frozen")


def test_r1_manifest_fields_present():
    source = Path(train_CASA.__file__).read_text(encoding="utf-8")
    for needle in ("reph_config", "test_evaluated", "val_probe_result.json",
                   '"reph_arm"', '"la_arm"', "build_loaders"):
        assert needle in source, needle


def test_id_has_no_parameters():
    assert build_local("h", "id") is None and build_local("e", "id") is None
