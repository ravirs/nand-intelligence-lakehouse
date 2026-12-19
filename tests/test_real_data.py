"""Loaders and reports for the real datasets, run on small stand-in files of the same format."""

import json

import numpy as np

from nandlake import real_data as rd
from nandlake.yield_intel import wafermaps as wm


def _fake_mixedwm38(path, n_per_class=12):
    maps, labels = wm.synth_maps(n_per_class, seed=5)
    X = np.zeros((len(maps), 52, 52), np.int32)
    L = np.zeros((len(maps), 8), np.int32)
    for i, (m, lab) in enumerate(zip(maps, labels, strict=True)):
        X[i, : m.shape[0], : m.shape[1]] = m
        if lab != "none":
            L[i, rd.MIXEDWM38_CLASSES.index(lab)] = 1
    np.savez(path, X, L)
    return labels


def test_load_mixedwm38_maps_labels(tmp_path):
    p = tmp_path / "w.npz"
    labels = _fake_mixedwm38(p)
    maps, got = rd.load_mixedwm38(p)
    assert got == labels
    assert maps[0].shape == (52, 52)


def test_wafer_map_report_runs(tmp_path):
    p = tmp_path / "w.npz"
    _fake_mixedwm38(p, n_per_class=20)
    r = rd.wafer_map_report(p, n_synth=30)
    assert 0 <= r["trained_on_real"]["macro_f1"] <= 1
    assert set(r["fail_rate_real"]) == set(wm.CLASSES)


def test_secom_report_two_validations(tmp_path):
    rng = np.random.default_rng(0)
    n = 300
    X = rng.normal(size=(n, 20))
    y = np.where(X[:, 0] + rng.normal(scale=0.5, size=n) > 1.5, 1, -1)
    X[rng.random(X.shape) < 0.05] = np.nan
    np.savetxt(tmp_path / "secom.data", X, fmt="%.4f")
    (tmp_path / "secom_labels.data").write_text("\n".join(f'{v} "19/07/2008 11:55:00"' for v in y) + "\n")
    r = rd.secom_report(tmp_path)
    assert r["runs"] == n
    assert r["shuffled_5fold"]["roc_auc"] > 0.8
    json.dumps(r)


def test_calibrated_profile_matches_target_background():
    target = wm.MapProfile(
        bg_clean=(0.06, 0.10),
        bg_pattern=(0.15, 0.20),
        gain=(0.6, 0.8),
        random_rate=(0.3, 0.4),
        near_full=(0.8, 0.9),
        scale={"Loc": 1.5},
        donut_r=0.3,
    )
    maps, labels = wm.synth_maps(25, seed=2, profile=target)
    est = wm.calibrate_profile(maps, labels)
    assert target.bg_clean[0] - 0.02 < np.mean(est.bg_clean) < target.bg_clean[1] + 0.02
    assert abs(est.donut_r - 0.3) < 0.12
    assert est.near_full[0] > 0.7


def test_default_synth_maps_unchanged_by_profile_support():
    a, _ = wm.synth_maps(3, seed=4)
    b, _ = wm.synth_maps(3, seed=4, profile=None)
    assert all((x == y).all() for x, y in zip(a, b, strict=True))
    assert a[0].shape == (20, 26)


def test_calibration_recovers_loc_position_and_near_full_edge():
    target = wm.MapProfile(
        bg_clean=(0.06, 0.10),
        bg_pattern=(0.15, 0.20),
        gain=(0.6, 0.8),
        random_rate=(0.3, 0.4),
        near_full=(0.85, 0.95),
        scale={"Loc": 2.0},
        loc_r=(0.7, 0.8),
        loc_gain=(0.7, 0.8),
        random_clump=0.6,
        near_full_edge=0.8,
    )
    maps, labels = wm.synth_maps(25, seed=3, profile=target)
    est = wm.calibrate_profile(maps, labels)
    assert 0.55 < np.mean(est.loc_r) < 0.9
    assert est.near_full_edge < 0.95
    assert est.random_clump > 0.1
