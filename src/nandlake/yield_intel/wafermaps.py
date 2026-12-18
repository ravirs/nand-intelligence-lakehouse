"""Wafer-map pattern recognition.

Maps use the WM-811K encoding: 0 = no die, 1 = pass, 2 = fail. Features are computed on
normalised wafer coordinates so the same extractor works on this repo's maps and on
WM-811K maps of any size:

* density in 13 regions (centre disc, 4 inner-ring and 8 outer-ring sectors)
* radial fail-rate profile (10 rings) and angular profile (8 sectors)
* Radon-style line projections (mean / max of fail density along 12 angles)
* geometry of the largest fail cluster (area, elongation, fill, centroid radius)
* overall fail rate and cluster count

Training data: synthetic maps drawn from the same spatial-signature physics as the
generator, balanced over classes. Evaluation: the wafers in the lakehouse, whose true
signatures live only in ``labels.wafer_truth``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from nandlake.config import GeneratorConfig, load_default_config
from nandlake.generator.genealogy import die_grid
from nandlake.generator.mechanisms import signature_field

CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]


# ------------------------------------------------------------------------------- maps
def grid_shape(grid: pd.DataFrame) -> tuple[int, int]:
    return int(grid.die_y.max()) + 1, int(grid.die_x.max()) + 1


def to_map(die_x: np.ndarray, die_y: np.ndarray, fail: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, dtype=np.int8)
    m[die_y, die_x] = np.where(fail, 2, 1)
    return m


def maps_from_dies(dies: pd.DataFrame, fail_col: str = "ws1_fail") -> dict[str, np.ndarray]:
    """One WS1 map per wafer from a die table with die_x, die_y, wafer_id and a fail flag."""
    shape = (int(dies.die_y.max()) + 1, int(dies.die_x.max()) + 1)
    return {
        w: to_map(g.die_x.to_numpy(), g.die_y.to_numpy(), g[fail_col].to_numpy(bool), shape)
        for w, g in dies.groupby("wafer_id", sort=True)
    }


def synth_maps(
    n_per_class: int, cfg: GeneratorConfig | None = None, seed: int = 0
) -> tuple[list[np.ndarray], list[str]]:
    """Balanced synthetic training maps with background noise similar to real WS1 fallout."""
    cfg = cfg or load_default_config()
    rng = np.random.default_rng(seed)
    grid = die_grid(cfg.wafer)
    shape = grid_shape(grid)
    maps, labels = [], []
    for cls in CLASSES:
        for _ in range(n_per_class):
            field = signature_field(cls, grid, rng)
            p = rng.uniform(0.003, 0.012) + rng.uniform(0.6, 0.95) * field
            p += rng.uniform(0.0, 0.02) * (rng.random(len(grid)) < 0.3)  # parametric fallout
            if rng.random() < 0.3:  # mild litho edge fallout seen on real WS1 maps of any class
                p += rng.uniform(0.02, 0.08) * grid.r_norm.to_numpy() ** 6
            fail = rng.random(len(grid)) < np.clip(p, 0, 1)
            maps.append(to_map(grid.die_x.to_numpy(), grid.die_y.to_numpy(), fail, shape))
            labels.append(cls)
    return maps, labels


# --------------------------------------------------------------------------- features
def _coords(m: np.ndarray):
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w]
    valid = m > 0
    cy, cx = yy[valid].mean(), xx[valid].mean()
    # Normalise so the outermost die sits at radius 1 regardless of map size or aspect.
    dy, dx = (yy - cy), (xx - cx)
    sy = np.abs(dy[valid]).max() or 1.0
    sx = np.abs(dx[valid]).max() or 1.0
    ny, nx = dy / sy, dx / sx
    return valid, np.sqrt(nx**2 + ny**2), np.arctan2(ny, nx), nx, ny


def map_features(m: np.ndarray) -> np.ndarray:
    valid, r, th, nx, ny = _coords(m)
    fail = (m == 2) & valid
    total_rate = fail.sum() / max(valid.sum(), 1)

    def rate(mask):
        v = valid & mask
        return fail[v].sum() / v.sum() if v.any() else 0.0

    feats = [total_rate]
    # 13 regions: centre, 4 inner sectors, 8 outer sectors.
    feats.append(rate(r < 0.35))
    for k in range(4):
        lo, hi = -np.pi + k * np.pi / 2, -np.pi + (k + 1) * np.pi / 2
        feats.append(rate((r >= 0.35) & (r < 0.75) & (th >= lo) & (th < hi)))
    outer = []
    for k in range(8):
        lo, hi = -np.pi + k * np.pi / 4, -np.pi + (k + 1) * np.pi / 4
        outer.append(rate((r >= 0.75) & (th >= lo) & (th < hi)))
    feats += outer
    feats += [np.std(outer), max(outer) - min(outer)]
    # Radial profile.
    edges = np.linspace(0, 1.0001, 11)
    radial = [rate((r >= a) & (r < b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    feats += radial
    feats += [radial[-1] + radial[-2] - radial[0] - radial[1], np.argmax(radial) / 10]
    # Line projections (a cheap Radon transform).
    f = fail.astype(float)
    proj_max, proj_std = [], []
    for ang in np.arange(0, 180, 15):
        rot = ndimage.rotate(f, ang, reshape=True, order=0)
        rv = ndimage.rotate(valid.astype(float), ang, reshape=True, order=0)
        col = rot.sum(axis=0) / np.maximum(rv.sum(axis=0), 1)
        proj_max.append(col.max())
        proj_std.append(col.std())
    feats += [max(proj_max), np.mean(proj_max), max(proj_std), np.mean(proj_std)]
    # Cluster geometry.
    lab, n = ndimage.label(fail)
    if n:
        sizes = ndimage.sum(fail, lab, index=range(1, n + 1))
        big = lab == (1 + int(np.argmax(sizes)))
        area = big.sum() / max(valid.sum(), 1)
        ys, xs = np.nonzero(big)
        if len(xs) > 2:
            cov = np.cov(np.stack([xs, ys]))
            ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
            elong = np.sqrt(ev[0] / max(ev[1], 1e-6))
        else:
            elong = 1.0
        bbox = (np.ptp(xs) + 1) * (np.ptp(ys) + 1)
        fill = big.sum() / bbox
        cr = r[big].mean()
        n_big = int((sizes >= 3).sum())
    else:
        area, elong, fill, cr, n_big = 0.0, 1.0, 0.0, 0.0, 0
    feats += [area, min(elong, 20.0), fill, cr, n_big / 10]
    return np.asarray(feats, dtype=float)


def feature_matrix(maps: list[np.ndarray]) -> np.ndarray:
    return np.vstack([map_features(m) for m in maps])


# ------------------------------------------------------------------------------ model
def train_classifier(maps: list[np.ndarray], labels: list[str], seed: int = 0):
    from xgboost import XGBClassifier

    X = feature_matrix(maps)
    y = np.array([CLASSES.index(lbl) for lbl in labels])
    clf = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=seed,
    )
    clf.fit(X, y)
    return clf


def predict(clf, maps: list[np.ndarray]) -> list[str]:
    return [CLASSES[i] for i in clf.predict(feature_matrix(maps))]


def evaluate(y_true: list[str], y_pred: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    present = [c for c in CLASSES if c in set(y_true)]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "per_class_f1": dict(
            zip(
                present,
                f1_score(y_true, y_pred, labels=present, average=None, zero_division=0).round(3).tolist(),
                strict=True,
            )
        ),
        "labels": present,
        "confusion": confusion_matrix(y_true, y_pred, labels=present).tolist(),
    }


# ------------------------------------------------------------------------- WM-811K
def load_wm811k(pkl_path: str, max_per_class: int | None = 2000, seed: int = 0):
    """Load labelled maps from the public WM-811K ``LSWMD.pkl`` (Kaggle / MIR lab).

    Returns (maps, labels). Only labelled wafers are kept; ``max_per_class`` caps the
    dominant 'none' class so training stays quick. The pickle was written with an old
    pandas, so a small shim is installed for the legacy module path.
    """
    import sys
    import types

    if "pandas.indexes" not in sys.modules:  # legacy pickle compatibility
        shim = types.ModuleType("pandas.indexes")
        shim.base = pd.core.indexes.base
        sys.modules["pandas.indexes"] = shim
        sys.modules["pandas.indexes.base"] = pd.core.indexes.base
    df = pd.read_pickle(pkl_path)

    def _label(v):
        try:
            s = v[0][0] if len(v) and len(v[0]) else None
        except TypeError:
            s = None
        return s

    df["label"] = df["failureType"].map(_label)
    df = df[df.label.isin(CLASSES)]
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in df.groupby("label"):
        if max_per_class and len(g) > max_per_class:
            g = g.iloc[rng.choice(len(g), max_per_class, replace=False)]
        parts.append(g)
    df = pd.concat(parts)
    return [np.asarray(m, dtype=np.int8) for m in df.waferMap], df.label.tolist()
