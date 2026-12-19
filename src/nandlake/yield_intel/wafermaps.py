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

from dataclasses import dataclass, field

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


@dataclass
class MapProfile:
    """Fab-level statistics that shape synthetic training maps.

    ``calibrate_profile`` estimates every field from summary statistics of real labelled
    maps (fail rates by class and radius), so synthetic maps can match a real fab's
    background fallout, pattern strength and pattern size without copying any real map.
    """

    bg_clean: tuple[float, float]  # fail-rate range on wafers with no pattern
    bg_pattern: tuple[float, float]  # background fail rate around a pattern
    gain: tuple[float, float]  # fail probability added at the centre of a pattern
    random_rate: tuple[float, float]  # extra fail fraction on Random wafers
    near_full: tuple[float, float]  # fail rate on Near-full wafers
    scale: dict[str, float] = field(default_factory=dict)  # pattern width per class
    donut_r: float = 0.52  # radius of the Donut ring, as a fraction of the wafer radius
    die_mm: float = 5.8  # square die pitch; 5.8 mm gives about 2,000 dies per wafer
    loc_r: tuple[float, float] = (0.2, 0.7)  # radius of the Loc cluster centre
    loc_gain: tuple[float, float] | None = None  # fail probability added inside a Loc cluster
    random_clump: float = 0.0  # 0 = uniform Random fallout, 1 = strongly clustered
    near_full_edge: float = 1.0  # outer-ring fail rate of Near-full wafers relative to the inside


def synth_maps(
    n_per_class: int, cfg: GeneratorConfig | None = None, seed: int = 0, profile: MapProfile | None = None
) -> tuple[list[np.ndarray], list[str]]:
    """Balanced synthetic training maps.

    Without ``profile`` the maps follow this repo's generator (low WS1 background fallout).
    With a ``MapProfile`` from ``calibrate_profile`` they follow a real fab's statistics.
    """
    cfg = cfg or load_default_config()
    rng = np.random.default_rng(seed)
    wafer = cfg.wafer
    if profile is not None:
        wafer = wafer.model_copy(update={"die_width_mm": profile.die_mm, "die_height_mm": profile.die_mm})
    grid = die_grid(wafer)
    shape = grid_shape(grid)
    gx, gy = grid.die_x.to_numpy(), grid.die_y.to_numpy()
    maps, labels = [], []
    for cls in CLASSES:
        for _ in range(n_per_class):
            if profile is None:
                fld = signature_field(cls, grid, rng)
                p = rng.uniform(0.003, 0.012) + rng.uniform(0.6, 0.95) * fld
                p += rng.uniform(0.0, 0.02) * (rng.random(len(grid)) < 0.3)  # parametric fallout
                if rng.random() < 0.3:  # mild litho edge fallout seen on real WS1 maps of any class
                    p += rng.uniform(0.02, 0.08) * grid.r_norm.to_numpy() ** 6
            else:
                p = _profiled_p(cls, grid, rng, profile)
            fail = rng.random(len(grid)) < np.clip(p, 0, 1)
            maps.append(to_map(gx, gy, fail, shape))
            labels.append(cls)
    return maps, labels


def _profiled_p(cls: str, grid: pd.DataFrame, rng: np.random.Generator, pr: MapProfile) -> np.ndarray:
    n = len(grid)
    if cls == "none":
        return np.full(n, rng.uniform(*pr.bg_clean))
    bg = rng.uniform(*pr.bg_pattern)
    r = grid.r_norm.to_numpy()
    if cls == "Near-full":
        edge = 1 - (1 - pr.near_full_edge) * _sigmoid((r - 0.82) / 0.04)
        return np.clip(rng.uniform(*pr.near_full) * edge + rng.normal(0, 0.05, n), 0, 1)
    if cls == "Random":
        rate = rng.uniform(*pr.random_rate)
        if pr.random_clump > 0:  # real Random fallout comes in patches, not evenly spread
            clump = _clump_field(grid, rng)
            rate = rate * ((1 - pr.random_clump) + pr.random_clump * clump)
        return bg + (1 - bg) * np.clip(rate, 0, 1)
    fld = _pattern_field(cls, grid, rng, pr.scale.get(cls, 1.0), pr.donut_r, pr.loc_r)
    gain = pr.loc_gain if (cls == "Loc" and pr.loc_gain) else pr.gain
    return bg + (1 - bg) * rng.uniform(*gain) * fld


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _xy(grid: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return grid.x_mm.to_numpy() / grid.x_mm.abs().max(), grid.y_mm.to_numpy() / grid.y_mm.abs().max()


def _clump_field(grid: pd.DataFrame, rng: np.random.Generator, bumps: int = 5) -> np.ndarray:
    """Smooth random field with mean 1: a few broad bumps scattered over the wafer."""
    x, y = _xy(grid)
    f = np.zeros(len(grid))
    for _ in range(bumps):
        cx, cy = rng.uniform(-1, 1, 2)
        f += rng.uniform(0.5, 1.5) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 0.3**2))
    return f / max(f.mean(), 1e-9)


def _pattern_field(cls, grid, rng, scale, donut_r, loc_r=(0.2, 0.7)):
    r = grid.r_norm.to_numpy()
    if cls == "Donut":  # ring radius from the profile instead of the generator's default
        return np.exp(-(((r - rng.uniform(donut_r - 0.1, donut_r + 0.1)) / (0.09 * scale)) ** 2))
    if cls == "Loc":  # a compact, dense cluster whose centre sits where the fab's clusters sit
        x, y = _xy(grid)
        rr, tt = rng.uniform(*loc_r), rng.uniform(-np.pi, np.pi)
        # Real clusters are rarely round: stretch the blob along a random direction.
        dx, dy = x - rr * np.cos(tt), y - rr * np.sin(tt)
        a, k = rng.uniform(0, np.pi), rng.uniform(1.0, 2.5)
        u, v = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        d = np.hypot(u / np.sqrt(k), v * np.sqrt(k))
        return _sigmoid((0.11 * scale - d) / 0.03)
    return signature_field(cls, grid, rng, scale=scale)


def _ring_rates(m: np.ndarray, rings: int = 5) -> np.ndarray:
    valid, r, *_ = _coords(m)
    f = (m == 2) & valid
    ring = np.minimum((r * rings).astype(int), rings - 1)
    out = [f[valid & (ring == k)].mean() if (valid & (ring == k)).any() else np.nan for k in range(rings)]
    return np.array(out + [f[valid].mean()])


def calibrate_profile(maps: list[np.ndarray], labels: list[str], seed: int = 0) -> MapProfile:
    """Estimate a ``MapProfile`` from labelled real maps, using summary statistics only.

    * clean background: 10th to 90th percentile of fail rate on 'none' wafers
    * pattern background: per-map lowest ring fail rate on pattern wafers
    * gain: centre-ring fail rate of Center wafers above that background
    * Random and Near-full rates: their overall fail rates
    * width scale per class: ratio of the real excess fail area to the synthetic one
    """
    stats: dict[str, np.ndarray] = {}
    for c in CLASSES:
        ms = [m for m, lab in zip(maps, labels, strict=True) if lab == c]
        if ms:
            stats[c] = np.array([_ring_rates(m) for m in ms])

    def q(a, lo=10, hi=90):
        a = a[~np.isnan(a)]
        return float(np.percentile(a, lo)), float(np.percentile(a, hi))

    bg_clean = q(stats["none"][:, -1])
    pattern = [c for c in ("Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Scratch") if c in stats]
    floor = np.concatenate([np.nanmin(stats[c][:, :5], axis=1) for c in pattern])
    bg_pattern = q(floor)
    bg = float(np.median(floor))
    gain_c = (stats["Center"][:, 0] - bg) / (1 - bg) if "Center" in stats else np.array([0.7, 0.9])
    gain = tuple(float(np.clip(v, 0.2, 1.0)) for v in q(gain_c, 25, 75))
    rnd = (stats["Random"][:, -1] - bg) / (1 - bg) if "Random" in stats else np.array([0.1, 0.3])
    random_rate = tuple(float(np.clip(v, 0.02, 0.95)) for v in q(rnd))
    near_full = q(stats["Near-full"][:, -1]) if "Near-full" in stats else (0.7, 0.9)
    near_full_edge = 1.0
    if "Near-full" in stats:
        nf = np.nanmean(stats["Near-full"][:, :5], axis=0)
        near_full_edge = float(np.clip(nf[4] / max(nf[:4].mean(), 1e-6), 0.5, 1.0))
        near_full = tuple(float(min(v / (0.8 + 0.2 * near_full_edge), 1.0)) for v in near_full)

    # Loc: where the densest 9x9 patch sits, and how dense it is.
    loc_r, loc_gain = (0.2, 0.7), None
    peaks = [_densest_patch(m) for m, lab in zip(maps, labels, strict=True) if lab == "Loc"]
    if peaks:
        pk = np.array(peaks)
        loc_r = tuple(float(np.clip(v, 0.05, 0.9)) for v in q(pk[:, 0]))
        loc_gain = tuple(float(np.clip((v - bg) / (1 - bg), 0.2, 1.0)) for v in q(pk[:, 1]))

    # Random: real Random fallout is patchy; compare its densest patch with its mean rate.
    random_clump = 0.0
    rnd_maps = [m for m, lab in zip(maps, labels, strict=True) if lab == "Random"]
    if rnd_maps:
        excess = np.median([_densest_patch(m)[1] / max(_ring_rates(m)[-1], 1e-6) for m in rnd_maps])
        random_clump = float(np.clip((excess - 1.0) / 1.5, 0.0, 1.0))

    # Donut ring radius: excess-weighted mean radius of the ring profile.
    donut_r = 0.52
    if "Donut" in stats:
        exc = np.clip(np.nanmean(stats["Donut"][:, :5], axis=0) - bg, 0, None)
        if exc.sum() > 0:
            donut_r = float(np.clip((exc * (np.arange(5) + 0.5) / 5).sum() / exc.sum(), 0.2, 0.75))

    # Width: compare the real excess fail area with the synthetic area at scale 1.
    cfg = load_default_config()
    grid = die_grid(cfg.wafer.model_copy(update={"die_width_mm": 5.8, "die_height_mm": 5.8}))
    rng = np.random.default_rng(seed)
    g_mid = float(np.mean(gain))
    scale = {}
    for c in pattern:
        g_c = float(np.mean(loc_gain)) if (c == "Loc" and loc_gain) else g_mid
        real_area = max((np.nanmean(stats[c][:, -1]) - bg) / ((1 - bg) * g_c), 1e-3)
        synth_area = np.mean([_pattern_field(c, grid, rng, 1.0, donut_r, loc_r).mean() for _ in range(50)])
        ratio = real_area / max(synth_area, 1e-3)
        # Blob-like patterns grow in two directions, rings and lines in one.
        s = np.sqrt(ratio) if c in ("Center", "Loc", "Edge-Loc") else ratio
        scale[c] = float(np.clip(s, 0.5, 3.0))
    return MapProfile(
        bg_clean,
        bg_pattern,
        gain,
        random_rate,
        near_full,
        scale,
        donut_r=donut_r,
        loc_r=loc_r,
        loc_gain=loc_gain,
        random_clump=random_clump,
        near_full_edge=near_full_edge,
    )


def _densest_patch(m: np.ndarray, size: int = 9) -> tuple[float, float]:
    """Radius and fail rate of the densest ``size`` x ``size`` patch of on-wafer dies."""
    valid, r, *_ = _coords(m)
    fails = ndimage.uniform_filter(((m == 2) & valid).astype(float), size)
    cover = ndimage.uniform_filter(valid.astype(float), size)
    dens = np.where(valid & (cover > 0.6), fails / np.maximum(cover, 1e-9), 0.0)
    iy, ix = np.unravel_index(dens.argmax(), dens.shape)
    return float(r[iy, ix]), float(dens[iy, ix])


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
