"""Synthetic die-surface inspection images with pixel-level defect masks.

Each image is a 64 x 64 grey-level patch of a periodic line/space array (what an optical
inspection tool sees on a NAND array after alignment), with illumination drift and
sensor noise. Defect images add one of five defect types and carry an exact mask:

* ``particle``         bright, roughly round blob
* ``scratch``          thin dark line at a random angle
* ``bridge``           material joining two neighbouring lines
* ``missing_pattern``  a broken line segment
* ``stain``            large, low-contrast, irregular dark area

Images are tied to real dies from the lakehouse (dies that failed CONT_OPEN_SHORT), and
the defect type depends on the wafer's spatial signature, so retrieval results connect
back to genealogy the way they would in a fab.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage

SIZE = 64
PERIOD = 8
DEFECT_TYPES = ["particle", "scratch", "bridge", "missing_pattern", "stain"]

# Which defect types each wafer signature tends to produce (assumption, see docs).
SIGNATURE_DEFECTS = {
    "Scratch": {"scratch": 0.8, "particle": 0.2},
    "Center": {"stain": 0.6, "particle": 0.4},
    "Donut": {"stain": 0.5, "bridge": 0.5},
    "Edge-Ring": {"particle": 0.6, "missing_pattern": 0.4},
    "Edge-Loc": {"particle": 0.5, "missing_pattern": 0.5},
    "Loc": {"bridge": 0.6, "missing_pattern": 0.4},
    "Random": {"particle": 0.7, "bridge": 0.3},
    "Near-full": {"stain": 0.5, "particle": 0.5},
    "none": {"particle": 0.4, "bridge": 0.2, "missing_pattern": 0.2, "scratch": 0.1, "stain": 0.1},
}


def _background(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Line/space pattern. Returns (image, line_mask)."""
    x = np.arange(SIZE)
    lines = ((x % PERIOD) < PERIOD // 2).astype(float)
    line_mask = np.tile(lines, (SIZE, 1)).astype(bool)
    img = 0.35 + 0.35 * line_mask
    yy, xx = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    img += rng.normal(0, 0.03) * xx + rng.normal(0, 0.03) * yy  # illumination drift
    img += rng.normal(0, 0.025, img.shape)
    return img, line_mask


def _add_defect(img, line_mask, kind, rng):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    m = np.zeros_like(img, dtype=bool)
    if kind == "particle":
        cy, cx, r = rng.uniform(10, 54), rng.uniform(10, 54), rng.uniform(2.0, 5.0)
        d = np.sqrt((yy - cy) ** 2 + ((xx - cx) * rng.uniform(0.8, 1.2)) ** 2)
        m = d < r
        img[m] = 0.95 + rng.normal(0, 0.02, m.sum())
    elif kind == "scratch":
        ang = rng.uniform(0, np.pi)
        cy, cx = rng.uniform(20, 44), rng.uniform(20, 44)
        length = rng.uniform(20, 50)
        dx, dy = np.cos(ang), np.sin(ang)
        t = (xx - cx) * dx + (yy - cy) * dy
        dist = np.abs(-(xx - cx) * dy + (yy - cy) * dx)
        m = (dist < rng.uniform(0.7, 1.3)) & (np.abs(t) < length / 2)
        img[m] = 0.1 + rng.normal(0, 0.02, m.sum())
    elif kind == "bridge":
        k = int(rng.integers(1, SIZE // PERIOD - 1))
        x0 = k * PERIOD + PERIOD // 2  # first space column after line k
        y0, h = int(rng.uniform(8, 50)), int(rng.integers(3, 8))
        m[y0 : y0 + h, x0 : x0 + PERIOD // 2] = True
        img[m] = 0.7 + rng.normal(0, 0.02, m.sum())
    elif kind == "missing_pattern":
        k = int(rng.integers(0, SIZE // PERIOD))
        x0 = k * PERIOD
        y0, h = int(rng.uniform(4, 40)), int(rng.integers(8, 20))
        m[y0 : y0 + h, x0 : x0 + PERIOD // 2] = True
        img[m] = 0.35 + rng.normal(0, 0.02, m.sum())
    elif kind == "stain":
        noise = ndimage.gaussian_filter(rng.normal(size=img.shape), 6)
        cy, cx = rng.uniform(16, 48), rng.uniform(16, 48)
        blob = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rng.uniform(8, 13) ** 2)))
        field = blob + 0.6 * noise / (noise.std() + 1e-9) * blob
        m = field > 0.55
        img[m] -= 0.18
    else:
        raise ValueError(kind)
    return np.clip(img, 0, 1), m


def make_image(kind: str | None, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    img, lines = _background(rng)
    if kind is None:
        return img.astype(np.float32), np.zeros_like(img, dtype=bool)
    img, m = _add_defect(img, lines, kind, rng)
    return img.astype(np.float32), m


@dataclass
class DefectImageSet:
    images: np.ndarray  # (n, 64, 64) float32
    masks: np.ndarray  # (n, 64, 64) bool
    meta: pd.DataFrame  # image_id, die_uid, wafer_id, lot_id, split, defect_type ('good' if none)


def generate_image_set(
    dies: pd.DataFrame, wafer_truth: pd.DataFrame, n_good: int = 600, max_defect: int = 1500, seed: int = 3
) -> DefectImageSet:
    """Images for gross-defect dies (bin 2) plus good reference dies."""
    rng = np.random.default_rng(seed)
    sig = wafer_truth.set_index("wafer_id").spatial_signature
    bad = dies[dies.ws1_bin == 2]
    if len(bad) > max_defect:
        bad = bad.sample(max_defect, random_state=seed)
    good = dies[dies.final_bin == 1].sample(min(n_good, int((dies.final_bin == 1).sum())), random_state=seed)
    imgs, masks, rows = [], [], []
    for i, r in enumerate(good.itertuples()):
        im, m = make_image(None, rng)
        imgs.append(im), masks.append(m)
        rows.append((f"IMG-G{i:05d}", r.die_uid, r.wafer_id, r.lot_id, "good"))
    for i, r in enumerate(bad.itertuples()):
        probs = SIGNATURE_DEFECTS.get(sig.get(r.wafer_id, "none"), SIGNATURE_DEFECTS["none"])
        kind = rng.choice(list(probs), p=np.array(list(probs.values())) / sum(probs.values()))
        im, m = make_image(kind, rng)
        imgs.append(im), masks.append(m)
        rows.append((f"IMG-D{i:05d}", r.die_uid, r.wafer_id, r.lot_id, kind))
    meta = pd.DataFrame(rows, columns=["image_id", "die_uid", "wafer_id", "lot_id", "defect_type"])
    # Half of the good images train the anomaly model; everything else is evaluation.
    meta["split"] = "eval"
    good_idx = np.flatnonzero(meta.defect_type == "good")
    meta.loc[good_idx[: len(good_idx) // 2], "split"] = "train"
    return DefectImageSet(np.stack(imgs), np.stack(masks), meta)


def save(ds: DefectImageSet, path: str) -> None:
    np.savez_compressed(path, images=ds.images, masks=ds.masks)
    ds.meta.to_csv(str(path).replace(".npz", "_meta.csv"), index=False)


def load(path: str) -> DefectImageSet:
    z = np.load(path)
    return DefectImageSet(z["images"], z["masks"], pd.read_csv(str(path).replace(".npz", "_meta.csv")))


def load_mvtec(category_dir: str, size: int = SIZE) -> DefectImageSet:
    """Load one MVTec AD category (e.g. ``.../mvtec_ad/grid``) into the same structure.

    MVTec AD is CC BY-NC-SA 4.0: fine for this non-commercial reference project.
    """
    from pathlib import Path

    from PIL import Image

    root = Path(category_dir)

    def _img(p):
        return np.asarray(Image.open(p).convert("L").resize((size, size)), dtype=np.float32) / 255.0

    imgs, masks, rows = [], [], []
    for p in sorted((root / "train" / "good").glob("*.png")):
        imgs.append(_img(p)), masks.append(np.zeros((size, size), bool))
        rows.append((f"train/{p.name}", None, None, None, "good", "train"))
    for d in sorted((root / "test").iterdir()):
        for p in sorted(d.glob("*.png")):
            imgs.append(_img(p))
            gt = root / "ground_truth" / d.name / (p.stem + "_mask.png")
            masks.append(_img(gt) > 0.5 if gt.exists() else np.zeros((size, size), bool))
            rows.append((f"test/{d.name}/{p.name}", None, None, None, d.name, "eval"))
    meta = pd.DataFrame(rows, columns=["image_id", "die_uid", "wafer_id", "lot_id", "defect_type", "split"])
    return DefectImageSet(np.stack(imgs), np.stack(masks), meta)
