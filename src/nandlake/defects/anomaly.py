"""Unsupervised defect segmentation and defect embeddings for similarity search.

Segmentation follows the PaDiM idea without a deep backbone: every pixel of an aligned
good image is described by a small filter-bank feature vector; a per-pixel mean and a
shared covariance are fitted on good images only; the anomaly map is the Mahalanobis
distance of each pixel's features. Pixels above a threshold calibrated on held-out good
images form the predicted defect mask. No defect labels are used to train it.

Embeddings describe the anomalous region (shape, orientation, contrast, texture) so
that a nearest-neighbour index can answer "show me past defects that look like this".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from nandlake.defects.images import PERIOD


def pixel_features(img: np.ndarray) -> np.ndarray:
    """(H, W, F) filter-bank features."""
    g1 = ndimage.gaussian_filter(img, 1.0)
    g2 = ndimage.gaussian_filter(img, 2.0)
    gy, gx = np.gradient(g1)
    log = ndimage.gaussian_laplace(img, 1.5)
    # Deviation from the periodic pattern: compare each pixel with one period left/right.
    periodic = img - 0.5 * (np.roll(img, PERIOD, axis=1) + np.roll(img, -PERIOD, axis=1))
    vert = img - 0.5 * (np.roll(img, 3, axis=0) + np.roll(img, -3, axis=0))
    return np.stack(
        [
            img,
            g1,
            g2,
            gx,
            gy,
            log,
            ndimage.gaussian_filter(periodic, 0.8),
            ndimage.gaussian_filter(vert, 0.8),
        ],
        axis=-1,
    )


@dataclass
class PadimLite:
    mean: np.ndarray  # (H, W, F)
    inv_cov: np.ndarray  # (F, F)
    threshold: float = 0.0

    @classmethod
    def fit(cls, good_images: np.ndarray, calib_images: np.ndarray | None = None, q: float = 0.999):
        feats = np.stack([pixel_features(im) for im in good_images])
        mean = feats.mean(axis=0)
        resid = (feats - mean).reshape(-1, feats.shape[-1])
        cov = np.cov(resid, rowvar=False) + 1e-4 * np.eye(feats.shape[-1])
        model = cls(mean, np.linalg.inv(cov))
        calib = calib_images if calib_images is not None else good_images
        model.threshold = float(np.quantile(np.stack([model.score_map(im) for im in calib]), q))
        return model

    def score_map(self, img: np.ndarray) -> np.ndarray:
        d = pixel_features(img) - self.mean
        m = np.einsum("hwf,fg,hwg->hw", d, self.inv_cov, d)
        return ndimage.gaussian_filter(np.sqrt(np.maximum(m, 0)), 1.0)

    def segment(self, img: np.ndarray, rel: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
        """Pixels above the calibrated threshold and above ``rel`` of the image's peak score.

        The relative cut removes the faint echoes that the periodic-pattern feature leaves
        one pitch to either side of a defect.
        """
        s = self.score_map(img)
        mask = (s > self.threshold) & (s > rel * s.max())
        mask = ndimage.binary_opening(mask, iterations=1) | (mask & (s > 0.8 * s.max()))
        return s, mask


def segmentation_metrics(model: PadimLite, images, masks, is_defect) -> dict:
    from sklearn.metrics import roc_auc_score

    scores, pix_s, pix_y, ious = [], [], [], []
    for im, gt, bad in zip(images, masks, is_defect, strict=True):
        s, pred = model.segment(im)
        scores.append(s.max())
        pix_s.append(s.ravel()[::4]), pix_y.append(gt.ravel()[::4])
        if bad and gt.any():
            ious.append((pred & gt).sum() / max((pred | gt).sum(), 1))
    return {
        "image_auroc": float(roc_auc_score(is_defect, scores)),
        "pixel_auroc": float(roc_auc_score(np.concatenate(pix_y), np.concatenate(pix_s))),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "threshold": model.threshold,
    }


# ------------------------------------------------------------------------- embeddings
def _orientation_hist(patch: np.ndarray, cells: int = 3, bins: int = 8) -> np.ndarray:
    gy, gx = np.gradient(ndimage.gaussian_filter(patch, 0.8))
    mag, ang = np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), np.pi)
    h, w = patch.shape
    out = []
    for i in range(cells):
        for j in range(cells):
            sl = (slice(i * h // cells, (i + 1) * h // cells), slice(j * w // cells, (j + 1) * w // cells))
            hist, _ = np.histogram(ang[sl], bins=bins, range=(0, np.pi), weights=mag[sl])
            out.append(hist)
    v = np.concatenate(out)
    return v / (np.linalg.norm(v) + 1e-9)


def region_embedding(
    img: np.ndarray, score: np.ndarray, mask: np.ndarray, mean_img: np.ndarray
) -> np.ndarray:
    """Shape, contrast and texture descriptor of the anomalous region."""
    if not mask.any():
        mask = score >= np.quantile(score, 0.99)
    lab, n = ndimage.label(mask)
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    region = lab == (1 + int(np.argmax(sizes)))
    ys, xs = np.nonzero(region)
    area = region.sum() / region.size
    if len(xs) > 2:
        cov = np.cov(np.stack([xs, ys]))
        ev, evec = np.linalg.eigh(cov)
        elong = np.sqrt(ev[1] / max(ev[0], 1e-3))
        orient = np.arctan2(evec[1, 1], evec[0, 1])
    else:
        elong, orient = 1.0, 0.0
    bbox_fill = region.sum() / ((np.ptp(xs) + 1) * (np.ptp(ys) + 1))
    diff = (img - mean_img)[region]
    contrast = [diff.mean(), diff.std(), np.abs(diff).max()]
    # Texture around the defect, centred crop of 24 x 24.
    cy, cx = int(ys.mean()), int(xs.mean())
    pad = np.pad(img - mean_img, 12, mode="reflect")
    crop = pad[cy : cy + 24, cx : cx + 24]
    shape = [
        np.log(area + 1e-4),
        np.log(elong),
        np.sin(2 * orient),
        np.cos(2 * orient),
        bbox_fill,
        np.log(n + 1),
        np.log(float(sizes.max()) + 1),
    ]
    return np.concatenate([np.array(shape) * 1.0, np.array(contrast) * 3.0, _orientation_hist(crop)])


class DefectIndex:
    """Standardised embeddings + cosine nearest-neighbour search."""

    def __init__(self, vectors: np.ndarray, ids: list[str]):
        from sklearn.neighbors import NearestNeighbors

        self.mu, self.sd = vectors.mean(0), vectors.std(0) + 1e-6
        z = self._norm(vectors)
        self.ids = list(ids)
        self.nn = NearestNeighbors(metric="cosine").fit(z)
        self.z = z

    def _norm(self, v):
        return (v - self.mu) / self.sd

    def query(self, vector: np.ndarray, k: int = 5, exclude: str | None = None) -> list[tuple[str, float]]:
        dist, idx = self.nn.kneighbors(self._norm(vector[None]), n_neighbors=min(k + 1, len(self.ids)))
        out = [
            (self.ids[i], 1 - float(d))
            for d, i in zip(dist[0], idx[0], strict=True)
            if self.ids[i] != exclude
        ]
        return out[:k]


def precision_at_k(index: DefectIndex, vectors: np.ndarray, labels: list[str], k: int = 5) -> float:
    lab = dict(zip(index.ids, labels, strict=True))
    hits = []
    for v, i in zip(vectors, index.ids, strict=True):
        res = index.query(v, k=k, exclude=i)
        hits.append(np.mean([lab[j] == lab[i] for j, _ in res]))
    return float(np.mean(hits))
