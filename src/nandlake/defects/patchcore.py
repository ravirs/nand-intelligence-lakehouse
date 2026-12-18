"""PatchCore-style anomaly segmentation with a pretrained CNN backbone (optional extra).

The hand-crafted ``PadimLite`` model works on aligned, periodic NAND array images, where
per-position statistics make sense. Real inspection images and the MVTec AD textures are
not aligned, so this model follows PatchCore (Roth et al., 2022):

1. Mid-level features (``layer2`` and ``layer3``) of an ImageNet-pretrained ResNet-18,
   upsampled to one grid and smoothed with a 3x3 average.
2. A memory bank of every patch feature from defect-free training images.
3. The anomaly score of a test patch is its distance to the nearest bank entry; the image
   score is the maximum of the smoothed score map.

Needs ``pip install -e ".[cnn]"`` and weights in safetensors format, for example
``timm/resnet18.a1_in1k`` ``model.safetensors`` from Hugging Face.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

IMG = 224
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


class PatchCore:
    def __init__(self, weights: str | Path, max_bank: int = 400_000, seed: int = 0):
        import timm
        import torch
        from safetensors.torch import load_file

        self.torch = torch
        self.net = timm.create_model("resnet18", pretrained=False, features_only=True, out_indices=(2, 3))
        self.net.load_state_dict(load_file(str(weights)), strict=False)
        self.net.eval()
        self.mean = torch.tensor(_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(_STD).view(1, 3, 1, 1)
        self.max_bank, self.seed = max_bank, seed
        self.bank = None

    def _load(self, path: Path):
        from PIL import Image

        a = np.asarray(Image.open(path).convert("RGB").resize((IMG, IMG)), dtype=np.float32) / 255.0
        return self.torch.from_numpy(a).permute(2, 0, 1)

    def features(self, paths: list[Path], batch: int = 32):
        torch, F = self.torch, self.torch.nn.functional
        out = []
        with torch.no_grad():
            for i in range(0, len(paths), batch):
                x = torch.stack([self._load(p) for p in paths[i : i + batch]])
                f2, f3 = self.net((x - self.mean) / self.std)
                f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear")
                out.append(F.avg_pool2d(torch.cat([f2, f3], 1), 3, 1, 1))
        return torch.cat(out)  # (N, C, 28, 28)

    def fit(self, good_paths: list[Path]) -> PatchCore:
        f = self.features(good_paths)
        bank = f.permute(0, 2, 3, 1).reshape(-1, f.shape[1])
        if len(bank) > self.max_bank:
            g = self.torch.Generator().manual_seed(self.seed)
            bank = bank[self.torch.randperm(len(bank), generator=g)[: self.max_bank]]
        self.bank = bank
        return self

    def score_maps(self, paths: list[Path]) -> np.ndarray:
        F = self.torch.nn.functional
        f = self.features(paths)
        maps = []
        for x in f:
            q = x.permute(1, 2, 0).reshape(-1, x.shape[0])
            d = self.torch.cdist(q, self.bank).min(1).values.reshape(1, 1, *x.shape[-2:])
            up = F.interpolate(d, size=IMG, mode="bilinear")[0, 0].numpy()
            maps.append(ndimage.gaussian_filter(up, 4))
        return np.stack(maps)


def evaluate_mvtec_category(category_dir: str | Path, weights: str | Path) -> dict:
    """Image and pixel AUROC of PatchCore on one MVTec AD category."""
    from PIL import Image
    from sklearn.metrics import roc_auc_score

    root = Path(category_dir)
    train = sorted((root / "train" / "good").glob("*.png"))
    test = [(p, d.name) for d in sorted((root / "test").iterdir()) for p in sorted(d.glob("*.png"))]
    model = PatchCore(weights).fit(train)
    s = model.score_maps([p for p, _ in test])
    y = np.array([kind != "good" for _, kind in test])

    def mask(p, kind):
        if kind == "good":
            return np.zeros((IMG, IMG), bool)
        m = Image.open(root / "ground_truth" / kind / (p.stem + "_mask.png")).resize((IMG, IMG))
        return np.asarray(m) > 127

    gt = np.stack([mask(p, k) for p, k in test])
    return {
        "image_auroc": float(roc_auc_score(y, s.reshape(len(s), -1).max(1))),
        "pixel_auroc": float(roc_auc_score(gt.ravel()[::5], s.ravel()[::5])),
        "n_train": len(train),
        "n_test": len(test),
    }
