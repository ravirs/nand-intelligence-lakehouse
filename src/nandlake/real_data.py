"""Run the project's models on public, real semiconductor and inspection datasets.

    nandlake-real --secom data/real/secom --mixedwm38 data/real/Wafer_Map_Datasets.npz \\
                  --mvtec data/real/mvtec --weights data/real/resnet18.safetensors

Every argument is optional; only the datasets given are run. Results go to
``--out`` (default ``data/real_results.json``). See ``docs/real-datasets.md`` for where to
download each dataset and how the results compare with the synthetic run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# MixedWM38 one-hot column order (Wang et al., 2020).
MIXEDWM38_CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]


# ------------------------------------------------------------------------------ SECOM
def secom_report(data_dir: str | Path, seed: int = 0) -> dict:
    """XGBoost on UCI SECOM, validated two ways.

    SECOM rows are in time order. A shuffled 5-fold split lets the model see the future,
    which flatters it; a time-ordered 70/30 holdout is what a fab would actually face.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from xgboost import XGBClassifier

    from nandlake.yield_intel.failure_model import load_secom

    d = Path(data_dir)
    X, y = load_secom(str(d / "secom.data"), str(d / "secom_labels.data"))
    X = X.loc[:, X.isna().mean() < 0.5]
    X = X.loc[:, X.std() > 0]

    def model(n_pos, n):
        return XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.5,
            scale_pos_weight=(n - n_pos) / max(n_pos, 1),
            random_state=seed,
        )

    cut = int(0.7 * len(X))
    m = model(y[:cut].sum(), cut).fit(X.iloc[:cut], y[:cut])
    p = m.predict_proba(X.iloc[cut:])[:, 1]
    time_split = {"roc_auc": roc_auc_score(y[cut:], p), "pr_auc": average_precision_score(y[cut:], p)}

    pcv = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        mm = model(y[tr].sum(), len(tr)).fit(X.iloc[tr], y[tr])
        pcv[te] = mm.predict_proba(X.iloc[te])[:, 1]
    shuffled = {"roc_auc": roc_auc_score(y, pcv), "pr_auc": average_precision_score(y, pcv)}
    return {
        "runs": len(y),
        "sensors_used": X.shape[1],
        "fail_rate": float(y.mean()),
        "time_ordered_holdout": {k: float(v) for k, v in time_split.items()},
        "shuffled_5fold": {k: float(v) for k, v in shuffled.items()},
    }


# ------------------------------------------------------------------------- wafer maps
def load_mixedwm38(npz_path: str | Path, single_only: bool = True):
    """MixedWM38 maps (52 x 52, 0 = off-wafer, 1 = pass, 2 = fail) and labels.

    With ``single_only`` only maps with zero or one pattern are kept, which map onto the
    WM-811K classes used by this project.
    """
    z = np.load(npz_path)
    X, L = z["arr_0"], z["arr_1"]
    n = L.sum(1)
    keep = np.flatnonzero(n <= 1) if single_only else np.arange(len(X))
    labels = ["none" if n[i] == 0 else MIXEDWM38_CLASSES[int(L[i].argmax())] for i in keep]
    return [X[i].astype(np.int8) for i in keep], labels


def wafer_map_report(npz_path: str | Path, seed: int = 0, n_synth: int = 400) -> dict:
    """Wafer-map classifiers tested on the same held-out real maps (30%).

    * trained on the generator's default synthetic maps
    * trained on synthetic maps from a ``MapProfile`` calibrated on summary statistics of
      the real training split (70%); no real map is used for training
    * trained on the real training split itself (the upper bound)
    """
    from dataclasses import asdict

    from sklearn.model_selection import train_test_split

    from nandlake.yield_intel import wafermaps as wm

    maps, labels = load_mixedwm38(npz_path)
    tr, te = train_test_split(np.arange(len(maps)), test_size=0.3, stratify=labels, random_state=seed)
    train_maps, train_labels = [maps[i] for i in tr], [labels[i] for i in tr]
    test_maps, test_labels = [maps[i] for i in te], [labels[i] for i in te]

    def score(ms, ls):
        r = wm.evaluate(test_labels, wm.predict(wm.train_classifier(ms, ls), test_maps))
        return {k: r[k] for k in ("accuracy", "macro_f1", "per_class_f1")}

    sm, sl = wm.synth_maps(n_synth, seed=1)
    profile = wm.calibrate_profile(train_maps, train_labels, seed=seed)
    cm_, cl = wm.synth_maps(n_synth, seed=1, profile=profile)

    def ring_profile(ms, ls):
        return {
            c: np.nanmean(
                [wm._ring_rates(m)[:5] for m, lab in zip(ms, ls, strict=True) if lab == c], axis=0
            ).tolist()
            for c in wm.CLASSES
            if c in ls
        }

    def fail_rate(ms, ls, c):
        v = [(m == 2).sum() / max((m > 0).sum(), 1) for m, lab in zip(ms, ls, strict=True) if lab == c]
        return float(np.mean(v)) if v else None

    return {
        "maps": len(maps),
        "test_maps": len(te),
        "trained_on_synthetic": score(sm, sl),
        "trained_on_calibrated_synthetic": score(cm_, cl),
        "trained_on_real": score(train_maps, train_labels),
        "profile": asdict(profile),
        "fail_rate_real": {c: fail_rate(maps, labels, c) for c in wm.CLASSES},
        "fail_rate_synthetic": {c: fail_rate(sm, sl, c) for c in wm.CLASSES},
        "ring_profile": {
            "real": ring_profile(train_maps, train_labels),
            "synthetic": ring_profile(sm, sl),
            "calibrated": ring_profile(cm_, cl),
        },
    }


# ------------------------------------------------------------------------------ MVTec
def mvtec_report(mvtec_dir: str | Path, categories: list[str], weights: str | Path | None) -> dict:
    """Hand-crafted PadimLite against pretrained-CNN PatchCore on MVTec AD categories."""
    from nandlake.defects import anomaly as an
    from nandlake.defects import images as di

    out = {}
    for c in categories:
        ds = di.load_mvtec(str(Path(mvtec_dir) / c), size=64)
        m = ds.meta
        tr = (m.split == "train").to_numpy()
        g = np.flatnonzero(tr)
        h = len(g) * 3 // 4
        isd = (m.defect_type != "good").to_numpy()
        model = an.PadimLite.fit(ds.images[g[:h]], ds.images[g[h:]], q=0.998)
        lite = an.segmentation_metrics(model, ds.images[~tr], ds.masks[~tr], isd[~tr])
        out[c] = {"padim_lite": {k: lite[k] for k in ("image_auroc", "pixel_auroc")}}
        if weights:
            from nandlake.defects.patchcore import evaluate_mvtec_category

            out[c]["patchcore_resnet18"] = evaluate_mvtec_category(Path(mvtec_dir) / c, weights)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the models on public real datasets.")
    ap.add_argument("--secom", help="folder with secom.data and secom_labels.data")
    ap.add_argument("--mixedwm38", help="path to Wafer_Map_Datasets.npz")
    ap.add_argument("--mvtec", help="folder with extracted MVTec AD categories")
    ap.add_argument("--categories", default="grid,tile,leather")
    ap.add_argument("--weights", help="ResNet-18 safetensors for PatchCore (optional)")
    ap.add_argument("--out", default="data/real_results.json")
    a = ap.parse_args(argv)
    res: dict = {}
    if a.secom:
        res["secom"] = secom_report(a.secom)
        print("SECOM", json.dumps(res["secom"], indent=1))
    if a.mixedwm38:
        res["wafer_maps"] = wafer_map_report(a.mixedwm38)
        print(
            "MixedWM38",
            {k: res["wafer_maps"][k]["macro_f1"] for k in ("trained_on_synthetic", "trained_on_real")},
        )
    if a.mvtec:
        res["mvtec"] = mvtec_report(a.mvtec, a.categories.split(","), a.weights)
        print("MVTec", json.dumps(res["mvtec"], indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("Saved", a.out)


if __name__ == "__main__":
    main()
