"""Static figures for the demo site (PNG, light surface, validated palette slots 1-3)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]  # slots 1-3: validated all-pairs
NEUTRAL = "#9c9c9c"
PASS_DIE = "#dcdcdc"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "text.color": TEXT,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "lines.linewidth": 2,
    }
)


def _save(fig, path: Path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def wafer_gallery(maps_npz: Path, preds: pd.DataFrame, path: Path):
    z = np.load(maps_npz, allow_pickle=True)
    ids, maps = list(z["ids"]), z["maps"]
    classes = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
    p = preds.set_index("wafer_id")
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.4))
    for ax, cls in zip(axes.ravel(), classes + [None], strict=True):
        ax.axis("off")
        if cls is None:
            continue
        cand = p[(p.true == cls) & (p.predicted == cls)]
        if cand.empty:
            cand = p[p.true == cls]
        if cand.empty:
            continue
        wid = cand.index[0]
        m = maps[ids.index(wid)]
        rgb = np.ones(m.shape + (3,))
        rgb[m == 1] = matplotlib.colors.to_rgb(PASS_DIE)
        rgb[m == 2] = matplotlib.colors.to_rgb(SERIES[0])
        ax.imshow(rgb, interpolation="nearest")
        ax.set_title(f"{cls}\npredicted: {cand.loc[wid, 'predicted']}", fontsize=9, loc="center")
    fig.suptitle(
        "WS1 wafer maps from the lakehouse, one per signature (blue = failing die)",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    _save(fig, path)


def radial_by_etch(radial: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (ch, g) in enumerate(radial.groupby("etch_chamber")):
        g = g.sort_values("ring")
        x = (g.ring + 0.5) / g.ring.max() if g.ring.max() else g.ring
        ax.plot(x, 100 * g.final_yield, color=SERIES[i], marker="o", markersize=4)
        ax.annotate(
            ch,
            (x.iloc[-1], 100 * g.final_yield.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=9,
        )
    ax.set_xlabel("Normalised wafer radius (0 = centre, 1 = edge)")
    ax.set_ylabel("Final yield (%)")
    ax.set_title("Yield by radius and etch chamber: ETCH-C loses the wafer edge")
    ax.set_xlim(0, 1.15)
    _save(fig, path)


def capture_curve(scores: pd.DataFrame, path: Path):
    y = scores.field_fail.astype(int).to_numpy()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for col, label, color, ls in [
        ("risk", "XGBoost escape model", SERIES[0], "-"),
        ("baseline_margin", "Margin-to-limit heuristic", NEUTRAL, "--"),
    ]:
        order = np.argsort(-scores[col].to_numpy())
        caught = np.cumsum(y[order]) / max(y.sum(), 1)
        frac = np.arange(1, len(y) + 1) / len(y)
        ax.plot(100 * frac, 100 * caught, color=color, linestyle=ls)
        k = int(0.05 * len(y))
        ax.annotate(
            f"{label}: {100 * caught[k]:.0f}% at 5%",
            (5, 100 * caught[k]),
            xytext=(8, -4 if ls == "-" else -12),
            textcoords="offset points",
            fontsize=9,
            color=TEXT,
        )
    ax.plot([0, 100], [0, 100], color=GRID, linewidth=1)
    ax.set_xlim(0, 30)
    ax.set_xlabel("Shipped dies screened, riskiest first (%)")
    ax.set_ylabel("Field failures caught (%)")
    ax.set_title("Escape screening on held-out lots")
    _save(fig, path)


def adaptive_frontier(frontier: pd.DataFrame, op: dict, path: Path):
    f = frontier[frontier.skip_rate <= 0.9]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(f.time_saved_pct, f.dppm_increase, color=SERIES[0], marker="o", markersize=4)
    ax.plot(f.time_saved_pct, f.random_dppm_increase, color=SERIES[1], marker="o", markersize=4)
    ax.annotate(
        "Skip low-risk dies (model)",
        (f.time_saved_pct.iloc[-1], f.dppm_increase.iloc[-1]),
        xytext=(-10, 10),
        textcoords="offset points",
        ha="right",
        fontsize=9,
    )
    ax.annotate(
        "Skip at random",
        (f.time_saved_pct.iloc[-3], f.random_dppm_increase.iloc[-3]),
        xytext=(-10, 6),
        textcoords="offset points",
        ha="right",
        fontsize=9,
    )
    ax.scatter(
        [op["time_saved_pct"]],
        [op["dppm_increase"]],
        s=80,
        color=SERIES[0],
        edgecolor=SURFACE,
        linewidth=2,
        zorder=5,
    )
    ax.annotate(
        f"Operating point: {op['time_saved_pct']:.0f}% time saved, +{op['dppm_increase']:.0f} DPPM",
        (op["time_saved_pct"], op["dppm_increase"]),
        xytext=(30, -28),
        textcoords="offset points",
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": TEXT_2},
    )
    ax.set_yscale("symlog", linthresh=100)
    ax.set_xlabel("Test time saved (%)")
    ax.set_ylabel("Expected DPPM increase")
    ax.set_title("Adaptive test: test-time savings against outgoing quality")
    _save(fig, path)


def defect_gallery(images_npz: Path, meta: pd.DataFrame, pred_npz: Path, path: Path):
    z = np.load(images_npz)
    pz = np.load(pred_npz)
    pred = dict(zip(pz["idx"].tolist(), pz["masks"], strict=True))
    types = ["particle", "scratch", "bridge", "missing_pattern", "stain"]
    fig, axes = plt.subplots(3, 5, figsize=(9, 6.2), layout="constrained")
    for j, t in enumerate(types):
        idx = [i for i in np.flatnonzero((meta.defect_type == t).to_numpy()) if i in pred]
        if not idx:
            continue
        i = idx[0]
        img, gt, pm = z["images"][i], z["masks"][i], pred[i]
        for r, (title, mask, color) in enumerate(
            [
                (t.replace("_", " "), None, None),
                ("ground truth", gt, SERIES[1]),
                ("predicted (unsupervised)", pm, SERIES[0]),
            ]
        ):
            ax = axes[r, j]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            if mask is not None and mask.any():
                ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=1.5)
            ax.set_title(title, fontsize=9, loc="center")
            ax.axis("off")
    fig.suptitle("Synthetic inspection images: defect masks found without defect labels", fontweight="bold")
    _save(fig, path)


def commonality_bars(com: pd.DataFrame, path: Path):
    c = com.sort_values("ratio")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    labels = [f"{r.factor} = {r.level}\n({r.bin})" for r in c.itertuples()]
    colors = [SERIES[0] if s else NEUTRAL for s in c.significant]
    ax.barh(labels, c.ratio, color=colors, height=0.55)
    for y, r in enumerate(c.itertuples()):
        ax.annotate(
            f"{r.ratio:.1f}x" + ("" if r.significant else "  (not significant)"),
            (r.ratio, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    ax.axvline(1, color=TEXT_2, linewidth=1)
    ax.set_xlabel("Fail rate on worst level vs other levels")
    ax.set_title("Commonality: which equipment explains the fails")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def calibration_profiles(ring_profile: dict, path: Path):
    """Radial fail-rate profile per pattern class: real, default synthetic, calibrated synthetic."""
    classes = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Scratch", "Random", "Near-full"]
    series = [
        ("Real MixedWM38", "real", SERIES[0]),
        ("Synthetic (default)", "synthetic", SERIES[1]),
        ("Synthetic (calibrated)", "calibrated", SERIES[2]),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.6), sharex=True, sharey=True)
    x = (np.arange(5) + 0.5) / 5
    for ax, c in zip(axes.ravel(), classes, strict=True):
        for label, key, color in series:
            y = ring_profile[key].get(c)
            if y is not None:
                ax.plot(
                    x, 100 * np.asarray(y), color=color, marker="o", markersize=3, linewidth=2, label=label
                )
        ax.set_title(c, fontsize=10, loc="left")
        ax.set_ylim(0, 100)
    for ax in axes[1]:
        ax.set_xlabel("Wafer radius")
    for ax in axes[:, 0]:
        ax.set_ylabel("Fail rate (%)")
    h, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, labels, loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(0.0, 1.04))
    fig.suptitle(
        "Radial fail profile by pattern: calibration closes the synthetic-to-real gap",
        x=0.0,
        y=1.1,
        ha="left",
        fontweight="bold",
    )
    _save(fig, path)


def build_all(results_dir: Path, assets: Path, results: dict) -> dict[str, str]:
    assets.mkdir(parents=True, exist_ok=True)
    t = results_dir / "tables"
    figs = {
        "wafers": "wafer_maps.png",
        "radial": "radial_by_etch.png",
        "capture": "escape_capture.png",
        "frontier": "adaptive_frontier.png",
        "defects": "defect_gallery.png",
        "commonality": "commonality.png",
    }
    wafer_gallery(
        results_dir / "wafer_maps.npz", pd.read_csv(t / "wafer_predictions.csv"), assets / figs["wafers"]
    )
    radial_by_etch(pd.read_csv(t / "radial_by_etch.csv"), assets / figs["radial"])
    capture_curve(pd.read_csv(t / "escape_scores.csv"), assets / figs["capture"])
    adaptive_frontier(
        pd.read_csv(t / "adaptive_frontier.csv"),
        results["module3"]["operating_point"],
        assets / figs["frontier"],
    )
    defect_gallery(
        results_dir / "defects" / "images.npz",
        pd.read_csv(results_dir / "defects" / "images_meta.csv"),
        results_dir / "defects" / "pred_masks.npz",
        assets / figs["defects"],
    )
    commonality_bars(pd.read_csv(t / "commonality.csv"), assets / figs["commonality"])
    return figs
