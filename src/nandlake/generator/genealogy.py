"""Manufacturing genealogy: lots, wafers, the die grid and package assembly.

The MES (manufacturing execution system) view of the world. ATE records only carry
lot, wafer and die coordinates, so analytics must join back to these tables to see
which tools and recipes a die went through.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from nandlake.config import GeneratorConfig, WaferConfig


def die_grid(wafer: WaferConfig) -> pd.DataFrame:
    """All die positions fully inside the usable wafer area.

    Returns die_x, die_y (integer grid coordinates, origin near wafer centre), the die
    centre in mm, and its normalised radius r (0 at centre, 1 at the edge exclusion).
    """
    usable_r = wafer.diameter_mm / 2 - wafer.edge_exclusion_mm
    w, h = wafer.die_width_mm, wafer.die_height_mm
    nx = int(np.ceil(usable_r / w)) + 1
    ny = int(np.ceil(usable_r / h)) + 1
    xs, ys = np.meshgrid(np.arange(-nx, nx), np.arange(-ny, ny))
    xs, ys = xs.ravel(), ys.ravel()
    # A die is kept when all four corners are inside the usable circle.
    x0, y0 = xs * w, ys * h
    corners = [(x0, y0), (x0 + w, y0), (x0, y0 + h), (x0 + w, y0 + h)]
    inside = np.ones_like(xs, dtype=bool)
    for cx, cy in corners:
        inside &= cx**2 + cy**2 <= usable_r**2
    cx_mm = x0[inside] + w / 2
    cy_mm = y0[inside] + h / 2
    grid = pd.DataFrame(
        {
            "die_x": xs[inside] - xs[inside].min(),
            "die_y": ys[inside] - ys[inside].min(),
            "x_mm": cx_mm,
            "y_mm": cy_mm,
        }
    )
    grid["r_norm"] = np.sqrt(grid.x_mm**2 + grid.y_mm**2) / usable_r
    grid["theta"] = np.arctan2(grid.y_mm, grid.x_mm)
    return grid.sort_values(["die_y", "die_x"]).reset_index(drop=True)


def make_lots(cfg: GeneratorConfig, rng: np.random.Generator) -> pd.DataFrame:
    products = cfg.fab.products
    weights = np.array([p.weight for p in products])
    weights = weights / weights.sum()
    start = datetime.combine(cfg.start_date, datetime.min.time())
    rows = []
    for i in range(cfg.fab.n_lots):
        product = products[rng.choice(len(products), p=weights)]
        fab_out = start + timedelta(days=int(i * 1.5), hours=int(rng.integers(0, 24)))
        rows.append(
            {
                "lot_id": f"L{cfg.start_date:%y}{i + 1:04d}",
                "product": product.name,
                "fab": "FAB-SYN-1",
                "process_node": "3D-NAND-2xxL",
                "fab_out_ts": fab_out,
                "anneal_excursion": bool(rng.random() < cfg.fab.anneal_excursion_lot_rate),
                # Lot-to-lot process shift, in units of process sigma.
                "lot_shift": float(rng.normal(0, 0.5)),
            }
        )
    return pd.DataFrame(rows)


def make_wafers(cfg: GeneratorConfig, lots: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    tools = cfg.fab.process_tools
    sig_names = list(cfg.wafer.signature_weights)
    sig_p = np.array(list(cfg.wafer.signature_weights.values()))
    sig_p = sig_p / sig_p.sum()
    rows = []
    for lot in lots.itertuples():
        # A lot runs through one depo tool but wafers are split across litho and etch.
        depo = rng.choice(tools.depo)
        for slot in range(1, cfg.fab.wafers_per_lot + 1):
            etch = rng.choice(tools.etch)
            rows.append(
                {
                    "wafer_id": f"{lot.lot_id}-W{slot:02d}",
                    "lot_id": lot.lot_id,
                    "slot": slot,
                    "litho_tool": rng.choice(tools.litho),
                    "etch_chamber": etch,
                    "depo_tool": depo,
                    "spatial_signature": sig_names[rng.choice(len(sig_names), p=sig_p)],
                    # How far the drifting chamber had drifted when this wafer went through it.
                    "etch_drift": float(rng.uniform(0.6, 1.4))
                    if etch == cfg.fab.drifting_etch_chamber
                    else 0.0,
                }
            )
    return pd.DataFrame(rows)


def assemble_packages(
    dies: pd.DataFrame, lots: pd.DataFrame, cfg: GeneratorConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """Stack good dies (passed wafer sort) from the same lot into multi-die packages.

    Returns a die -> package mapping with assembly metadata.
    """
    per_pkg = {p.name: p.dies_per_package for p in cfg.fab.products}
    out = []
    for lot_id, grp in dies.groupby("lot_id", sort=True):
        product = lots.loc[lots.lot_id == lot_id, "product"].iloc[0]
        n = per_pkg[product]
        order = rng.permutation(len(grp))
        g = grp.iloc[order]
        n_full = (len(g) // n) * n
        g = g.iloc[:n_full]  # leftover dies wait for a later build and are not shipped
        pkg_idx = np.arange(n_full) // n
        out.append(
            pd.DataFrame(
                {
                    "die_uid": g.die_uid.to_numpy(),
                    "package_id": [f"P{lot_id[1:]}-{k:05d}" for k in pkg_idx],
                    "stack_position": np.arange(n_full) % n,
                    "assembly_site": rng.choice(["ASM-PEN", "ASM-KUL"]),
                }
            )
        )
    if not out:
        return pd.DataFrame(columns=["die_uid", "package_id", "stack_position", "assembly_site"])
    return pd.concat(out, ignore_index=True)
