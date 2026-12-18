"""Yield commonality analysis: which equipment, tester or product explains yield loss.

For every factor (litho tool, etch chamber, depo tool, WS1 tester, product) and every
fail bin, it compares the bin's fail rate across the factor's levels and tests whether
the difference is significant. Wafer-level factors are compared on per-wafer rates
(Kruskal-Wallis), testers on dies (chi-square), because testers change within a lot.
The output keeps the strongest bin per factor and ranks factors by excess fail rate on
their worst level, so an engineer sees the most suspicious factor first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from nandlake.generator.ate import BIN_NAMES

WAFER_FACTORS = ["litho_tool", "etch_chamber", "depo_tool", "product"]
DIE_FACTORS = ["ws1_tester_id"]
# Which bin column a factor can influence: testers only see their own insertion.
BIN_COLUMN = {"ws1_tester_id": "ws1_bin"}


def _test(unit: pd.DataFrame, factor: str, col: str, die_level: bool) -> float:
    if die_level:
        t = unit.groupby(factor)[col].agg(["sum", "count"])
        table = np.c_[t["sum"], t["count"] - t["sum"]]
        if (table.sum(axis=0) == 0).any():
            return 1.0
        return float(stats.chi2_contingency(table)[1])
    groups = [g[col].to_numpy() for _, g in unit.groupby(factor)]
    if all(np.allclose(g, groups[0][0]) for g in groups):
        return 1.0
    return float(stats.kruskal(*groups).pvalue)


def commonality_by_bin(dies: pd.DataFrame) -> pd.DataFrame:
    """Every factor x bin x level: fail rate, excess over the other levels, p-value."""
    rows = []
    for factor in WAFER_FACTORS + DIE_FACTORS:
        if factor not in dies or dies[factor].nunique() < 2:
            continue
        bin_col = BIN_COLUMN.get(factor, "final_bin")
        die_level = factor in DIE_FACTORS
        for b, name in BIN_NAMES.items():
            if b == 1:
                continue
            d = dies[[factor, "wafer_id", bin_col]].copy()
            d["fail"] = (d[bin_col] == b).astype(float)
            if d.fail.sum() == 0:
                continue
            unit = d if die_level else d.groupby(["wafer_id", factor], as_index=False).fail.mean()
            p = _test(unit, factor, "fail", die_level)
            rates = d.groupby(factor).fail.mean()
            for level, rate in rates.items():
                others = d.loc[d[factor] != level, "fail"].mean()
                rows.append(
                    {
                        "factor": factor,
                        "bin": name,
                        "level": level,
                        "fail_rate": float(rate),
                        "others_rate": float(others),
                        "excess": float(rate - others),
                        "p_value": p,
                    }
                )
    return pd.DataFrame(rows)


def commonality(dies: pd.DataFrame, alpha: float = 1e-3) -> pd.DataFrame:
    """One row per factor: its most suspicious level and bin, ranked by excess fail rate."""
    full = commonality_by_bin(dies)
    best = full.sort_values("excess", ascending=False).groupby("factor").head(1)
    best = best.assign(
        significant=best.p_value < alpha, ratio=best.fail_rate / best.others_rate.clip(lower=1e-6)
    )
    yields = {}
    for f in best.factor:
        y = dies.groupby(f).shipped.mean()
        yields[f] = (float(y.min()), float(y.max()))
    best["final_yield_range"] = best.factor.map(yields)
    return best.sort_values(["significant", "excess"], ascending=False).reset_index(drop=True)


def yield_by(dies: pd.DataFrame, factor: str) -> pd.DataFrame:
    return (
        dies.groupby(factor)
        .agg(
            dies=("die_uid", "count"),
            ws1_yield=("ws1_bin", lambda s: (s == 1).mean()),
            final_yield=("shipped", "mean"),
        )
        .reset_index()
    )


def radial_profile(dies_with_pos: pd.DataFrame, by: str | None = None, bins: int = 10) -> pd.DataFrame:
    """Final yield by normalised radius ring, optionally split by a factor."""
    d = dies_with_pos.copy()
    d["ring"] = np.minimum((d.r_norm * bins).astype(int), bins - 1)
    keys = ["ring"] + ([by] if by else [])
    return d.groupby(keys).agg(final_yield=("shipped", "mean"), dies=("die_uid", "count")).reset_index()
