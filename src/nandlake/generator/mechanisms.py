"""Latent physical state of each die: spatial signatures and failure-mechanism severities.

Nothing here is observed directly by test. The ATE module turns these latent
severities into noisy parametric measurements, and the truth tables keep them so
models can be evaluated honestly. Severity is dimensionless: around 1.0 is where a
die starts to fail the matching test, but measurement noise blurs that line, which
is what creates both overkill and test escapes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MECHANISMS = (
    "gross_defect",  # particle / scratch: opens and shorts
    "wl_leakage",  # word-line to word-line leakage: standby current, bad blocks
    "slow_program",  # litho CD variation: long program time, wide Vt
    "retention",  # tunnel-oxide weakness: charge loss after bake
    "read_disturb",  # susceptibility to neighbour-read disturb
    "endurance",  # oxide trap generation under program/erase cycling
)

# Mechanisms that test only sees at later insertions or never fully: these drive escapes.
LATENT_RELIABILITY = ("retention", "read_disturb", "endurance", "wl_leakage")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def signature_field(
    name: str, grid: pd.DataFrame, rng: np.random.Generator, scale: float = 1.0
) -> np.ndarray:
    """Defect intensity in [0, 1] for each die of a wafer with the given spatial signature.

    ``scale`` widens (> 1) or narrows the pattern; 1.0 is the generator's default physics.
    """
    r = grid.r_norm.to_numpy()
    th = grid.theta.to_numpy()
    x = grid.x_mm.to_numpy() / grid.x_mm.abs().max()
    y = grid.y_mm.to_numpy() / grid.y_mm.abs().max()
    n = len(grid)
    if name == "none":
        return np.zeros(n)
    if name == "Edge-Ring":
        return _sigmoid((r - (1 - 0.14 * scale)) / 0.035)
    if name == "Edge-Loc":
        th0 = rng.uniform(-np.pi, np.pi)
        dth = np.angle(np.exp(1j * (th - th0)))
        return _sigmoid((r - 0.78) / 0.05) * np.exp(-((dth / (0.45 * scale)) ** 2))
    if name == "Center":
        return np.exp(-((r / (scale * rng.uniform(0.22, 0.32))) ** 2))
    if name == "Donut":
        return np.exp(-(((r - rng.uniform(0.45, 0.6)) / (0.09 * scale)) ** 2))
    if name == "Loc":
        rr, tt = rng.uniform(0.2, 0.7), rng.uniform(-np.pi, np.pi)
        bx, by = rr * np.cos(tt), rr * np.sin(tt)
        return np.exp(-(((x - bx) ** 2 + (y - by) ** 2) / (2 * (0.11 * scale) ** 2)))
    if name == "Scratch":
        # A short arc-free line segment: distance from each die to the segment.
        p0 = rng.uniform(-0.6, 0.6, size=2)
        ang = rng.uniform(0, np.pi)
        length = rng.uniform(0.6, 1.2)
        d = np.array([np.cos(ang), np.sin(ang)])
        rel = np.stack([x - p0[0], y - p0[1]], axis=1)
        t = np.clip(rel @ d, 0, length)
        dist = np.linalg.norm(rel - np.outer(t, d), axis=1)
        return (dist < 0.035 * scale).astype(float)
    if name == "Random":
        return (rng.random(n) < 0.12).astype(float)
    if name == "Near-full":
        return np.clip(0.75 + rng.normal(0, 0.1, n), 0, 1)
    raise ValueError(f"unknown spatial signature {name!r}")


def die_severities(
    grid: pd.DataFrame,
    wafer: dict,
    lot: dict,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Severity of every mechanism for every die on one wafer.

    Returns (severities, field) where field is the wafer's spatial defect intensity.
    """
    n = len(grid)
    r = grid.r_norm.to_numpy()
    field = signature_field(wafer["spatial_signature"], grid, rng)
    shift = lot["lot_shift"]

    # Gross defects: Poisson-like kill probability rising steeply with the signature field.
    p_gross = 0.006 + 0.85 * field
    gross = (rng.random(n) < p_gross).astype(float) * rng.uniform(1.5, 4.0, n)

    # Word-line leakage: mostly random, partly co-located with the signature (same particles).
    wl = rng.gamma(1.2, 0.16, n) + 0.9 * field * rng.random(n) + 0.05 * max(shift, 0)

    # Slow program: litho focus/CD gradient from centre to edge; LITH-03 has the worst one.
    grad = {"LITH-01": 0.25, "LITH-02": 0.35, "LITH-03": 0.85}.get(wafer["litho_tool"], 0.3)
    slow = np.clip(rng.normal(0.25 + grad * r**3 + 0.1 * shift, 0.13, n), 0, None)

    # Retention: the drifting etch chamber thins tunnel oxide near the wafer edge.
    edge = _sigmoid((r - 0.72) / 0.06)
    ret = rng.gamma(1.5, 0.14, n) + wafer["etch_drift"] * 0.95 * edge * rng.uniform(0.6, 1.3, n)

    # Read disturb: random, slightly worse on one depo tool.
    rd_bias = 0.12 if wafer["depo_tool"] == "DEPO-02" else 0.0
    rd = rng.gamma(1.6, 0.15, n) + rd_bias

    # Endurance: lots with an anneal excursion wear out much faster.
    end = rng.gamma(1.4, 0.15, n) + (0.55 * rng.uniform(0.5, 1.5, n) if lot["anneal_excursion"] else 0.0)

    sev = pd.DataFrame(
        {
            "gross_defect": gross,
            "wl_leakage": wl,
            "slow_program": slow,
            "retention": ret,
            "read_disturb": rd,
            "endurance": end,
        }
    )
    return sev, field


def primary_mechanism(sev: pd.DataFrame, threshold: float = 1.0) -> pd.Series:
    """Label each die by its worst mechanism, or 'none' when every severity is below threshold."""
    worst = sev[list(MECHANISMS)].idxmax(axis=1)
    return worst.where(sev[list(MECHANISMS)].max(axis=1) >= threshold, "none")


def field_fail_probability(sev: pd.DataFrame, base_logit: float) -> np.ndarray:
    """Probability that a shipped die fails in the field within its warranty period."""
    # Squared terms: risk stays tiny for healthy dies and climbs steeply for marginal ones
    # that sit just inside the test limits, which is exactly the population that escapes.
    z = (
        base_logit
        + 5.5 * sev.retention.to_numpy() ** 2
        + 4.5 * sev.read_disturb.to_numpy() ** 2
        + 4.5 * sev.endurance.to_numpy() ** 2
        + 2.5 * sev.wl_leakage.to_numpy() ** 2
    )
    return _sigmoid(z)
