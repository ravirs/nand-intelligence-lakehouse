"""Synthetic ATE test program and measurement model.

Three test insertions, in flow order:

* WS1  wafer sort at 25 C: continuity, currents, timing, bit errors, bad blocks
* WS2  wafer sort at 85 C after a retention bake: retention and read-disturb error rates
* FT   final test of packaged dies after program/erase cycling: endurance, hot leakage

Each test value is a nominal level plus a gain on one or more latent mechanism
severities plus Gaussian noise. Limits are set so a severity of about 1.0 fails.
Tests run in continue-on-fail (data collection) mode so every die has every value of
its insertion; the hard bin is the bin of the first failing test in program order.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TestDef:
    test_num: int
    test_name: str
    insertion: str
    units: str
    lo_limit: float
    hi_limit: float
    fail_bin: int
    test_time_ms: float
    model: Callable[[pd.DataFrame, np.random.Generator], np.ndarray]


def _n(rng: np.random.Generator, s: pd.DataFrame, sd: float) -> np.ndarray:
    return rng.normal(0.0, sd, len(s))


TEST_PROGRAM: tuple[TestDef, ...] = (
    # ---- WS1, 25 C --------------------------------------------------------------
    TestDef(
        1000,
        "CONT_OPEN_SHORT",
        "WS1",
        "pins",
        -np.inf,
        0.5,
        2,
        15,
        lambda s, g: np.round(s.gross_defect * 2.0 + np.abs(_n(g, s, 0.15))),
    ),
    TestDef(
        1100,
        "ICC_STANDBY",
        "WS1",
        "uA",
        -np.inf,
        18.0,
        3,
        40,
        lambda s, g: 8.0 + 9.0 * s.wl_leakage + _n(g, s, 1.2),
    ),
    TestDef(
        1110,
        "ICC_READ",
        "WS1",
        "mA",
        -np.inf,
        40.0,
        3,
        30,
        lambda s, g: 25.0 + 6.0 * s.wl_leakage + 3.0 * s.gross_defect + _n(g, s, 1.5),
    ),
    TestDef(
        1200,
        "TPROG",
        "WS1",
        "us",
        -np.inf,
        700.0,
        4,
        120,
        lambda s, g: 450.0 + 220.0 * s.slow_program + _n(g, s, 25.0),
    ),
    TestDef(
        1210,
        "TBERS",
        "WS1",
        "ms",
        -np.inf,
        6.0,
        4,
        90,
        lambda s, g: 3.0 + 1.6 * s.slow_program + 0.9 * s.wl_leakage + _n(g, s, 0.25),
    ),
    TestDef(
        1220,
        "TR",
        "WS1",
        "us",
        -np.inf,
        60.0,
        4,
        60,
        lambda s, g: 40.0 + 13.0 * s.slow_program + _n(g, s, 2.0),
    ),
    TestDef(
        1300,
        "VT_SIGMA",
        "WS1",
        "mV",
        -np.inf,
        150.0,
        5,
        200,
        lambda s, g: 95.0 + 38.0 * s.slow_program + 18.0 * s.retention + _n(g, s, 6.0),
    ),
    TestDef(
        1310,
        "RBER_FRESH",
        "WS1",
        "log10",
        -np.inf,
        -4.0,
        5,
        250,
        lambda s, g: -6.2 + 1.1 * s.slow_program + 0.8 * s.wl_leakage + 0.5 * s.retention + _n(g, s, 0.25),
    ),
    TestDef(
        1320,
        "BAD_BLOCKS",
        "WS1",
        "blocks",
        -np.inf,
        40.0,
        5,
        150,
        lambda s, g: g.poisson(4.0 + 26.0 * s.wl_leakage**2 + 30.0 * s.gross_defect).astype(float),
    ),
    # ---- WS2, 85 C after bake ------------------------------------------------------
    TestDef(
        2000,
        "RETENTION_RBER",
        "WS2",
        "log10",
        -np.inf,
        -3.9,
        6,
        400,
        lambda s, g: -5.8 + 1.9 * s.retention + _n(g, s, 0.3),
    ),
    TestDef(
        2010,
        "READ_DISTURB_RBER",
        "WS2",
        "log10",
        -np.inf,
        -3.9,
        6,
        350,
        lambda s, g: -5.6 + 1.7 * s.read_disturb + _n(g, s, 0.3),
    ),
    # ---- FT, packaged, after P/E cycling ---------------------------------------------
    TestDef(
        3000,
        "ENDURANCE_RBER",
        "FT",
        "log10",
        -np.inf,
        -3.8,
        7,
        800,
        lambda s, g: -5.5 + 1.6 * s.endurance + 0.3 * s.retention + _n(g, s, 0.3),
    ),
    TestDef(
        3010,
        "ICC_STANDBY_HOT",
        "FT",
        "uA",
        -np.inf,
        22.0,
        3,
        40,
        lambda s, g: 9.0 + 10.0 * s.wl_leakage + _n(g, s, 1.5),
    ),
)

INSERTIONS = ("WS1", "WS2", "FT")
INSERTION_TEMP_C = {"WS1": 25, "WS2": 85, "FT": 85}
PASS_BIN = 1
BIN_NAMES = {
    1: "PASS",
    2: "OPEN_SHORT",
    3: "LEAKAGE",
    4: "TIMING",
    5: "BIT_ERROR",
    6: "RETENTION_DISTURB",
    7: "ENDURANCE",
}


def tests_for(insertion: str) -> list[TestDef]:
    return [t for t in TEST_PROGRAM if t.insertion == insertion]


def test_program_frame() -> pd.DataFrame:
    """The test program as a table (also landed as a reference file)."""
    return pd.DataFrame(
        [
            {
                "test_num": t.test_num,
                "test_name": t.test_name,
                "insertion": t.insertion,
                "units": t.units,
                "lo_limit": t.lo_limit,
                "hi_limit": t.hi_limit,
                "fail_bin": t.fail_bin,
                "test_time_ms": t.test_time_ms,
            }
            for t in TEST_PROGRAM
        ]
    )


def measure(insertion: str, sev: pd.DataFrame, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Measure every test of an insertion on every die.

    Returns (values, fails) as arrays of shape (n_dies, n_tests).
    """
    tests = tests_for(insertion)
    values = np.column_stack([np.asarray(t.model(sev, rng), dtype=float) for t in tests])
    lo = np.array([t.lo_limit for t in tests])
    hi = np.array([t.hi_limit for t in tests])
    fails = (values < lo) | (values > hi)
    return values, fails


def hard_bin(insertion: str, fails: np.ndarray) -> np.ndarray:
    """Bin of the first failing test in program order, or PASS_BIN."""
    bins = np.array([t.fail_bin for t in tests_for(insertion)])
    any_fail = fails.any(axis=1)
    first = fails.argmax(axis=1)
    return np.where(any_fail, bins[first], PASS_BIN)
