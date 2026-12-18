"""Generate a full synthetic manufacturing run and land it as raw files.

Landing zone layout (what a real fab would hand a data platform):

    landing/
      mes/lots.csv                 lot master (product, fab-out time)
      mes/wafers.csv               wafer -> lot, slot, litho/etch/depo tools
      mes/packages.csv             die -> package assembly genealogy
      ref/test_program.csv         test numbers, limits, bins, test times
      ate/<insertion>/<lot>.csv    one long-format file per lot and insertion
      truth/                       ground truth for evaluation only, never for features
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nandlake.config import GeneratorConfig, load_default_config
from nandlake.generator import ate, genealogy, mechanisms

ATE_COLUMNS = [
    "lot_id",
    "wafer_id",
    "die_x",
    "die_y",
    "package_id",
    "insertion",
    "test_num",
    "test_name",
    "value",
    "units",
    "lo_limit",
    "hi_limit",
    "pass_fail",
    "tester_id",
    "site",
    "touchdown_ts",
    "retest_count",
    "temperature_c",
    "test_program",
]


@dataclass
class GeneratedRun:
    lots: pd.DataFrame
    wafers: pd.DataFrame
    packages: pd.DataFrame
    ate: dict[str, pd.DataFrame]  # insertion -> long-format records
    die_truth: pd.DataFrame
    lot_truth: pd.DataFrame
    wafer_truth: pd.DataFrame


def _records(
    dies: pd.DataFrame,
    insertion: str,
    values: np.ndarray,
    fails: np.ndarray,
    cfg: GeneratorConfig,
    retest_count: int = 0,
) -> pd.DataFrame:
    """Turn a (die x test) matrix into long-format ATE rows."""
    tests = ate.tests_for(insertion)
    n, k = values.shape
    rep = lambda col: np.repeat(dies[col].to_numpy(), k)  # noqa: E731
    tile = lambda arr: np.tile(np.asarray(arr), n)  # noqa: E731
    return pd.DataFrame(
        {
            "lot_id": rep("lot_id"),
            "wafer_id": rep("wafer_id"),
            "die_x": rep("die_x"),
            "die_y": rep("die_y"),
            "package_id": rep("package_id") if "package_id" in dies else None,
            "insertion": insertion,
            "test_num": tile([t.test_num for t in tests]),
            "test_name": tile([t.test_name for t in tests]),
            "value": values.ravel(),
            "units": tile([t.units for t in tests]),
            "lo_limit": tile([t.lo_limit for t in tests]),
            "hi_limit": tile([t.hi_limit for t in tests]),
            "pass_fail": np.where(fails.ravel(), "F", "P"),
            "tester_id": rep("tester_id"),
            "site": rep("site"),
            "touchdown_ts": rep("touchdown_ts"),
            "retest_count": retest_count,
            "temperature_c": ate.INSERTION_TEMP_C[insertion],
            "test_program": cfg.ate.test_program_version,
        }
    )


def _schedule(dies: pd.DataFrame, start, cfg: GeneratorConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Assign tester, multi-site slot and touchdown time to dies tested in one batch."""
    dies = dies.copy()
    sites = cfg.ate.sites_per_touchdown
    idx = np.arange(len(dies))
    dies["site"] = idx % sites
    dies["touchdown_ts"] = [start + timedelta(seconds=2.5 * (i // sites)) for i in idx]
    if "tester_id" not in dies:
        dies["tester_id"] = rng.choice(cfg.ate.testers)
    return dies


def _apply_tester_offset(
    dies: pd.DataFrame, insertion: str, values: np.ndarray, cfg: GeneratorConfig
) -> None:
    """The offset tester reads standby current high: a measurement artefact, not a defect."""
    names = [t.test_name for t in ate.tests_for(insertion)]
    for col, name in enumerate(names):
        if name.startswith("ICC_STANDBY"):
            mask = dies.tester_id.to_numpy() == cfg.ate.offset_tester
            values[mask, col] += cfg.ate.offset_tester_icc_shift_ua


def _measure(dies, sev, insertion, cfg, rng):
    values, _ = ate.measure(insertion, sev, rng)
    _apply_tester_offset(dies, insertion, values, cfg)
    tests = ate.tests_for(insertion)
    lo = np.array([t.lo_limit for t in tests])
    hi = np.array([t.hi_limit for t in tests])
    fails = (values < lo) | (values > hi)
    return values, fails


def generate(cfg: GeneratorConfig) -> GeneratedRun:
    rng = np.random.default_rng(cfg.seed)
    grid = genealogy.die_grid(cfg.wafer)
    lots = genealogy.make_lots(cfg, rng)
    wafers = genealogy.make_wafers(cfg, lots, rng)
    lot_by_id = lots.set_index("lot_id").to_dict("index")

    ws_frames: dict[str, list[pd.DataFrame]] = {"WS1": [], "WS2": []}
    die_rows: list[pd.DataFrame] = []

    for w in wafers.to_dict("records"):
        lot = lot_by_id[w["lot_id"]]
        sev, field = mechanisms.die_severities(grid, w, lot, rng)
        dies = grid[["die_x", "die_y"]].copy()
        dies["lot_id"] = w["lot_id"]
        dies["wafer_id"] = w["wafer_id"]
        dies["die_uid"] = [
            f"{w['wafer_id']}-X{x:02d}Y{y:02d}" for x, y in zip(dies.die_x, dies.die_y, strict=True)
        ]

        # WS1 with optional retest of failures (fresh noise, same physics).
        ws1_start = lot["fab_out_ts"] + timedelta(days=2, minutes=40 * w["slot"])
        dies = _schedule(dies, ws1_start, cfg, rng)
        v1, f1 = _measure(dies, sev, "WS1", cfg, rng)
        ws_frames["WS1"].append(_records(dies, "WS1", v1, f1, cfg))
        failed = f1.any(axis=1)
        retest = failed & (rng.random(len(dies)) < cfg.ate.retest_on_fail_rate)
        final_f1 = f1.copy()
        if retest.any():
            rd = dies[retest].copy()
            rd["touchdown_ts"] = rd.touchdown_ts + timedelta(hours=3)
            v1r, f1r = _measure(rd, sev[retest].reset_index(drop=True), "WS1", cfg, rng)
            ws_frames["WS1"].append(_records(rd, "WS1", v1r, f1r, cfg, retest_count=1))
            final_f1[retest] = f1r
        bin1 = ate.hard_bin("WS1", final_f1)

        # WS2 only on WS1 passes.
        p1 = bin1 == ate.PASS_BIN
        bin2 = np.full(len(dies), np.nan)
        if p1.any():
            d2 = _schedule(dies[p1].drop(columns=["tester_id"]), ws1_start + timedelta(days=2), cfg, rng)
            v2, f2 = _measure(d2, sev[p1].reset_index(drop=True), "WS2", cfg, rng)
            ws_frames["WS2"].append(_records(d2, "WS2", v2, f2, cfg))
            bin2[p1] = ate.hard_bin("WS2", f2)

        truth = pd.concat([dies[["die_uid", "lot_id", "wafer_id", "die_x", "die_y"]], sev], axis=1)
        truth["signature_intensity"] = field
        truth["ws1_bin"] = bin1
        truth["ws2_bin"] = bin2
        die_rows.append(truth)

    die_truth = pd.concat(die_rows, ignore_index=True)
    die_truth["primary_mechanism"] = mechanisms.primary_mechanism(die_truth)

    # Assembly and final test.
    ws_pass = die_truth[die_truth.ws2_bin == ate.PASS_BIN]
    packages = genealogy.assemble_packages(ws_pass, lots, cfg, rng)
    ft_frames = []
    die_truth["ft_bin"] = np.nan
    if len(packages):
        ft = packages.merge(die_truth, on="die_uid", how="left").sort_values(["package_id", "stack_position"])
        ft = ft.reset_index(drop=True)
        ft_bins = np.empty(len(ft))
        for lot_id, idx in ft.groupby("lot_id").groups.items():
            part = ft.loc[idx].reset_index(drop=True)
            start = lot_by_id[lot_id]["fab_out_ts"] + timedelta(days=12)
            part = _schedule(part, start, cfg, rng)
            v3, f3 = _measure(part, part[list(mechanisms.MECHANISMS)], "FT", cfg, rng)
            ft_frames.append(_records(part, "FT", v3, f3, cfg))
            ft_bins[np.asarray(idx)] = ate.hard_bin("FT", f3)  # ft has a RangeIndex
        die_truth = die_truth.merge(
            pd.DataFrame({"die_uid": ft.die_uid, "_ft": ft_bins, "package_id": ft.package_id}),
            on="die_uid",
            how="left",
        )
        die_truth["ft_bin"] = die_truth.pop("_ft")
    else:
        die_truth["package_id"] = None

    die_truth["shipped"] = die_truth.ft_bin == ate.PASS_BIN
    p_ff = mechanisms.field_fail_probability(die_truth, cfg.reliability.field_fail_base_logit)
    die_truth["field_fail_prob"] = np.where(die_truth.shipped, p_ff, 0.0)
    die_truth["field_fail"] = die_truth.shipped & (rng.random(len(die_truth)) < p_ff)
    die_truth["final_bin"] = die_truth.ft_bin.fillna(die_truth.ws2_bin).fillna(die_truth.ws1_bin).astype(int)

    ate_frames = {k: pd.concat(v, ignore_index=True) for k, v in ws_frames.items() if v}
    if ft_frames:
        ate_frames["FT"] = pd.concat(ft_frames, ignore_index=True)
    for k, df in ate_frames.items():
        if "package_id" not in df or k != "FT":
            df["package_id"] = None
        ate_frames[k] = df[ATE_COLUMNS]

    lot_truth = lots[["lot_id", "anneal_excursion", "lot_shift"]]
    wafer_truth = wafers[["wafer_id", "spatial_signature", "etch_drift"]]
    return GeneratedRun(
        lots=lots.drop(columns=["anneal_excursion", "lot_shift"]),
        wafers=wafers.drop(columns=["spatial_signature", "etch_drift"]),
        packages=packages,
        ate=ate_frames,
        die_truth=die_truth,
        lot_truth=lot_truth,
        wafer_truth=wafer_truth,
    )


def _corrupt(df: pd.DataFrame, rate: float, rng: np.random.Generator) -> pd.DataFrame:
    """Raw-file noise: unreadable values and duplicated (re-transmitted) rows."""
    out = df.copy()
    out["value"] = out["value"].map(lambda v: f"{v:.6g}")
    bad = rng.random(len(out)) < rate
    out.loc[bad, "value"] = rng.choice(["", "NaN", "#####", "-9.99e+37"], size=int(bad.sum()))
    dup = out[rng.random(len(out)) < rate]
    return pd.concat([out, dup], ignore_index=True)


def write_landing(run: GeneratedRun, out_dir: str | Path, cfg: GeneratorConfig) -> Path:
    rng = np.random.default_rng(cfg.seed + 1)
    root = Path(out_dir) / "landing"
    for sub in ("mes", "ref", "truth"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    run.lots.to_csv(root / "mes" / "lots.csv", index=False)
    run.wafers.to_csv(root / "mes" / "wafers.csv", index=False)
    run.packages.to_csv(root / "mes" / "packages.csv", index=False)
    ate.test_program_frame().to_csv(root / "ref" / "test_program.csv", index=False)
    for insertion, df in run.ate.items():
        d = root / "ate" / insertion
        d.mkdir(parents=True, exist_ok=True)
        for lot_id, part in df.groupby("lot_id", sort=True):
            _corrupt(part, cfg.ate.corrupt_value_rate, rng).to_csv(d / f"{lot_id}.csv", index=False)
    run.die_truth.to_csv(root / "truth" / "die_truth.csv", index=False)
    run.lot_truth.to_csv(root / "truth" / "lot_truth.csv", index=False)
    run.wafer_truth.to_csv(root / "truth" / "wafer_truth.csv", index=False)
    return root


def summarize(run: GeneratedRun) -> dict:
    t = run.die_truth
    shipped = int(t.shipped.sum())
    escapes = int(t.field_fail.sum())
    return {
        "lots": len(run.lots),
        "wafers": len(run.wafers),
        "dies": len(t),
        "packages": int(run.packages.package_id.nunique()) if len(run.packages) else 0,
        "ate_rows": {k: len(v) for k, v in run.ate.items()},
        "ws1_yield": round(float((t.ws1_bin == ate.PASS_BIN).mean()), 4),
        "final_yield": round(float(t.shipped.mean()), 4),
        "shipped_dies": shipped,
        "field_fails": escapes,
        "field_dppm": round(1e6 * escapes / shipped, 1) if shipped else None,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic NAND manufacturing and ATE data.")
    ap.add_argument("--config", help="YAML config (defaults to the packaged one)")
    ap.add_argument("--out", default="data", help="output directory (landing/ is created inside)")
    ap.add_argument("--lots", type=int, help="override number of lots")
    ap.add_argument("--wafers-per-lot", type=int, help="override wafers per lot")
    ap.add_argument("--seed", type=int, help="override random seed")
    args = ap.parse_args(argv)

    cfg = GeneratorConfig.from_yaml(args.config) if args.config else load_default_config()
    cfg = cfg.scaled(args.lots, args.wafers_per_lot)
    if args.seed is not None:
        cfg = cfg.model_copy(update={"seed": args.seed})
    t0 = time.time()
    run = generate(cfg)
    root = write_landing(run, args.out, cfg)
    print(f"Landed raw data in {root} in {time.time() - t0:.1f}s")
    for k, v in summarize(run).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
