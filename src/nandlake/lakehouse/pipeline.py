"""Medallion pipeline over the landing zone: bronze -> silver -> gold (+ labels).

* bronze  raw files as strings, plus lineage columns. ATE files are ingested
          incrementally (a file already in bronze is skipped); MES snapshots are replaced.
* silver  typed, de-duplicated, validated. Unparseable values go to a quarantine table
          with a reason instead of being dropped silently. Retests are kept, and the
          last valid measurement of each die/test is flagged is_final.
* gold    analysis-ready: per-die results and bins, a wide feature table, genealogy,
          wafer/lot yield and bin paretos.
* labels  ground truth from the generator, kept apart so no feature can leak from it.

All transformations are DuckDB SQL so they port to Spark SQL on Databricks with few changes.
"""

from __future__ import annotations

import argparse
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.csv as pacsv

from nandlake.generator.ate import BIN_NAMES, TEST_PROGRAM
from nandlake.lakehouse.storage import Lakehouse

MES_FILES = {
    "mes_lots": "mes/lots.csv",
    "mes_wafers": "mes/wafers.csv",
    "mes_packages": "mes/packages.csv",
    "ref_test_program": "ref/test_program.csv",
}
TRUTH_FILES = {
    "die_truth": "truth/die_truth.csv",
    "lot_truth": "truth/lot_truth.csv",
    "wafer_truth": "truth/wafer_truth.csv",
}


def _read_csv_as_strings(path: Path) -> pa.Table:
    header = path.open().readline().strip().split(",")
    opts = pacsv.ConvertOptions(column_types={c: pa.string() for c in header}, strings_can_be_null=False)
    return pacsv.read_csv(path, convert_options=opts)


def _with_lineage(tbl: pa.Table, source: str, batch_id: str, ts: datetime) -> pa.Table:
    n = tbl.num_rows
    tbl = tbl.append_column("_source_file", pa.array([source] * n, pa.string()))
    tbl = tbl.append_column("_ingested_at", pa.array([ts] * n, pa.timestamp("us", tz="UTC")))
    return tbl.append_column("_batch_id", pa.array([batch_id] * n, pa.string()))


# ---------------------------------------------------------------------------------- bronze
def run_bronze(landing: Path, lh: Lakehouse) -> dict[str, int]:
    batch_id = uuid.uuid4().hex[:12]
    ts = datetime.now(UTC)
    stats: dict[str, int] = {}

    for table, rel in MES_FILES.items():
        f = landing / rel
        if f.exists():
            stats[table] = lh.write(
                "bronze", table, _with_lineage(_read_csv_as_strings(f), rel, batch_id, ts)
            )

    seen: set[str] = set()
    if lh.exists("bronze", "ate_raw"):
        seen = set(lh.read("bronze", "ate_raw").column("_source_file").unique().to_pylist())
    new_files = [
        f for f in sorted((landing / "ate").glob("*/*.csv")) if str(f.relative_to(landing)) not in seen
    ]
    if new_files:
        parts = [
            _with_lineage(_read_csv_as_strings(f), str(f.relative_to(landing)), batch_id, ts)
            for f in new_files
        ]
        mode = "append" if seen else "overwrite"
        stats["ate_raw"] = lh.write(
            "bronze", "ate_raw", pa.concat_tables(parts, promote_options="default"), mode=mode
        )
    stats["ate_files_new"] = len(new_files)
    stats["ate_files_skipped"] = len(seen)
    return stats


# ---------------------------------------------------------------------------------- silver
SILVER_SQL = {
    "lots": """
        SELECT lot_id, product, fab, process_node, CAST(fab_out_ts AS TIMESTAMP) AS fab_out_ts
        FROM bronze_mes_lots
    """,
    "wafers": """
        SELECT wafer_id, lot_id, CAST(slot AS INTEGER) AS slot, litho_tool, etch_chamber, depo_tool
        FROM bronze_mes_wafers
    """,
    "packages": """
        SELECT die_uid, package_id, CAST(stack_position AS INTEGER) AS stack_position, assembly_site
        FROM bronze_mes_packages
    """,
    "test_program": """
        SELECT CAST(test_num AS INTEGER) AS test_num, test_name, insertion, units,
               CAST(lo_limit AS DOUBLE) AS lo_limit, CAST(hi_limit AS DOUBLE) AS hi_limit,
               CAST(fail_bin AS INTEGER) AS fail_bin, CAST(test_time_ms AS DOUBLE) AS test_time_ms
        FROM bronze_ref_test_program
    """,
}

ATE_TYPED_SQL = """
    CREATE OR REPLACE TEMP TABLE ate_typed AS
    SELECT DISTINCT ON (lot_id, wafer_id, die_x, die_y, insertion, test_num, retest_count, touchdown_ts)
        lot_id, wafer_id,
        CAST(die_x AS INTEGER) AS die_x,
        CAST(die_y AS INTEGER) AS die_y,
        wafer_id || '-X' || lpad(die_x, 2, '0') || 'Y' || lpad(die_y, 2, '0') AS die_uid,
        NULLIF(package_id, '') AS package_id,
        insertion,
        CAST(test_num AS INTEGER) AS test_num,
        test_name,
        value AS value_raw,
        TRY_CAST(value AS DOUBLE) AS value,
        units,
        CAST(lo_limit AS DOUBLE) AS lo_limit,
        CAST(hi_limit AS DOUBLE) AS hi_limit,
        pass_fail,
        tester_id,
        CAST(site AS INTEGER) AS site,
        CAST(touchdown_ts AS TIMESTAMP) AS touchdown_ts,
        CAST(retest_count AS INTEGER) AS retest_count,
        CAST(temperature_c AS INTEGER) AS temperature_c,
        test_program,
        _source_file, _batch_id
    FROM bronze_ate_raw
    ORDER BY lot_id, wafer_id, die_x, die_y, insertion, test_num, retest_count, touchdown_ts
"""

ATE_QUARANTINE_SQL = """
    SELECT *,
        CASE
            WHEN value IS NULL THEN 'unparseable_value'
            WHEN isnan(value) THEN 'nan_value'
            WHEN abs(value) > 1e30 THEN 'tester_sentinel_value'
        END AS reject_reason
    FROM ate_typed
    WHERE value IS NULL OR isnan(value) OR abs(value) > 1e30
"""

ATE_RESULTS_SQL = """
    SELECT * EXCLUDE (value_raw),
        (value < lo_limit OR value > hi_limit) <> (pass_fail = 'F') AS limit_mismatch,
        row_number() OVER (
            PARTITION BY die_uid, insertion, test_num ORDER BY retest_count DESC, touchdown_ts DESC
        ) = 1 AS is_final
    FROM ate_typed
    WHERE value IS NOT NULL AND NOT isnan(value) AND abs(value) <= 1e30
"""


def run_silver(lh: Lakehouse) -> dict[str, int]:
    con = lh.connect(("bronze",))
    stats = {}
    for table, sql in SILVER_SQL.items():
        stats[table] = lh.write("silver", table, con.sql(sql).arrow())
    con.execute(ATE_TYPED_SQL)
    stats["ate_quarantine"] = lh.write("silver", "ate_quarantine", con.sql(ATE_QUARANTINE_SQL).arrow())
    stats["ate_results"] = lh.write("silver", "ate_results", con.sql(ATE_RESULTS_SQL).arrow())
    stats["bronze_duplicates_removed"] = (
        con.execute("SELECT count(*) FROM bronze_ate_raw").fetchone()[0]
        - con.execute("SELECT count(*) FROM ate_typed").fetchone()[0]
    )
    return stats


# ------------------------------------------------------------------------------------ gold
def _bin_names_sql() -> str:
    rows = ", ".join(f"({k}, '{v}')" for k, v in BIN_NAMES.items())
    return f"(VALUES {rows}) AS b(hard_bin, bin_name)"


def _feature_columns_sql() -> str:
    cols = [
        f"max(value) FILTER (WHERE test_num = {t.test_num}) AS {t.insertion.lower()}_{t.test_name.lower()}"
        for t in TEST_PROGRAM
    ]
    return ",\n            ".join(cols)


GOLD_SQL = {
    # Programme-order hard bin per die and insertion, from final measurements only.
    "die_insertion_result": """
        WITH per_die AS (
            SELECT die_uid, any_value(lot_id) AS lot_id, any_value(wafer_id) AS wafer_id, insertion,
                   count(*) AS n_tests,
                   count(*) FILTER (WHERE pass_fail = 'F') AS n_fail,
                   min(test_num) FILTER (WHERE pass_fail = 'F') AS first_fail_test,
                   any_value(tester_id) AS tester_id,
                   max(touchdown_ts) AS tested_at,
                   max(retest_count) > 0 AS was_retested
            FROM silver_ate_results
            WHERE is_final
            GROUP BY die_uid, insertion
        )
        SELECT d.* EXCLUDE (first_fail_test), d.first_fail_test,
               coalesce(tp.fail_bin, 1) AS hard_bin
        FROM per_die d
        LEFT JOIN silver_test_program tp ON tp.test_num = d.first_fail_test
    """,
    "genealogy": """
        WITH dies AS (
            SELECT DISTINCT die_uid, lot_id, wafer_id, die_x, die_y
            FROM silver_ate_results WHERE insertion = 'WS1'
        )
        SELECT d.die_uid, d.die_x, d.die_y, d.wafer_id, w.slot, d.lot_id, l.product, l.fab,
               l.fab_out_ts, w.litho_tool, w.etch_chamber, w.depo_tool,
               p.package_id, p.stack_position, p.assembly_site
        FROM dies d
        JOIN silver_wafers w USING (wafer_id)
        JOIN silver_lots l ON l.lot_id = d.lot_id
        LEFT JOIN silver_packages p USING (die_uid)
    """,
}

GOLD_DEPENDENT_SQL = {
    "die_summary": """
        SELECT g.*,
            ws1.hard_bin AS ws1_bin, ws2.hard_bin AS ws2_bin, ft.hard_bin AS ft_bin,
            coalesce(ft.hard_bin, ws2.hard_bin, ws1.hard_bin) AS final_bin,
            CASE WHEN ft.die_uid IS NOT NULL THEN 'FT' WHEN ws2.die_uid IS NOT NULL THEN 'WS2' ELSE 'WS1' END
                AS last_insertion,
            coalesce(ft.hard_bin = 1, false) AS shipped,
            ws1.was_retested AS ws1_retested,
            ws1.tester_id AS ws1_tester_id
        FROM gold_genealogy g
        LEFT JOIN gold_die_insertion_result ws1 ON ws1.die_uid = g.die_uid AND ws1.insertion = 'WS1'
        LEFT JOIN gold_die_insertion_result ws2 ON ws2.die_uid = g.die_uid AND ws2.insertion = 'WS2'
        LEFT JOIN gold_die_insertion_result ft  ON ft.die_uid  = g.die_uid AND ft.insertion  = 'FT'
    """,
    "die_features": f"""
        SELECT die_uid,
            {_feature_columns_sql()}
        FROM silver_ate_results
        WHERE is_final
        GROUP BY die_uid
    """,
    "wafer_yield": """
        SELECT wafer_id, any_value(lot_id) AS lot_id, any_value(product) AS product,
               any_value(slot) AS slot, any_value(litho_tool) AS litho_tool,
               any_value(etch_chamber) AS etch_chamber, any_value(depo_tool) AS depo_tool,
               count(*) AS gross_dies,
               avg((ws1_bin = 1)::INT) AS ws1_yield,
               avg((coalesce(ws2_bin, 0) = 1)::INT) AS ws2_cum_yield,
               avg(shipped::INT) AS final_yield,
               count(*) FILTER (WHERE final_bin = 2) AS bin2_open_short,
               count(*) FILTER (WHERE final_bin = 3) AS bin3_leakage,
               count(*) FILTER (WHERE final_bin = 4) AS bin4_timing,
               count(*) FILTER (WHERE final_bin = 5) AS bin5_bit_error,
               count(*) FILTER (WHERE final_bin = 6) AS bin6_retention_disturb,
               count(*) FILTER (WHERE final_bin = 7) AS bin7_endurance
        FROM gold_die_summary
        GROUP BY wafer_id
    """,
    "lot_yield": """
        SELECT lot_id, any_value(product) AS product, any_value(fab_out_ts) AS fab_out_ts,
               count(DISTINCT wafer_id) AS wafers, count(*) AS gross_dies,
               avg((ws1_bin = 1)::INT) AS ws1_yield,
               avg((coalesce(ws2_bin, 0) = 1)::INT) AS ws2_cum_yield,
               avg(shipped::INT) AS final_yield,
               count(DISTINCT package_id) AS packages_built
        FROM gold_die_summary
        GROUP BY lot_id
    """,
    "bin_pareto": f"""
        SELECT r.insertion, r.hard_bin, b.bin_name, count(*) AS dies,
               count(*) / sum(count(*)) OVER (PARTITION BY r.insertion) AS share
        FROM gold_die_insertion_result r
        JOIN {_bin_names_sql()} USING (hard_bin)
        GROUP BY r.insertion, r.hard_bin, b.bin_name
        ORDER BY r.insertion, dies DESC
    """,
}


def run_gold(lh: Lakehouse) -> dict[str, int]:
    con = lh.connect(("silver",))
    stats = {}
    for table, sql in GOLD_SQL.items():
        stats[table] = lh.write("gold", table, con.sql(sql).arrow())
    con = lh.connect(("silver", "gold"))
    for table, sql in GOLD_DEPENDENT_SQL.items():
        stats[table] = lh.write("gold", table, con.sql(sql).arrow())
        con.register(f"gold_{table}", lh.read("gold", table))
    return stats


def run_labels(landing: Path, lh: Lakehouse) -> dict[str, int]:
    stats = {}
    for table, rel in TRUTH_FILES.items():
        f = landing / rel
        if f.exists():
            stats[table] = lh.write("labels", table, duckdb.read_csv(str(f)).arrow())
    return stats


def run_all(landing: str | Path, lakehouse: str | Path) -> dict[str, dict[str, int]]:
    landing, lh = Path(landing), Lakehouse(lakehouse)
    return {
        "bronze": run_bronze(landing, lh),
        "silver": run_silver(lh),
        "gold": run_gold(lh),
        "labels": run_labels(landing, lh),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the bronze/silver/gold pipeline on a landing zone.")
    ap.add_argument("--landing", default="data/landing")
    ap.add_argument("--lakehouse", default="data/lakehouse")
    args = ap.parse_args(argv)
    t0 = time.time()
    stats = run_all(args.landing, args.lakehouse)
    print(f"Pipeline finished in {time.time() - t0:.1f}s")
    for layer, s in stats.items():
        print(f"  {layer}: " + ", ".join(f"{k}={v:,}" for k, v in s.items()))


if __name__ == "__main__":
    main()
