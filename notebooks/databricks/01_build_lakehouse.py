# Databricks notebook source
# MAGIC %md
# MAGIC # NAND Intelligence Lakehouse: build bronze, silver and gold in Unity Catalog
# MAGIC
# MAGIC Runs the same medallion design as `nandlake.lakehouse.pipeline`, on Spark and Unity Catalog:
# MAGIC
# MAGIC 1. Generate synthetic NAND fab + ATE data into a Unity Catalog **volume** (the landing zone).
# MAGIC 2. **Bronze**: Auto Loader ingests ATE files incrementally as strings, with lineage columns.
# MAGIC 3. **Silver**: typed, de-duplicated, validated; bad values go to a quarantine table.
# MAGIC 4. **Gold**: per-die bins, wide feature table, genealogy, wafer/lot yield and bin pareto.
# MAGIC 5. **Labels**: generator ground truth, kept in its own schema.
# MAGIC
# MAGIC Works on Databricks Free Edition (serverless). Open it from a Git folder that holds this repo.

# COMMAND ----------

# MAGIC %pip install -q "pydantic>=2.5" "pyyaml>=6"
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "nand_intelligence")
dbutils.widgets.text("n_lots", "20")
dbutils.widgets.text("wafers_per_lot", "25")
dbutils.widgets.dropdown("regenerate", "true", ["true", "false"])

CATALOG = dbutils.widgets.get("catalog")
N_LOTS = int(dbutils.widgets.get("n_lots"))
WAFERS = int(dbutils.widgets.get("wafers_per_lot"))
REGENERATE = dbutils.widgets.get("regenerate") == "true"

# COMMAND ----------

# Make the repo's package importable from the Git folder this notebook lives in.
import os
import sys

nb_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
repo_root = "/Workspace" + nb_path.split("/notebooks/")[0]
sys.path.insert(0, os.path.join(repo_root, "src"))

from nandlake.config import load_default_config  # noqa: E402
from nandlake.generator.ate import BIN_NAMES, TEST_PROGRAM  # noqa: E402
from nandlake.generator.run import generate, summarize, write_landing  # noqa: E402

print("repo:", repo_root)

# COMMAND ----------

# MAGIC %md ## Catalog, schemas and the landing volume

# COMMAND ----------

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
for schema in ("bronze", "silver", "gold", "labels"):
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{schema}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.bronze.landing")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.bronze.checkpoints")
VOLUME = f"/Volumes/{CATALOG}/bronze/landing"
CHECKPOINTS = f"/Volumes/{CATALOG}/bronze/checkpoints"

# COMMAND ----------

# MAGIC %md ## 1. Generate synthetic data into the volume

# COMMAND ----------

if REGENERATE:
    # A fresh dataset reuses file names, so reset bronze ATE and its Auto Loader checkpoint.
    spark.sql(f"DROP TABLE IF EXISTS {CATALOG}.bronze.ate_raw")
    dbutils.fs.rm(f"{CHECKPOINTS}/ate_raw", True)
    dbutils.fs.rm(f"{VOLUME}/landing", True)
    cfg = load_default_config().scaled(n_lots=N_LOTS, wafers_per_lot=WAFERS)
    run = generate(cfg)
    write_landing(run, VOLUME, cfg)  # writes VOLUME/landing/...
    for k, v in summarize(run).items():
        print(f"{k}: {v}")
LANDING = f"{VOLUME}/landing"

# COMMAND ----------

# MAGIC %md ## 2. Bronze

# COMMAND ----------

from pyspark.sql import functions as F  # noqa: E402

ATE_COLUMNS = [
    "lot_id", "wafer_id", "die_x", "die_y", "package_id", "insertion", "test_num", "test_name",
    "value", "units", "lo_limit", "hi_limit", "pass_fail", "tester_id", "site", "touchdown_ts",
    "retest_count", "temperature_c", "test_program",
]
ate_schema = ", ".join(f"{c} STRING" for c in ATE_COLUMNS)

(
    spark.readStream.format("cloudFiles")
    .option("cloudFiles.format", "csv")
    .option("header", "true")
    .schema(ate_schema)
    .load(f"{LANDING}/ate/")
    .withColumn("_source_file", F.col("_metadata.file_path"))
    .withColumn("_ingested_at", F.current_timestamp())
    .writeStream.option("checkpointLocation", f"{CHECKPOINTS}/ate_raw")
    .trigger(availableNow=True)
    .toTable(f"{CATALOG}.bronze.ate_raw")
    .awaitTermination()
)

for table, rel in {
    "mes_lots": "mes/lots.csv",
    "mes_wafers": "mes/wafers.csv",
    "mes_packages": "mes/packages.csv",
    "ref_test_program": "ref/test_program.csv",
}.items():
    (
        spark.read.option("header", "true").csv(f"{LANDING}/{rel}")
        .withColumn("_source_file", F.lit(rel))
        .withColumn("_ingested_at", F.current_timestamp())
        .write.mode("overwrite").option("overwriteSchema", "true")
        .saveAsTable(f"{CATALOG}.bronze.{table}")
    )

# COMMAND ----------

# MAGIC %md ## 3. Silver

# COMMAND ----------

spark.sql(f"USE CATALOG {CATALOG}")

spark.sql("""
CREATE OR REPLACE TABLE silver.lots AS
SELECT lot_id, product, fab, process_node, CAST(fab_out_ts AS TIMESTAMP) AS fab_out_ts FROM bronze.mes_lots
""")
spark.sql("""
CREATE OR REPLACE TABLE silver.wafers AS
SELECT wafer_id, lot_id, CAST(slot AS INT) AS slot, litho_tool, etch_chamber, depo_tool FROM bronze.mes_wafers
""")
spark.sql("""
CREATE OR REPLACE TABLE silver.packages AS
SELECT die_uid, package_id, CAST(stack_position AS INT) AS stack_position, assembly_site
FROM bronze.mes_packages
""")
spark.sql("""
CREATE OR REPLACE TABLE silver.test_program AS
SELECT CAST(test_num AS INT) AS test_num, test_name, insertion, units,
       CAST(lo_limit AS DOUBLE) AS lo_limit, CAST(hi_limit AS DOUBLE) AS hi_limit,
       CAST(fail_bin AS INT) AS fail_bin, CAST(test_time_ms AS DOUBLE) AS test_time_ms
FROM bronze.ref_test_program
""")

spark.sql("""
CREATE OR REPLACE TEMP VIEW ate_typed AS
SELECT * EXCEPT (rn) FROM (
  SELECT
    lot_id, wafer_id,
    CAST(die_x AS INT) AS die_x, CAST(die_y AS INT) AS die_y,
    concat(wafer_id, '-X', lpad(die_x, 2, '0'), 'Y', lpad(die_y, 2, '0')) AS die_uid,
    nullif(package_id, '') AS package_id,
    insertion, CAST(test_num AS INT) AS test_num, test_name,
    try_cast(value AS DOUBLE) AS value,
    units,
    CAST(lo_limit AS DOUBLE) AS lo_limit, CAST(hi_limit AS DOUBLE) AS hi_limit,
    pass_fail, tester_id, CAST(site AS INT) AS site,
    CAST(touchdown_ts AS TIMESTAMP) AS touchdown_ts,
    CAST(retest_count AS INT) AS retest_count,
    CAST(temperature_c AS INT) AS temperature_c,
    test_program, _source_file,
    row_number() OVER (
      PARTITION BY lot_id, wafer_id, die_x, die_y, insertion, test_num, retest_count, touchdown_ts
      ORDER BY _ingested_at DESC
    ) AS rn
  FROM bronze.ate_raw
) WHERE rn = 1
""")

spark.sql("""
CREATE OR REPLACE TABLE silver.ate_quarantine AS
SELECT *,
  CASE WHEN value IS NULL THEN 'unparseable_value'
       WHEN isnan(value) THEN 'nan_value'
       ELSE 'tester_sentinel_value' END AS reject_reason
FROM ate_typed
WHERE value IS NULL OR isnan(value) OR abs(value) > 1e30
""")

spark.sql("""
CREATE OR REPLACE TABLE silver.ate_results
CLUSTER BY (lot_id, insertion)
AS SELECT *,
  ((value < lo_limit OR value > hi_limit) <> (pass_fail = 'F')) AS limit_mismatch,
  row_number() OVER (PARTITION BY die_uid, insertion, test_num
                     ORDER BY retest_count DESC, touchdown_ts DESC) = 1 AS is_final
FROM ate_typed
WHERE value IS NOT NULL AND NOT isnan(value) AND abs(value) <= 1e30
""")

# COMMAND ----------

# MAGIC %md ## 4. Gold

# COMMAND ----------

spark.sql("""
CREATE OR REPLACE TABLE gold.die_insertion_result AS
WITH per_die AS (
  SELECT die_uid, any_value(lot_id) AS lot_id, any_value(wafer_id) AS wafer_id, insertion,
         count(*) AS n_tests,
         count_if(pass_fail = 'F') AS n_fail,
         min(CASE WHEN pass_fail = 'F' THEN test_num END) AS first_fail_test,
         any_value(tester_id) AS tester_id,
         max(touchdown_ts) AS tested_at,
         max(retest_count) > 0 AS was_retested
  FROM silver.ate_results WHERE is_final
  GROUP BY die_uid, insertion
)
SELECT d.*, coalesce(tp.fail_bin, 1) AS hard_bin
FROM per_die d LEFT JOIN silver.test_program tp ON tp.test_num = d.first_fail_test
""")

spark.sql("""
CREATE OR REPLACE TABLE gold.genealogy AS
WITH dies AS (
  SELECT DISTINCT die_uid, lot_id, wafer_id, die_x, die_y FROM silver.ate_results WHERE insertion = 'WS1'
)
SELECT d.die_uid, d.die_x, d.die_y, d.wafer_id, w.slot, d.lot_id, l.product, l.fab, l.fab_out_ts,
       w.litho_tool, w.etch_chamber, w.depo_tool, p.package_id, p.stack_position, p.assembly_site
FROM dies d
JOIN silver.wafers w ON w.wafer_id = d.wafer_id
JOIN silver.lots l ON l.lot_id = d.lot_id
LEFT JOIN silver.packages p ON p.die_uid = d.die_uid
""")

spark.sql("""
CREATE OR REPLACE TABLE gold.die_summary AS
SELECT g.*,
  ws1.hard_bin AS ws1_bin, ws2.hard_bin AS ws2_bin, ft.hard_bin AS ft_bin,
  coalesce(ft.hard_bin, ws2.hard_bin, ws1.hard_bin) AS final_bin,
  CASE WHEN ft.die_uid IS NOT NULL THEN 'FT' WHEN ws2.die_uid IS NOT NULL THEN 'WS2' ELSE 'WS1' END
    AS last_insertion,
  coalesce(ft.hard_bin = 1, false) AS shipped,
  ws1.was_retested AS ws1_retested,
  ws1.tester_id AS ws1_tester_id
FROM gold.genealogy g
LEFT JOIN gold.die_insertion_result ws1 ON ws1.die_uid = g.die_uid AND ws1.insertion = 'WS1'
LEFT JOIN gold.die_insertion_result ws2 ON ws2.die_uid = g.die_uid AND ws2.insertion = 'WS2'
LEFT JOIN gold.die_insertion_result ft  ON ft.die_uid  = g.die_uid AND ft.insertion  = 'FT'
""")

feature_cols = ",\n  ".join(
    f"max(CASE WHEN test_num = {t.test_num} THEN value END) AS {t.insertion.lower()}_{t.test_name.lower()}"
    for t in TEST_PROGRAM
)
spark.sql(f"""
CREATE OR REPLACE TABLE gold.die_features AS
SELECT die_uid,
  {feature_cols}
FROM silver.ate_results WHERE is_final
GROUP BY die_uid
""")

spark.sql("""
CREATE OR REPLACE TABLE gold.wafer_yield AS
SELECT wafer_id, any_value(lot_id) AS lot_id, any_value(product) AS product, any_value(slot) AS slot,
       any_value(litho_tool) AS litho_tool, any_value(etch_chamber) AS etch_chamber,
       any_value(depo_tool) AS depo_tool,
       count(*) AS gross_dies,
       avg(CAST(ws1_bin = 1 AS INT)) AS ws1_yield,
       avg(CAST(coalesce(ws2_bin, 0) = 1 AS INT)) AS ws2_cum_yield,
       avg(CAST(shipped AS INT)) AS final_yield,
       count_if(final_bin = 2) AS bin2_open_short,
       count_if(final_bin = 3) AS bin3_leakage,
       count_if(final_bin = 4) AS bin4_timing,
       count_if(final_bin = 5) AS bin5_bit_error,
       count_if(final_bin = 6) AS bin6_retention_disturb,
       count_if(final_bin = 7) AS bin7_endurance
FROM gold.die_summary GROUP BY wafer_id
""")

spark.sql("""
CREATE OR REPLACE TABLE gold.lot_yield AS
SELECT lot_id, any_value(product) AS product, any_value(fab_out_ts) AS fab_out_ts,
       count(DISTINCT wafer_id) AS wafers, count(*) AS gross_dies,
       avg(CAST(ws1_bin = 1 AS INT)) AS ws1_yield,
       avg(CAST(coalesce(ws2_bin, 0) = 1 AS INT)) AS ws2_cum_yield,
       avg(CAST(shipped AS INT)) AS final_yield,
       count(DISTINCT package_id) AS packages_built
FROM gold.die_summary GROUP BY lot_id
""")

bin_values = ", ".join(f"({k}, '{v}')" for k, v in BIN_NAMES.items())
spark.sql(f"""
CREATE OR REPLACE TABLE gold.bin_pareto AS
SELECT r.insertion, r.hard_bin, b.bin_name, count(*) AS dies,
       count(*) / sum(count(*)) OVER (PARTITION BY r.insertion) AS share
FROM gold.die_insertion_result r
JOIN (VALUES {bin_values}) AS b(hard_bin, bin_name) ON b.hard_bin = r.hard_bin
GROUP BY r.insertion, r.hard_bin, b.bin_name
""")

# COMMAND ----------

# MAGIC %md ## 5. Labels (ground truth, evaluation only)

# COMMAND ----------

for table in ("die_truth", "lot_truth", "wafer_truth"):
    (
        spark.read.option("header", "true").option("inferSchema", "true")
        .csv(f"{LANDING}/truth/{table}.csv")
        .write.mode("overwrite").option("overwriteSchema", "true")
        .saveAsTable(f"{CATALOG}.labels.{table}")
    )

# COMMAND ----------

# MAGIC %md ## Table comments and a quick check

# COMMAND ----------

comments = {
    "bronze.ate_raw": "Raw ATE records as landed (strings) with lineage. Append-only via Auto Loader.",
    "silver.ate_results": "Typed, de-duplicated ATE measurements. is_final marks the last valid retest.",
    "silver.ate_quarantine": "ATE rows rejected by validation, with reject_reason.",
    "gold.die_summary": "One row per die: genealogy, per-insertion hard bins, final bin, shipped flag.",
    "gold.die_features": "Wide table of final parametric values per die, one column per test.",
    "gold.genealogy": "Die -> wafer -> lot -> process tools -> package lineage.",
    "gold.wafer_yield": "Yield and bin counts per wafer with process tool context.",
    "gold.lot_yield": "Yield per lot.",
    "gold.bin_pareto": "Hard-bin pareto per test insertion.",
    "labels.die_truth": "Generator ground truth: latent mechanism severities and field failures. Not for features.",
}
for t, c in comments.items():
    spark.sql(f"COMMENT ON TABLE {CATALOG}.{t} IS '{c}'")

display(spark.sql("SELECT etch_chamber, round(avg(final_yield), 4) AS final_yield, count(*) AS wafers "
                  "FROM gold.wafer_yield GROUP BY etch_chamber ORDER BY etch_chamber"))
