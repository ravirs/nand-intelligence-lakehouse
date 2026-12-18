# Databricks notebook source
# MAGIC %md
# MAGIC # NAND Intelligence Lakehouse: Modules 2 to 6 on Unity Catalog
# MAGIC
# MAGIC Runs the same code as `nandlake-run` locally, reading the gold and label tables that
# MAGIC `01_build_lakehouse` wrote to Unity Catalog:
# MAGIC
# MAGIC | Module | What runs |
# MAGIC |---|---|
# MAGIC | 2 Yield intelligence | wafer-map classifier, per-bin commonality analysis, field-escape model |
# MAGIC | 3 Adaptive testing | WS1-only risk model, skip-test frontier, operating point at a DPPM budget |
# MAGIC | 4 Defect intelligence | unsupervised defect segmentation and similar-defect search |
# MAGIC | 5 FA copilot | evidence-based investigations, scored against the generator's ground truth |
# MAGIC | 6 MLOps | MLflow tracking, evaluation gates, Unity Catalog model registry with `champion` alias |
# MAGIC
# MAGIC Results land in the `ml` schema: a volume with every output file, and Delta tables with
# MAGIC the headline metrics and promotion decisions. Run `01_build_lakehouse` first.

# COMMAND ----------

# MAGIC %pip install -q "pydantic>=2.5" "pyyaml>=6" "duckdb>=1.1" "scipy>=1.11" "scikit-learn>=1.4" "xgboost>=2.0" "mlflow>=3.0"
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "nand_intelligence")
dbutils.widgets.dropdown("register_models", "true", ["true", "false"])
CATALOG = dbutils.widgets.get("catalog")
REGISTER = dbutils.widgets.get("register_models") == "true"

# COMMAND ----------

import json
import os
import sys

nb_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
repo_root = "/Workspace" + nb_path.split("/notebooks/")[0]
sys.path.insert(0, os.path.join(repo_root, "src"))

from nandlake.data import SparkSource  # noqa: E402
from nandlake.mlops.lifecycle import Lifecycle  # noqa: E402
from nandlake.run_modules import run_all  # noqa: E402

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.ml")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.ml.results")
VOLUME_OUT = f"/Volumes/{CATALOG}/ml/results"
# Volumes do not support the random writes that .npz (zip) files need, so the run writes to
# local disk and the finished results are copied to the volume afterwards.
OUT = "/tmp/nandlake_results"

user = spark.sql("SELECT current_user()").first()[0]
lifecycle = None
if REGISTER:
    lifecycle = Lifecycle(
        tracking_uri="databricks",
        registry_uri="databricks-uc",
        experiment=f"/Users/{user}/nand-intelligence",
        name_prefix=f"{CATALOG}.ml",
    )
print("repo:", repo_root, "| results:", VOLUME_OUT)

# COMMAND ----------

# MAGIC %md ## Run Modules 2 to 6

# COMMAND ----------

import shutil  # noqa: E402

shutil.rmtree(OUT, ignore_errors=True)
res = run_all(SparkSource(spark, CATALOG), OUT, lifecycle)
for dirpath, _, files in os.walk(OUT):  # plain copies: volumes do not support chmod/utime
    target = os.path.join(VOLUME_OUT, os.path.relpath(dirpath, OUT))
    os.makedirs(target, exist_ok=True)
    for f in files:
        shutil.copyfile(os.path.join(dirpath, f), os.path.join(target, f))
print(f"Done in {res['runtime_s']} s; results copied to {VOLUME_OUT}")

# COMMAND ----------

# MAGIC %md ## Headline metrics

# COMMAND ----------

m2, m3, m4, m5 = res["module2"], res["module3"], res["module4"], res["module5"]
op = m3["operating_point"]
headline = [
    ("2", "wafer_classifier", "macro_f1", m2["wafer_classifier"]["metrics"]["macro_f1"]),
    ("2", "failure_model", "roc_auc", m2["failure_model"]["metrics"]["roc_auc"]),
    ("2", "failure_model", "capture_top5pct", m2["failure_model"]["metrics"]["capture_top5pct"]),
    ("3", "risk_model", "roc_auc", m3["risk_model"]["metrics"]["roc_auc"]),
    ("3", "adaptive_test", "time_saved_pct", op["time_saved_pct"]),
    ("3", "adaptive_test", "dppm_increase", op["dppm_increase"]),
    ("4", "defect_segmentation", "mean_iou", m4["segmentation"]["mean_iou"]),
    ("4", "defect_segmentation", "retrieval_precision_at_5", m4["segmentation"]["retrieval_precision_at_5"]),
    ("5", "fa_copilot", "top1_agreement", m5["top1_agreement"]),
]
metrics_df = spark.createDataFrame(
    [(a, b, c, float(d)) for a, b, c, d in headline], "module string, model string, metric string, value double"
)
metrics_df.write.mode("overwrite").saveAsTable(f"{CATALOG}.ml.run_metrics")
display(metrics_df)

# COMMAND ----------

# MAGIC %md ## Evaluation gates and promotion decisions (Module 6)

# COMMAND ----------

lifes = [
    m2["wafer_classifier"]["lifecycle"],
    m2["failure_model"]["lifecycle"],
    m3["risk_model"]["lifecycle"],
    m4["lifecycle"],
]
rows = [
    (
        life["model"],
        bool(life["gates_passed"]),
        life.get("registered_name"),
        str(life.get("version")) if life.get("version") is not None else None,
        bool(life.get("promoted")),
        life.get("reason"),
        json.dumps(life.get("checks")),
    )
    for life in lifes
]
decisions = spark.createDataFrame(
    rows,
    "model string, gates_passed boolean, registered_name string, version string, promoted boolean, "
    "reason string, checks string",
)
decisions.write.mode("overwrite").saveAsTable(f"{CATALOG}.ml.promotion_decisions")
display(decisions)

# COMMAND ----------

# MAGIC %md ## Commonality: which tool or tester explains each fail bin

# COMMAND ----------

import pandas as pd  # noqa: E402

com = pd.read_csv(f"{OUT}/tables/commonality.csv")
spark.createDataFrame(com.astype({c: str for c in com.columns if com[c].dtype == object})).write.mode(
    "overwrite"
).option("overwriteSchema", "true").saveAsTable(f"{CATALOG}.ml.commonality")
display(com)

# COMMAND ----------

# MAGIC %md ## FA copilot: a retention-fail die from ETCH-C

# COMMAND ----------

displayHTML("<pre style='white-space:pre-wrap'>" + m5["examples"]["retention_die"]["markdown"] + "</pre>")
