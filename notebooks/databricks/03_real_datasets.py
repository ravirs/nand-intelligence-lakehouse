# Databricks notebook source
# MAGIC %md
# MAGIC # NAND Intelligence Lakehouse: real public datasets on Unity Catalog
# MAGIC
# MAGIC Runs the same checks as `nandlake-real` locally, on public fab data:
# MAGIC
# MAGIC | Dataset | What runs |
# MAGIC |---|---|
# MAGIC | UCI SECOM | XGBoost fail prediction, shuffled 5-fold CV against a time-ordered holdout |
# MAGIC | MixedWM38 | wafer-map classifier trained on default synthetic, calibrated synthetic and real maps |
# MAGIC
# MAGIC The raw files are downloaded once into the `real.raw` volume. Results land in the
# MAGIC `ml.real_results` Delta table, the calibrated `MapProfile` in `ml.wafer_map_profile`, and the
# MAGIC full JSON report in the `ml.results` volume. The datasets are not redistributed by this repo:
# MAGIC respect their licences (SECOM: CC BY 4.0; MixedWM38: see the original release).
# MAGIC
# MAGIC MVTec AD with PatchCore needs about 5 GB of images and PyTorch, so it stays a local run
# MAGIC (`nandlake-real --mvtec ...`).

# COMMAND ----------

# MAGIC %pip install -q "pydantic>=2.5" "pyyaml>=6" "scipy>=1.11" "scikit-learn>=1.4" "xgboost>=2.0" "pandas>=2.0"
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "nand_intelligence")
dbutils.widgets.text(
    "mixedwm38_url",
    "https://huggingface.co/datasets/monishkadamaliya/wafersight-wafer-maps/resolve/main/Wafer_Map_Datasets.npz",
)
CATALOG = dbutils.widgets.get("catalog")
WM_URL = dbutils.widgets.get("mixedwm38_url")
SECOM_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/"

# COMMAND ----------

import json
import os
import shutil
import sys
import urllib.request

nb_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
repo_root = "/Workspace" + nb_path.split("/notebooks/")[0]
sys.path.insert(0, os.path.join(repo_root, "src"))

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.real")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.real.raw")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.ml")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.ml.results")
RAW = f"/Volumes/{CATALOG}/real/raw"
LOCAL = "/tmp/nandlake_real"  # work on local disk; volumes are for the durable copies
os.makedirs(LOCAL, exist_ok=True)


def fetch(url: str, name: str) -> str:
    """Download once into the volume, then work from a local copy."""
    vol, local = os.path.join(RAW, name), os.path.join(LOCAL, name)
    os.makedirs(os.path.dirname(vol), exist_ok=True)
    os.makedirs(os.path.dirname(local), exist_ok=True)
    if not os.path.exists(vol):
        urllib.request.urlretrieve(url, local)
        shutil.copyfile(local, vol)
    elif not os.path.exists(local):
        shutil.copyfile(vol, local)
    print(f"{name}: {os.path.getsize(local) / 1e6:.1f} MB")
    return local


for f in ("secom.data", "secom_labels.data"):
    fetch(SECOM_URL + f, f"secom/{f}")
wm_path = fetch(WM_URL, "mixedwm38/Wafer_Map_Datasets.npz")

# COMMAND ----------

# MAGIC %md ## SECOM: why time-ordered validation matters

# COMMAND ----------

from nandlake.real_data import secom_report, wafer_map_report  # noqa: E402

secom = secom_report(os.path.join(LOCAL, "secom"))
print(json.dumps(secom, indent=1))

# COMMAND ----------

# MAGIC %md ## MixedWM38: calibrating the synthetic generator to a real fab
# MAGIC
# MAGIC `calibrate_profile` reads summary statistics of the real training split only. The test
# MAGIC split (30%) is never used for calibration or training.

# COMMAND ----------

wafer = wafer_map_report(wm_path)
for k, v in wafer.items():
    if k.startswith("trained_on"):
        print(f"{k:34s} macro-F1 {v['macro_f1']:.3f}")

# COMMAND ----------

# MAGIC %md ## Save to Unity Catalog

# COMMAND ----------

rows = []
for k, v in secom.items():
    if isinstance(v, dict):
        rows += [("secom", k, m, float(x)) for m, x in v.items() if isinstance(x, (int, float))]
for k, v in wafer.items():
    if k.startswith("trained_on"):
        rows.append(("mixedwm38", k, "macro_f1", float(v["macro_f1"])))
        rows.append(("mixedwm38", k, "accuracy", float(v["accuracy"])))
        rows += [("mixedwm38", k, f"f1_{c}", float(x)) for c, x in v["per_class_f1"].items()]
(
    spark.createDataFrame(rows, "dataset string, setting string, metric string, value double")
    .write.mode("overwrite")
    .saveAsTable(f"{CATALOG}.ml.real_results")
)
prof = wafer["profile"]
spark.createDataFrame([(k, json.dumps(v)) for k, v in prof.items()], "field string, value string").write.mode(
    "overwrite"
).saveAsTable(f"{CATALOG}.ml.wafer_map_profile")

report = {"secom": secom, "wafer_maps": wafer}
with open(f"/Volumes/{CATALOG}/ml/results/real_results.json", "w") as fh:
    json.dump(report, fh, indent=1)
display(spark.table(f"{CATALOG}.ml.real_results").where("metric in ('macro_f1', 'roc_auc', 'pr_auc')"))
