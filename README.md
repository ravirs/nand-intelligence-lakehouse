# NAND Intelligence Lakehouse

AI-powered semiconductor test, yield and failure analytics: a public reference implementation
built on **synthetic NAND test data** and open semiconductor datasets.

[![ci](https://github.com/ravirs/nand-intelligence-lakehouse/actions/workflows/ci.yml/badge.svg)](https://github.com/ravirs/nand-intelligence-lakehouse/actions/workflows/ci.yml)

> The NAND data here is synthetic. It has realistic structure and known, documented root
> causes, but it is not real electrical test data. See
> [docs/synthetic-data-assumptions.md](docs/synthetic-data-assumptions.md).

## Modules

| # | Module | What it does | Status |
|---|--------|--------------|--------|
| 1 | **Test Data Lakehouse** | Synthetic ATE generator, bronze/silver/gold Delta tables, manufacturing genealogy | ✅ done |
| 2 | Yield Intelligence | Wafer-map pattern classification (WM-811K), yield prediction (SECOM), XGBoost failure prediction | planned |
| 3 | Adaptive Testing | Test selection, risk scoring, escape-rate vs test-time simulation | planned |
| 4 | Defect Intelligence | Anomaly segmentation and embeddings (MVTec AD), similar-defect retrieval | planned |
| 5 | FA Copilot | Evidence-based failure analysis using SQL, RAG and an MCP server | planned |
| 6 | Enterprise MLOps | Unity Catalog, MLflow tracking, evaluation gates, model promotion | planned |

## Architecture (Module 1)

```
 generator (numpy)                 landing zone                      Delta lakehouse
 ┌───────────────────┐   CSV    ┌──────────────────┐   ingest   ┌─────────────────────────────┐
 │ lots, wafers      │ ───────▶ │ mes/  lots,      │ ─────────▶ │ bronze  raw strings+lineage │
 │ 6 failure mechs   │          │       wafers,    │            │   │  type, dedupe, validate │
 │ WS1 → WS2 → FT    │          │       packages   │            │   ▼                         │
 │ retests, noise    │          │ ate/<ins>/<lot>  │            │ silver  ate_results         │
 │ assembly          │          │ ref/test_program │            │         ate_quarantine      │
 └───────────────────┘          │ truth/  (labels) │            │   │  bin, pivot, join       │
                                └──────────────────┘            │   ▼                         │
                                                                │ gold    die_summary         │
                                                                │         die_features        │
                                                                │         genealogy           │
                                                                │         wafer/lot_yield     │
                                                                │         bin_pareto          │
                                                                │ labels  ground truth only   │
                                                                └─────────────────────────────┘
```

Two runtimes, one design:

* **Local**: delta-rs + DuckDB. Runs on a laptop with `pip install`, no Spark or JVM.
* **Databricks**: Unity Catalog volume as the landing zone, Auto Loader into bronze, Spark SQL
  for silver and gold. See [notebooks/databricks/01_build_lakehouse.py](notebooks/databricks/01_build_lakehouse.py).

## Quick start (local)

```bash
pip install -e ".[dev]"
nandlake-generate --out data                    # 20 lots, 500 wafers, 196k dies (~40 s)
nandlake-pipeline --landing data/landing --lakehouse data/lakehouse   # ~12 s
pytest -q
```

Smaller run: `nandlake-generate --out data --lots 3 --wafers-per-lot 5`.

Query the gold layer:

```python
from nandlake.lakehouse.storage import Lakehouse

con = Lakehouse("data/lakehouse").connect()
con.sql("""
    SELECT etch_chamber, round(avg(final_yield), 3) AS final_yield, count(*) AS wafers
    FROM gold_wafer_yield GROUP BY 1 ORDER BY 1
""").show()
```

## Quick start (Databricks)

1. In your workspace, add this repo as a **Git folder**.
2. Open `notebooks/databricks/01_build_lakehouse.py` on serverless compute and run all.
3. Tables appear under the `nand_intelligence` catalog in schemas `bronze`, `silver`, `gold`, `labels`.

## What is in the data

Default run (seed 42):

| Metric | Value |
|--------|-------|
| Dies / wafers / lots | 196,000 / 500 / 20 |
| ATE rows (WS1 / WS2 / FT) | 1.85M / 0.36M / 0.34M |
| WS1 yield | 92.9% |
| Final yield | 86.1% |
| Field DPPM (escapes) | ~2,400 (deliberately high, see docs) |

Root causes hidden in the data, for later modules to find:

* `ETCH-C` wafers yield about 75% against about 91% on the other chambers (edge retention loss).
* Tester `ATE-07` fails about 10x more dies for leakage than other testers (calibration offset, overkill).
* `LITH-03` causes slow program times at the wafer edge.
* A few lots had an anneal excursion that shows up only at final test as endurance fails.
* Wafer spatial signatures follow WM-811K classes.

## Repository layout

```
src/nandlake/
  config.py                  typed config (pydantic)
  defaults/generator.yaml    every generator assumption in one place
  generator/                 genealogy, failure mechanisms, ATE test program, CLI
  lakehouse/                 Delta storage helpers and the medallion pipeline
notebooks/databricks/        Unity Catalog version of the pipeline
docs/                        assumptions and design notes
tests/                       generator and pipeline tests
```

## Roadmap

| Week | Deliverable |
|------|-------------|
| 1 | Synthetic NAND test-data generator, lakehouse ingestion and genealogy ✅ |
| 2 | Wafer defect classification, yield analytics and XGBoost failure prediction |
| 3 | Adaptive test-flow simulator, escape-risk evaluation and MLflow model lifecycle |
| 4 | Similar-defect retrieval, failure-analysis copilot and GitHub Pages demo |

## License

MIT
