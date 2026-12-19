# NAND Intelligence Lakehouse

AI-powered semiconductor test, yield and failure analytics: a public reference implementation
built on **synthetic NAND test data** and open semiconductor datasets.

**Live demo:** https://ravirs.github.io/nand-intelligence-lakehouse/

[![ci](https://github.com/ravirs/nand-intelligence-lakehouse/actions/workflows/ci.yml/badge.svg)](https://github.com/ravirs/nand-intelligence-lakehouse/actions/workflows/ci.yml)

> The NAND data here is synthetic. It has realistic structure and known, documented root
> causes, but it is not real electrical test data. See
> [docs/synthetic-data-assumptions.md](docs/synthetic-data-assumptions.md).

## Modules

| # | Module | What it does | Headline result (default run) |
|---|--------|--------------|-------------------------------|
| 1 | **Test Data Lakehouse** | Synthetic ATE generator, bronze/silver/gold Delta tables, manufacturing genealogy | 196k dies, 2.55M ATE rows; gold bins match truth on 99.995% of dies |
| 2 | **Yield Intelligence** | Wafer-map classifier (WM-811K classes), per-bin commonality analysis, XGBoost field-escape model | macro-F1 0.81; finds ETCH-C (10x retention) and ATE-07 (12x leakage); top 5% of risk scores hold 68% of field fails |
| 3 | **Adaptive Testing** | WS1-only risk model, counterfactual skip-test simulation, operating point at a DPPM budget | 11.6% test time saved for +145 DPPM; random skipping at the same rate costs +3,600 DPPM |
| 4 | **Defect Intelligence** | Unsupervised defect segmentation (PaDiM-style), region embeddings, similar-defect search | image AUROC 0.997, pixel AUROC 0.987, mean IoU 0.72, precision@5 0.98 |
| 5 | **FA Copilot** | Evidence-scored investigator over SQL, knowledge-base RAG and defect search; optional Claude narrative and an MCP server | top hypothesis matches the true mechanism on 94% of failing dies |
| 6 | **Enterprise MLOps** | MLflow tracking, YAML evaluation gates, model registry with challenger/champion aliases (SQLite locally, Unity Catalog on Databricks) | 3 models gated and promoted to `champion`; a model that fails a gate is never registered |

**Live demo:** https://ravirs.github.io/nand-intelligence-lakehouse/ (charts, metrics and example FA
reports; source in [site/](site/), published by the `pages` workflow).

**Case study:** [docs/case-study.md](docs/case-study.md), a two-page summary of the problem,
the results, the key decisions and interview talking points.

<p align="center">
  <img src="site/assets/commonality.png" width="48%" alt="Commonality analysis bar chart">
  <img src="site/assets/adaptive_frontier.png" width="48%" alt="Adaptive test frontier">
</p>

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
pip install -e ".[all,dev]"
nandlake-generate --out data                    # 20 lots, 500 wafers, 196k dies (~40 s)
nandlake-pipeline --landing data/landing --lakehouse data/lakehouse   # ~12 s
nandlake-run --lakehouse data/lakehouse --out data/results            # Modules 2-6 (~1 min)
nandlake-site --results data/results --out site                       # rebuild the demo page
pytest -q
```

`nandlake-run` writes `data/results/results.json` (every metric, gate check and promotion
decision), CSV tables, defect images, example FA reports, and an MLflow store in
`data/results/mlruns`. Browse the runs and registry with
`mlflow ui --backend-store-uri sqlite:///data/results/mlruns/mlflow.db`.

### FA copilot

```bash
nandlake-fa L260013-W07-X20Y17          # investigate a die (also a wafer id, lot id or a question)
nandlake-fa "why do we lose yield at the wafer edge?"
```

The rule-based investigator gathers evidence (die profile, wafer and lot summaries,
commonality, similar defects, knowledge base), numbers it E1..En and ranks mechanisms by
the evidence that supports them. It needs no API key.

With Claude (model `claude-opus-5-5`, server-side refusal fallback enabled):

```bash
ant auth login   # or set ANTHROPIC_API_KEY
nandlake-fa L260013-W07-X20Y17 --llm    # Claude writes the report from the cited evidence
nandlake-fa "which tester overkills leakage?" --ask   # Claude drives the tools itself
nandlake-llm-check --lakehouse data/lakehouse --n 8 --out docs/llm_check   # score Claude vs ground truth
```

`nandlake-llm-check` investigates failing dies whose root cause the generator knows. It checks
that the mechanism Claude ranks first matches the truth, and that every evidence id Claude
cites exists. It also runs one `--ask` question. See [docs/llm-check.md](docs/llm-check.md).

As an MCP server, so any MCP client (Claude Code, Claude Desktop) can use the same tools:

```bash
nandlake-mcp --lakehouse data/lakehouse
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
   Tables appear under the `nand_intelligence` catalog in schemas `bronze`, `silver`, `gold`, `labels`.
3. Open `notebooks/databricks/02_intelligence_modules.py` and run all. It runs Modules 2 to 6
   on the Unity Catalog tables, logs to MLflow, registers the gated models as
   `nand_intelligence.ml.<model>` with a `champion` alias, and writes `ml.run_metrics`,
   `ml.promotion_decisions` and `ml.commonality`.
4. Optional: open `notebooks/databricks/03_real_datasets.py` and run all. It downloads UCI SECOM
   and MixedWM38 into the `real.raw` volume, calibrates the synthetic wafer-map generator to the
   real maps, and writes `ml.real_results` and `ml.wafer_map_profile`.

## Real datasets

The pipeline runs on synthetic data so every result can be checked against ground truth.
`nandlake-real` checks the same methods on public real data
([details and download links](docs/real-datasets.md)):

| Dataset | Result | What it shows |
|---------|--------|---------------|
| MixedWM38 wafer maps (8k single-pattern maps) | macro-F1 on real test maps: 0.27 trained on default synthetic maps, **0.89 on synthetic maps calibrated to the fab**, 0.98 trained on real maps | a generator calibrated from fab summary statistics trains a classifier that works on real wafers |
| UCI SECOM fab sensors | ROC-AUC 0.70 shuffled 5-fold; 0.59 time-ordered holdout | process drift: validation must respect time order |
| MVTec AD textures (grid, tile, leather) | PatchCore + pretrained ResNet-18: image AUROC 0.84 / 0.98 / 1.00 | the hand-crafted model suits aligned NAND arrays only; real images need pretrained features |

```bash
pip install -e ".[all,cnn]"
nandlake-real --secom data/real/secom --mixedwm38 data/real/Wafer_Map_Datasets.npz \
              --mvtec data/real/mvtec --weights data/real/resnet18.safetensors
```

Loaders also exist for WM-811K (`load_wm811k`, Kaggle pickle). The datasets are not
redistributed here.

## What is in the data

Default run (seed 42):

| Metric | Value |
|--------|-------|
| Dies / wafers / lots | 196,000 / 500 / 20 |
| ATE rows (WS1 / WS2 / FT) | 1.85M / 0.36M / 0.34M |
| WS1 yield | 92.9% |
| Final yield | 86.1% |
| Field DPPM (escapes) | ~2,400 (deliberately high, see docs) |

Root causes hidden in the data, which Modules 2 to 5 recover without being told:

* `ETCH-C` wafers yield about 75% against about 91% on the other chambers (edge retention loss).
* Tester `ATE-07` fails about 10x more dies for leakage than other testers (calibration offset, overkill).
* `LITH-03` causes slow program times at the wafer edge.
* A few lots had an anneal excursion that shows up only at final test as endurance fails.
* Wafer spatial signatures follow WM-811K classes.

## Repository layout

```
src/nandlake/
  config.py                  typed config (pydantic)
  data.py                    TableSource: the same code reads local Delta or Unity Catalog
  defaults/                  generator.yaml (every assumption) and gates.yaml (evaluation gates)
  generator/                 genealogy, failure mechanisms, ATE test program, CLI
  lakehouse/                 Delta storage helpers and the medallion pipeline
  yield_intel/               wafer maps, commonality, escape model         (Module 2)
  adaptive/                  risk model and skip-test simulator            (Module 3)
  defects/                   inspection images, segmentation, retrieval    (Module 4)
  copilot/                   toolkit, investigator, Claude layer, MCP, KB  (Module 5)
  mlops/                     MLflow lifecycle and promotion                (Module 6)
  run_modules.py             runs Modules 2-6 end to end
  real_data.py               the same methods on SECOM, MixedWM38 and MVTec AD
  site/                      charts and the demo page
notebooks/databricks/        Unity Catalog versions (01 lakehouse, 02 Modules 2-6)
site/                        built demo page, deployed to GitHub Pages
docs/                        assumptions and design notes
tests/                       generator, pipeline and module tests
```

## License

MIT
