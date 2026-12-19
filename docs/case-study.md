# Case study: NAND Intelligence Lakehouse

A two-page summary for interviews: the problem, what was built, what the numbers say, and
what was learned. Code: this repo. Live demo: https://ravirs.github.io/nand-intelligence-lakehouse/

## The problem

A NAND test floor produces millions of measurements per lot across wafer sort (WS1, WS2),
package test and field returns. Yield and test engineers keep asking the same questions:

* Which wafer-map patterns are we seeing, and which tool or chamber is behind them?
* Which dies will escape test and fail in the field?
* Which tests can we skip without shipping more defects (DPPM)?
* When a die fails, what is the root cause, and what evidence supports it?

Real fab data is confidential, and without ground truth you cannot tell whether a model is
right or merely confident. So the project starts with a generator that plants known root
causes: an etch chamber that hurts retention, a tester that overkills leakage, edge litho
loss and others. Every downstream model can then be scored against that truth. Public real
datasets are used afterwards to check that the methods transfer.

## What was built

| Layer | Implementation |
|---|---|
| Data | Synthetic ATE and MES generator with genealogy (lot → wafer → die → package), 196k dies, 2.55M test rows |
| Lakehouse | Bronze/silver/gold Delta tables: delta-rs + DuckDB locally, Auto Loader + Unity Catalog on Databricks |
| Yield intelligence | Wafer-map classifier, per-bin commonality analysis, XGBoost field-escape model |
| Adaptive test | WS1-only risk model, counterfactual skip-test simulation, operating point at a DPPM budget |
| Defect intelligence | Unsupervised segmentation (PaDiM-style, PatchCore on real images), similar-defect search |
| FA copilot | Evidence-numbered investigator (SQL, RAG, defect search), an optional Claude layer, an MCP server |
| MLOps | MLflow tracking, YAML evaluation gates, champion/challenger registry (Unity Catalog on Databricks) |

The same Python package runs locally, in CI and in three Databricks notebooks. CI runs 35
tests on every push. The demo site is built from the run outputs.

## Results

**On synthetic data (scored against the planted truth)**

* Commonality analysis finds ETCH-C (10x retention fails) and tester ATE-07 (12x leakage).
* The top 5% of field-risk scores hold 68% of field failures.
* Adaptive test saves 11.6% of test time for +145 DPPM. Random skipping at the same rate
  costs +3,600 DPPM.
* Defect segmentation scores image AUROC 0.997 and pixel AUROC 0.987.
* The FA copilot's top hypothesis matches the true mechanism on 94% of failing dies.

**On public real data**

| Dataset | Result | Lesson |
|---|---|---|
| MixedWM38 wafer maps | Trained only on synthetic maps: macro-F1 0.27 with the default generator, **0.89 once calibrated to the fab**. Trained on real maps: 0.98 | A generator is only as useful as its calibration |
| UCI SECOM sensors | ROC-AUC 0.70 under shuffled CV, 0.59 on a time-ordered holdout | Process drift: validation must respect time |
| MVTec AD textures | PatchCore + ResNet-18: image AUROC 0.84 / 0.98 / 1.00 (grid / tile / leather) | Hand-crafted features fit aligned arrays; real images need pretrained features |

## The key decision: calibrating the generator

The first transfer test failed: a classifier trained on synthetic maps scored macro-F1 0.27
on real wafers. Comparing summary statistics showed why. The generator assumed a healthy
line, with about 1% background fails. The real fab has about 8% on clean wafers and about
19% around patterns. It also has stronger patterns, smaller donut rings, Loc clusters near
the edge and patchy Random fallout.

Rather than train on real maps, `calibrate_profile` estimates a fab profile from summary
statistics of the real *training* split only: fail-rate percentiles, ring profiles, densest-
patch positions and pattern areas. Synthetic maps are then drawn from that profile. Two
rounds took macro-F1 from 0.27 to 0.82, then to 0.89, against a ceiling of 0.98, without a
single real map in training. In a fab, this is how you would bootstrap a classifier for a
new product before you have labelled maps: measure a few statistics, then simulate.

## What I would do next in a real fab

* Calibrate the other generators (parametric drift, tester offsets) the same way, from
  production summary statistics.
* Use the SECOM lesson in production: evaluate every model on a forward time split, and
  monitor drift against the gate thresholds.
* Put the copilot's MCP tools in front of engineers, and log which evidence they accept.
  That log becomes labelled data for the ranking model.

## Talking points (2 minutes)

1. "I built a fab-to-field test analytics platform on a lakehouse, with known root causes, so
   every model can be checked against the truth."
2. "Commonality analysis finds the bad etch chamber and the overkilling tester. Adaptive test
   saves 11.6% of test time at a DPPM cost 25 times lower than random skipping."
3. "On real wafer maps, my default generator transferred badly (F1 0.27). I calibrated it
   from fab summary statistics and reached 0.89 without training on real maps."
4. "SECOM showed that shuffled cross-validation overstates accuracy under drift (0.70 against
   0.59). That is why my splits keep whole lots together, and why time-ordered gates are the
   next step for production."
5. "The FA copilot ranks hypotheses by numbered evidence, and Claude must cite that evidence.
   A check flags any citation that does not exist."
