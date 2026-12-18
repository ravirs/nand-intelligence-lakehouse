# Synthetic NAND data: assumptions and failure mechanisms

This dataset is **synthetic**. It is designed to be structurally realistic (flow, genealogy,
binning, retests, data quality problems) and to contain known, recoverable root causes, so
that every analytics and ML module in this repo can be evaluated against ground truth.
It is **not** a substitute for real NAND electrical test data, and no number in it should be
read as representative of any real product, fab or supplier.

All parameters live in [`src/nandlake/defaults/generator.yaml`](../src/nandlake/defaults/generator.yaml)
and the measurement models in [`src/nandlake/generator/ate.py`](../src/nandlake/generator/ate.py).

## Manufacturing model

| Level   | What is generated | Notes |
|---------|-------------------|-------|
| Lot     | 20 lots, product `TLC-512Gb` or `QLC-1Tb`, fab-out time | Lot-to-lot process shift (hidden) |
| Wafer   | 25 per lot, 300 mm, slot, litho tool, etch chamber, depo tool | Spatial defect signature (hidden) |
| Die     | ~390 per wafer on an 11 x 14 mm grid inside a 3 mm edge exclusion | Six latent mechanism severities |
| Package | 4 (TLC) or 8 (QLC) good dies from one lot stacked per package | Assembly site |

Default size: 196,000 dies, ~34,000 packages, ~2.5 million ATE rows (about 40 s to generate).

## Test flow

| Insertion | Conditions | Tests | Who is tested |
|-----------|-----------|-------|---------------|
| WS1 | Wafer sort, 25 C | continuity, standby/read current, tPROG, tBERS, tR, Vt sigma, fresh RBER, bad blocks | every die |
| WS2 | Wafer sort, 85 C after retention bake | retention RBER, read-disturb RBER | WS1 passes |
| FT  | Packaged, 85 C, after P/E cycling | endurance RBER, hot standby current | dies in packages |

Tests run in continue-on-fail (data collection) mode, so every die has every value at each
insertion it reaches. The **hard bin** is the bin of the first failing test in program order:

| Bin | Name | Main tests |
|-----|------|-----------|
| 1 | PASS | |
| 2 | OPEN_SHORT | CONT_OPEN_SHORT |
| 3 | LEAKAGE | ICC_STANDBY, ICC_READ, ICC_STANDBY_HOT |
| 4 | TIMING | TPROG, TBERS, TR |
| 5 | BIT_ERROR | VT_SIGMA, RBER_FRESH, BAD_BLOCKS |
| 6 | RETENTION_DISTURB | RETENTION_RBER, READ_DISTURB_RBER |
| 7 | ENDURANCE | ENDURANCE_RBER |

About 60% of dies that fail WS1 are retested once with fresh measurement noise; the last
valid measurement wins.

## Failure mechanisms

Each die carries a dimensionless severity per mechanism. Around 1.0 is where the matching
test starts to fail. Measurement noise blurs that line, which produces both **overkill**
(good dies failed) and **escapes** (marginal dies shipped).

| Mechanism | Physical story | Injected root cause to discover | Seen by |
|-----------|----------------|---------------------------------|---------|
| `gross_defect` | Particles, scratches: opens and shorts | Wafer spatial signatures (WM-811K classes) | CONT_OPEN_SHORT, ICC_READ, BAD_BLOCKS |
| `wl_leakage` | Word-line to word-line leakage | Partly co-located with signatures | ICC_STANDBY, TBERS, BAD_BLOCKS |
| `slow_program` | Litho CD variation, slow and wide Vt | `LITH-03` has a strong centre-to-edge gradient | TPROG, TR, VT_SIGMA |
| `retention` | Thin or damaged tunnel oxide, charge loss | `ETCH-C` drifts and weakens oxide near the wafer edge | RETENTION_RBER (WS2) |
| `read_disturb` | Susceptibility to neighbour reads | `DEPO-02` is slightly worse | READ_DISTURB_RBER (WS2) |
| `endurance` | Trap generation under P/E cycling | ~10% of lots had an anneal excursion | ENDURANCE_RBER (FT) |

Spatial signatures use the WM-811K class names (`Center`, `Donut`, `Edge-Loc`, `Edge-Ring`,
`Loc`, `Near-full`, `Random`, `Scratch`, `none`) so wafer-map models can move between this
data and the public dataset.

### Measurement artefacts (not defects)

* Tester `ATE-07` reads standby current about 4 uA high, causing extra LEAKAGE fails.
* Raw files contain unreadable values (`""`, `NaN`, `#####`, `-9.99e+37`) at 0.05% and
  re-transmitted duplicate rows at the same rate. Silver quarantines and de-duplicates them.

## Field failures (escapes)

Each shipped die gets a field-failure probability:

```
logit p = -10 + 5.5 retention^2 + 4.5 read_disturb^2 + 4.5 endurance^2 + 2.5 wl_leakage^2
```

Healthy dies sit near 50-100 DPPM; dies that only just passed WS2 or FT carry percent-level
risk. Overall field DPPM in the default run is about 2,400. This is deliberately far higher
than real NAND quality levels so that escape models have enough positives to learn from.

## Ground truth and leakage

Everything hidden (lot shift, anneal excursion, wafer signature, etch drift, die severities,
primary mechanism, field failure) is written to `landing/truth/` and loaded into a separate
`labels` schema. Gold tables and model features must never read from `labels`; only
evaluation code does.

## Known simplifications

* Block- and page-level data is summarised as a bad-block count and RBER values per die.
* No trim, redundancy repair or soft binning; one test program version.
* Measurements are independent Gaussian noise around a linear response to severity.
* Field failure is a single Bernoulli draw, with no time-to-failure distribution yet.
