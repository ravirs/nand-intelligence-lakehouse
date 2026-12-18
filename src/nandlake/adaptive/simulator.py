"""Adaptive test-flow simulation: skip expensive reliability tests for low-risk dies.

The question a test-cost owner asks: "If we stop running the bake/retention insertion
(WS2) and the cycling endurance test (FT) on dies our model says are safe, how much test
time do we save and how many more bad parts reach customers?"

Method

1. **Risk model** (XGBoost) trained only on information available after WS1: WS1
   parametrics, die position and process genealogy. Target: the die fails WS2 or FT, or
   fails in the field. Whole lots are held out for evaluation.
2. **Counterfactual outcomes.** For every WS1-passing die we need to know whether it
   would fail each skippable test. Observed results are used where they exist; where the
   real flow never ran a test (e.g. FT on a die that failed WS2), the outcome is simulated
   from the die's latent severities with the generator's own measurement model. This is
   only possible because the data is synthetic, and it is documented as such.
3. **Policy sweep.** Dies with risk below a threshold skip WS2 and FT endurance. A skipped
   die that would have failed a skipped test now ships. Field quality is the *expected*
   number of field failures, sum of each shipped die's latent failure probability, which
   gives smooth curves instead of noisy counts.
4. **Comparison** with skipping the same number of dies at random, which shows how much
   of the saving is due to the model rather than to skipping itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nandlake.config import load_default_config
from nandlake.data import lot_split
from nandlake.generator import ate
from nandlake.generator.mechanisms import MECHANISMS, field_fail_probability
from nandlake.yield_intel.failure_model import capture_at, design_matrix

SKIPPABLE = {"WS2": ["RETENTION_RBER", "READ_DISTURB_RBER"], "FT": ["ENDURANCE_RBER"]}
WS1_TIME_MS = sum(t.test_time_ms for t in ate.tests_for("WS1"))
# Fixed overhead per insertion: handling, bake and cycling time amortised per die (assumption).
INSERTION_OVERHEAD_MS = {"WS1": 300.0, "WS2": 900.0, "FT": 1500.0}


def _test_time(insertion: str, names: list[str] | None = None) -> float:
    return sum(t.test_time_ms for t in ate.tests_for(insertion) if names is None or t.test_name in names)


def counterfactual_outcomes(d: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """For WS1-pass dies: would it fail each skippable test, and its latent field-failure risk."""
    w = d[d.ws1_bin == 1].reset_index(drop=True).copy()
    rng = np.random.default_rng(seed)
    sev = w[list(MECHANISMS)]
    for ins, names in {
        "WS2": ["RETENTION_RBER", "READ_DISTURB_RBER"],
        "FT": ["ENDURANCE_RBER", "ICC_STANDBY_HOT"],
    }.items():
        values, fails = ate.measure(ins, sev, rng)
        tests = ate.tests_for(ins)
        for j, t in enumerate(tests):
            if t.test_name not in names:
                continue
            col = f"{ins.lower()}_{t.test_name.lower()}"
            observed = w[col].to_numpy(dtype=float) if col in w else np.full(len(w), np.nan)
            v = np.where(np.isnan(observed), values[:, j], observed)
            w[f"fail_{col}"] = v > t.hi_limit
    w["p_field"] = field_fail_probability(w, load_default_config().reliability.field_fail_base_logit)
    w["fails_ws2"] = w.fail_ws2_retention_rber | w.fail_ws2_read_disturb_rber
    w["fails_ft_endurance"] = w.fail_ft_endurance_rber
    w["fails_ft_other"] = w.fail_ft_icc_standby_hot
    w["later_bad"] = w.fails_ws2 | w.fails_ft_endurance | w.fails_ft_other | w.field_fail.fillna(False)
    return w


@dataclass
class RiskModel:
    model: object
    categories: dict
    metrics: dict


def train_risk_model(w: pd.DataFrame, seed: int = 0) -> tuple[RiskModel, np.ndarray, np.ndarray]:
    """Returns the model, out-of-sample risk for every die (lot-held-out), and the test mask."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    from xgboost import XGBClassifier

    X, cats = design_matrix(w, insertions=("WS1",))
    y = w.later_bad.astype(int).to_numpy()
    test = lot_split(w.lot_id, 0.3, seed=seed + 3)
    params = dict(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        eval_metric="aucpr",
        random_state=seed,
    )
    model = XGBClassifier(**params).fit(X[~test], y[~test])
    # Two-fold over the lot split so every die gets an out-of-sample risk for the simulation.
    risk = np.empty(len(w))
    risk[test] = model.predict_proba(X[test])[:, 1]
    other = XGBClassifier(**params).fit(X[test], y[test])
    risk[~test] = other.predict_proba(X[~test])[:, 1]
    metrics = {
        "roc_auc": float(roc_auc_score(y[test], risk[test])),
        "pr_auc": float(average_precision_score(y[test], risk[test])),
        "capture_top10pct": capture_at(y[test], risk[test], 0.10),
        "base_rate": float(y.mean()),
    }
    return RiskModel(model, cats, metrics), risk, test


def evaluate_policy(w: pd.DataFrame, skip: np.ndarray) -> dict:
    """Outcome of skipping WS2 and FT endurance on the dies where ``skip`` is True."""
    ws2_t = _test_time("WS2") + INSERTION_OVERHEAD_MS["WS2"]
    ft_end_t = _test_time("FT", ["ENDURANCE_RBER"]) + INSERTION_OVERHEAD_MS["FT"]
    ft_other_t = _test_time("FT", ["ICC_STANDBY_HOT"])
    tested = ~skip
    # Tested dies follow the real flow; skipped dies only see the cheap FT test.
    reaches_ft = tested & ~w.fails_ws2.to_numpy() | skip
    ships = np.where(
        tested,
        ~w.fails_ws2 & ~w.fails_ft_endurance & ~w.fails_ft_other,
        ~w.fails_ft_other,
    )
    time_ms = (
        WS1_TIME_MS
        + INSERTION_OVERHEAD_MS["WS1"]
        + tested * ws2_t
        + reaches_ft * ft_other_t
        + (reaches_ft & tested & ~w.fails_ws2.to_numpy()) * ft_end_t
    )
    shipped = int(ships.sum())
    exp_ff = float(w.p_field.to_numpy()[ships].sum())
    escapes = int((skip & ships & (w.fails_ws2 | w.fails_ft_endurance).to_numpy()).sum())
    return {
        "skip_rate": float(skip.mean()),
        "test_time_ms_per_die": float(time_ms.mean()),
        "shipped": shipped,
        "test_escapes": escapes,
        "expected_field_fails": exp_ff,
        "expected_dppm": 1e6 * exp_ff / max(shipped, 1),
    }


def sweep(w: pd.DataFrame, risk: np.ndarray, thresholds=None, seed: int = 5) -> pd.DataFrame:
    thresholds = thresholds if thresholds is not None else np.quantile(risk, np.linspace(0, 0.95, 20))
    base = evaluate_policy(w, np.zeros(len(w), bool))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(w))
    rows = []
    for th in thresholds:
        skip = risk < th
        r = evaluate_policy(w, skip)
        rand = np.zeros(len(w), bool)
        rand[order[: int(skip.sum())]] = True
        rr = evaluate_policy(w, rand)
        rows.append(
            {
                "threshold": float(th),
                **r,
                "time_saved_pct": 100 * (1 - r["test_time_ms_per_die"] / base["test_time_ms_per_die"]),
                "dppm_increase": r["expected_dppm"] - base["expected_dppm"],
                "random_dppm_increase": rr["expected_dppm"] - base["expected_dppm"],
                "random_test_escapes": rr["test_escapes"],
            }
        )
    return pd.DataFrame(rows)


def choose_operating_point(frontier: pd.DataFrame, max_dppm_increase: float) -> pd.Series:
    """Largest time saving whose DPPM increase stays inside the quality budget."""
    ok = frontier[frontier.dppm_increase <= max_dppm_increase]
    return (ok if len(ok) else frontier.head(1)).sort_values("time_saved_pct").iloc[-1]


def test_value_table(d: pd.DataFrame) -> pd.DataFrame:
    """Static test-elimination view for WS1: how many dies each test catches alone."""
    rows = []
    tests = ate.tests_for("WS1")
    fails = pd.DataFrame({t.test_name: d[f"ws1_{t.test_name.lower()}"] > t.hi_limit for t in tests}).fillna(
        False
    )
    any_other = {t.test_name: fails.drop(columns=t.test_name).any(axis=1) for t in tests}
    for t in tests:
        f = fails[t.test_name]
        unique = int((f & ~any_other[t.test_name]).sum())
        rows.append(
            {
                "test_name": t.test_name,
                "test_time_ms": t.test_time_ms,
                "fail_rate": float(f.mean()),
                "unique_catches": unique,
                "ms_per_unique_catch": t.test_time_ms * len(d) / unique if unique else np.inf,
            }
        )
    return pd.DataFrame(rows).sort_values("unique_catches")
