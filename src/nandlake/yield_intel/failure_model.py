"""Field-failure (escape) prediction for shipped dies with XGBoost.

Target: ``labels.die_truth.field_fail`` for dies that passed final test. Features:
every final parametric value from WS1, WS2 and FT, die position, and one-hot process
genealogy. The split keeps whole lots on one side so the model cannot memorise lot
effects. Reported metrics are the ones a quality team acts on: ROC-AUC, PR-AUC, and the
share of field failures caught when screening the riskiest 1% and 5% of shipped dies.
A "margin to limit" heuristic is the baseline the model has to beat.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nandlake.data import TableSource, add_positions, lot_split
from nandlake.generator.ate import TEST_PROGRAM

CATEGORICAL = ["litho_tool", "etch_chamber", "depo_tool", "product", "ws1_tester_id"]
POSITION = ["r_norm", "edge_distance", "x_mm", "y_mm"]


def feature_names(insertions: tuple[str, ...] = ("WS1", "WS2", "FT")) -> list[str]:
    return [f"{t.insertion.lower()}_{t.test_name.lower()}" for t in TEST_PROGRAM if t.insertion in insertions]


def die_dataset(src: TableSource) -> pd.DataFrame:
    """gold.die_summary + gold.die_features + positions + ground truth, one row per die."""
    d = src.table("gold.die_summary").merge(src.table("gold.die_features"), on="die_uid", how="left")
    truth = src.table("labels.die_truth")
    keep = [
        "die_uid",
        "primary_mechanism",
        "field_fail",
        "retention",
        "read_disturb",
        "endurance",
        "wl_leakage",
        "slow_program",
        "gross_defect",
    ]
    d = d.merge(truth[keep], on="die_uid", how="left")
    return add_positions(d)


def design_matrix(d: pd.DataFrame, insertions=("WS1", "WS2", "FT"), categories: dict | None = None):
    X = d[feature_names(insertions) + POSITION].astype(float).copy()
    cats = categories or {c: sorted(d[c].dropna().unique().tolist()) for c in CATEGORICAL if c in d}
    for c, levels in cats.items():
        for lv in levels:
            X[f"{c}={lv}"] = (d[c] == lv).astype(float)
    return X, cats


def margin_to_limit(d: pd.DataFrame, insertions=("WS2", "FT")) -> np.ndarray:
    """Baseline risk: how close the die's worst reliability test came to its upper limit."""
    worst = None
    for t in TEST_PROGRAM:
        if t.insertion in insertions and np.isfinite(t.hi_limit):
            col = f"{t.insertion.lower()}_{t.test_name.lower()}"
            sd = d[col].std() or 1.0
            z = (d[col] - t.hi_limit) / sd
            worst = z if worst is None else np.maximum(worst, z)
    return np.nan_to_num(np.asarray(worst, dtype=float), nan=-10.0)


def capture_at(y: np.ndarray, score: np.ndarray, frac: float) -> float:
    k = max(1, int(round(frac * len(y))))
    top = np.argsort(-score)[:k]
    return float(y[top].sum() / max(y.sum(), 1))


@dataclass
class FailureModelResult:
    model: object
    categories: dict
    metrics: dict
    baseline: dict
    feature_importance: pd.Series
    test_scores: pd.DataFrame = field(repr=False)


def _metrics(y, s) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    return {
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        "capture_top1pct": capture_at(y, s, 0.01),
        "capture_top5pct": capture_at(y, s, 0.05),
        "positives": int(y.sum()),
        "n": int(len(y)),
    }


def train_failure_model(d: pd.DataFrame, seed: int = 0) -> FailureModelResult:
    from xgboost import XGBClassifier

    shipped = d[d.shipped].reset_index(drop=True)
    X, cats = design_matrix(shipped)
    y = shipped.field_fail.astype(int).to_numpy()
    test = lot_split(shipped.lot_id, 0.3, seed=seed + 7)
    pos_w = (len(y[~test]) - y[~test].sum()) / max(y[~test].sum(), 1)
    model = XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        scale_pos_weight=min(pos_w, 50.0),
        eval_metric="aucpr",
        random_state=seed,
    )
    model.fit(X[~test], y[~test])
    s = model.predict_proba(X[test])[:, 1]
    base = margin_to_limit(shipped[test])
    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    scores = shipped.loc[test, ["die_uid", "lot_id", "primary_mechanism", "field_fail"]].assign(
        risk=s, baseline_margin=base
    )
    return FailureModelResult(model, cats, _metrics(y[test], s), _metrics(y[test], base), imp, scores)


# ---------------------------------------------------------------------------- SECOM
def load_secom(data_path: str, labels_path: str) -> tuple[pd.DataFrame, np.ndarray]:
    """UCI SECOM: 1,567 runs x 590 process sensors, label -1 pass / 1 fail."""
    X = pd.read_csv(data_path, sep=r"\s+", header=None)
    y = (pd.read_csv(labels_path, sep=r"\s+", header=None)[0].to_numpy() == 1).astype(int)
    return X, y


def secom_baseline(X: pd.DataFrame, y: np.ndarray, seed: int = 0) -> dict:
    """Time-ordered split (SECOM rows are chronological) and an XGBoost classifier."""
    from xgboost import XGBClassifier

    X = X.loc[:, X.isna().mean() < 0.5]
    X = X.loc[:, X.std() > 0]
    cut = int(0.7 * len(X))
    pos_w = (cut - y[:cut].sum()) / max(y[:cut].sum(), 1)
    m = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.5,
        scale_pos_weight=pos_w,
        random_state=seed,
    )
    m.fit(X.iloc[:cut], y[:cut])
    return _metrics(y[cut:], m.predict_proba(X.iloc[cut:])[:, 1])
