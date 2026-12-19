"""Tests for Modules 2-6 on a small lakehouse (8 lots x 5 wafers).

The end-to-end run takes about half a minute, so it is built once per session.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nandlake.config import load_default_config
from nandlake.copilot.investigator import investigate
from nandlake.copilot.toolkit import FAToolkit, Retriever
from nandlake.data import LocalSource, add_positions, lot_split
from nandlake.defects import anomaly as an
from nandlake.defects import images as di
from nandlake.generator.run import generate, write_landing
from nandlake.lakehouse.pipeline import run_all as build_lakehouse
from nandlake.mlops.lifecycle import Lifecycle, check_gates
from nandlake.yield_intel import commonality as cm
from nandlake.yield_intel import wafermaps as wm


@pytest.fixture(scope="session")
def mid_lakehouse(tmp_path_factory) -> Path:
    cfg = load_default_config().scaled(n_lots=8, wafers_per_lot=5)
    root = tmp_path_factory.mktemp("mid")
    landing = write_landing(generate(cfg), root, cfg)
    build_lakehouse(landing, root / "lakehouse")
    return root / "lakehouse"


@pytest.fixture(scope="session")
def src(mid_lakehouse):
    return LocalSource(mid_lakehouse)


@pytest.fixture(scope="session")
def results(mid_lakehouse, tmp_path_factory):
    from nandlake.run_modules import run_all

    out = tmp_path_factory.mktemp("results")
    res = run_all(LocalSource(mid_lakehouse), out, Lifecycle.local(out / "mlruns"))
    return res, out


# ---------- Module 2: yield intelligence ----------


def test_synthetic_wafer_maps_cover_every_class():
    maps, labels = wm.synth_maps(20, seed=3)
    assert set(labels) == set(wm.CLASSES)
    assert len(maps) == len(labels)
    assert all(np.isin(np.unique(m), [0, 1, 2]).all() for m in maps)


def test_wafer_classifier_beats_chance_on_held_out_maps():
    tm, tl = wm.synth_maps(60, seed=1)
    vm, vl = wm.synth_maps(20, seed=2)
    model = wm.train_classifier(tm, tl)
    acc = np.mean(np.asarray(wm.predict(model, vm)) == np.asarray(vl))
    assert acc > 0.6


def test_commonality_finds_planted_etch_c_edge_loss(src):
    dies = src.table("gold.die_summary")
    hits = cm.commonality(dies)
    etch = hits[hits.factor == "etch_chamber"]
    assert "ETCH-C" in set(etch.level)
    prof = cm.radial_profile(add_positions(dies), by="etch_chamber")
    edge = prof[prof.ring == prof.ring.max()].set_index("etch_chamber").final_yield
    assert edge["ETCH-C"] < edge.drop("ETCH-C").min()


def test_lot_split_keeps_lots_together(src):
    dies = src.table("gold.die_summary")
    is_test = lot_split(dies.lot_id)
    per_lot = pd.Series(is_test).groupby(dies.lot_id.to_numpy()).nunique()
    assert (per_lot == 1).all()
    assert 0 < is_test.mean() < 1


def test_module2_metrics_and_gates(results):
    res, out = results
    m2 = res["module2"]
    assert m2["wafer_classifier"]["metrics"]["macro_f1"] > 0.7
    fm_ = m2["failure_model"]["metrics"]
    assert fm_["roc_auc"] > 0.8
    assert fm_["capture_top5pct"] > 0.4
    assert (out / "tables" / "commonality.csv").exists()


# ---------- Module 3: adaptive test ----------


def test_adaptive_policy_beats_random_skipping(results):
    res, out = results
    op = res["module3"]["operating_point"]
    assert op["dppm_increase"] <= res["module3"]["dppm_budget"]
    assert op["random_dppm_increase"] >= op["dppm_increase"]
    frontier = pd.read_csv(out / "tables" / "adaptive_frontier.csv")
    later = frontier[frontier.skip_rate >= 0.2]
    assert (later.dppm_increase < later.random_dppm_increase).all()


# ---------- Module 4: defect intelligence ----------


def test_padim_lite_segments_synthetic_defects():
    rng = np.random.default_rng(0)
    good = np.stack([di.make_image(None, rng)[0] for _ in range(120)])
    model = an.PadimLite.fit(good[:80], good[80:], q=0.998)
    pairs = [di.make_image(k, rng) for k in ("particle", "stain", "scratch") for _ in range(4)]
    imgs = np.stack([p[0] for p in pairs])
    masks = np.stack([p[1] for p in pairs])
    m = an.segmentation_metrics(
        model,
        np.concatenate([good[100:], imgs]),
        np.concatenate([np.zeros_like(good[100:], bool), masks]),
        np.r_[np.zeros(20, bool), np.ones(len(imgs), bool)],
    )
    assert m["image_auroc"] > 0.9
    assert m["mean_iou"] > 0.4


def test_defect_index_returns_nearest_first():
    v = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    idx = an.DefectIndex(v, ["a", "b", "c"])
    hits = idx.query(v[0], k=2, exclude="a")
    assert hits[0][0] == "b"


def test_module4_metrics(results):
    res, out = results
    seg = res["module4"]["segmentation"]
    assert seg["image_auroc"] > 0.95
    assert seg["retrieval_precision_at_5"] > 0.8
    assert (out / "defects" / "images.npz").exists()


# ---------- Module 5: FA copilot ----------


def test_sql_tool_is_read_only(src):
    tk = FAToolkit(src)
    assert "error" in tk.sql("DROP TABLE gold_die_summary")
    assert "error" in tk.sql("SELECT 1; DELETE FROM gold_die_summary")
    ok = tk.sql("SELECT count(*) AS n FROM gold_die_summary")
    assert ok["data"][0]["n"] > 0


def test_retriever_finds_retention_doc():
    hits = Retriever().search("charge loss after bake at the wafer edge", k=3)
    assert any("retention" in h["doc"].lower() or "retention" in h["text"].lower() for h in hits)


def test_investigator_cites_evidence(src):
    tk = FAToolkit(src)
    dies = src.table("gold.die_summary")
    target = dies[dies.final_bin != 1].die_uid.iloc[0]
    rep = investigate(tk, target)
    assert rep.hypotheses
    assert "E1" in rep.markdown


def test_module5_agreement(results):
    res, out = results
    assert res["module5"]["top1_agreement"] > 0.8
    assert (out / "copilot" / "retention_die.md").exists()


# ---------- Module 6: MLOps ----------


def test_gates_compare_against_baseline():
    ok = check_gates(
        "failure_model", {"roc_auc": 0.9, "capture_top5pct": 0.6, "pr_auc": 0.07, "baseline_pr_auc": 0.05}
    )
    bad = check_gates(
        "failure_model", {"roc_auc": 0.9, "capture_top5pct": 0.6, "pr_auc": 0.04, "baseline_pr_auc": 0.05}
    )
    assert ok.passed and not bad.passed


def test_registry_promotes_only_gated_models(results):
    res, _ = results
    lifes = [
        res["module2"]["wafer_classifier"]["lifecycle"],
        res["module2"]["failure_model"]["lifecycle"],
        res["module3"]["risk_model"]["lifecycle"],
    ]
    for life in lifes:
        if life["gates_passed"]:
            assert life["version"] is not None and life["promoted"]
        else:
            assert life["version"] is None and not life["promoted"]
    assert any(life["promoted"] for life in lifes)


def test_llm_check_scores_reports_without_calling_claude(mid_lakehouse, tmp_path, monkeypatch):
    """The Claude check runs end to end with a stand-in model that echoes the rules."""
    from nandlake.copilot import llm, llm_check

    def fake_report(rep, effort="high"):
        top = rep.hypotheses[0].mechanism if rep.hypotheses else "none"
        return f"Finding [E1] and [E99].\n\nPrimary mechanism: {top}"

    monkeypatch.setattr(llm, "write_report", fake_report)
    monkeypatch.setattr(llm, "ask", lambda tk, q, effort="high": "Edge loss [E1].")
    llm_check.main(["--lakehouse", str(mid_lakehouse), "--n", "3", "--out", str(tmp_path)])
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["n"] == 3 and s["reports_with_citations"] == 1.0
    assert s["claude_top1_agreement"] == s["rules_top1_agreement"]
    assert s["reports_with_invented_ids"] == 3  # E99 does not exist and is flagged
    assert llm_check.score_report("Primary mechanism: retention", 2)["primary"] == "retention"
