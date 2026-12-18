import numpy as np

from nandlake.config import load_default_config
from nandlake.generator import ate, genealogy
from nandlake.generator.mechanisms import MECHANISMS
from nandlake.generator.run import generate


def test_die_grid_stays_inside_usable_area():
    cfg = load_default_config()
    grid = genealogy.die_grid(cfg.wafer)
    assert 300 < len(grid) < 600
    assert grid.r_norm.max() < 1.0
    assert not grid.duplicated(["die_x", "die_y"]).any()


def test_generation_is_deterministic(small_cfg):
    a, b = generate(small_cfg), generate(small_cfg)
    assert a.die_truth.equals(b.die_truth)
    assert a.ate["WS1"].equals(b.ate["WS1"])


def test_genealogy_is_consistent(small_run, small_cfg):
    t = small_run.die_truth
    assert len(small_run.lots) == small_cfg.fab.n_lots
    assert len(small_run.wafers) == small_cfg.fab.n_lots * small_cfg.fab.wafers_per_lot
    assert t.die_uid.is_unique
    assert set(t.wafer_id) == set(small_run.wafers.wafer_id)
    # Packages only hold dies from one lot, and only dies that passed wafer sort.
    pk = small_run.packages.merge(t.drop(columns=["package_id"]), on="die_uid")
    assert (pk.groupby("package_id").lot_id.nunique() == 1).all()
    assert (pk.ws2_bin == ate.PASS_BIN).all()


def test_flow_order_is_respected(small_run):
    t = small_run.die_truth
    assert t.loc[t.ws1_bin != ate.PASS_BIN, "ws2_bin"].isna().all()
    assert t.loc[t.ws2_bin != ate.PASS_BIN, "ft_bin"].isna().all()
    assert not t.loc[~t.shipped, "field_fail"].any()
    ws2_dies = small_run.ate["WS2"][["wafer_id", "die_x", "die_y"]].drop_duplicates()
    assert len(ws2_dies) == int((t.ws1_bin == ate.PASS_BIN).sum())


def test_mechanisms_drive_matching_bins(small_run):
    t = small_run.die_truth
    gross = t[t.primary_mechanism == "gross_defect"]
    assert (gross.final_bin == 2).mean() > 0.95
    ret = t[t.retention > 1.3]
    assert (ret.final_bin != ate.PASS_BIN).mean() > 0.8
    for m in MECHANISMS:
        assert (t[m] >= 0).all()


def test_marginal_dies_escape_more_than_healthy_dies(small_run):
    s = small_run.die_truth[small_run.die_truth.shipped]
    marginal = s[s.retention > 0.8].field_fail_prob.mean()
    healthy = s[s.retention < 0.3].field_fail_prob.mean()
    assert marginal > 20 * healthy


def test_ate_records_match_program(small_run):
    ws1 = small_run.ate["WS1"]
    assert set(ws1.test_num) == {t.test_num for t in ate.tests_for("WS1")}
    assert set(ws1.pass_fail) <= {"P", "F"}
    assert np.isfinite(ws1.value).all()
