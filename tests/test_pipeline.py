import pandas as pd

from nandlake.lakehouse.pipeline import run_bronze
from nandlake.lakehouse.storage import Lakehouse


def test_all_layers_are_built(built_lakehouse):
    _, lh_root, stats = built_lakehouse
    tables = Lakehouse(lh_root).tables()
    for name in [
        "bronze.ate_raw",
        "silver.ate_results",
        "silver.ate_quarantine",
        "gold.die_summary",
        "gold.die_features",
        "gold.genealogy",
        "gold.wafer_yield",
        "gold.lot_yield",
        "gold.bin_pareto",
        "labels.die_truth",
    ]:
        assert name in tables, name
        assert tables[name] > 0, name


def test_bronze_ingestion_is_incremental(built_lakehouse):
    landing, lh_root, _ = built_lakehouse
    lh = Lakehouse(lh_root)
    before = lh.tables()["bronze.ate_raw"]
    stats = run_bronze(landing, lh)
    assert stats["ate_files_new"] == 0
    assert lh.tables()["bronze.ate_raw"] == before


def test_corrupt_values_are_quarantined_not_dropped(built_lakehouse):
    _, lh_root, stats = built_lakehouse
    q = Lakehouse(lh_root).read("silver", "ate_quarantine").to_pandas()
    assert len(q) > 0
    assert set(q.reject_reason) <= {"unparseable_value", "nan_value", "tester_sentinel_value"}
    assert stats["silver"]["bronze_duplicates_removed"] > 0


def test_one_final_measurement_per_die_and_test(built_lakehouse):
    _, lh_root, _ = built_lakehouse
    con = Lakehouse(lh_root).connect(("silver",))
    dup = con.execute(
        "SELECT count(*) FROM (SELECT die_uid, insertion, test_num FROM silver_ate_results "
        "WHERE is_final GROUP BY ALL HAVING count(*) > 1)"
    ).fetchone()[0]
    assert dup == 0


def test_gold_bins_agree_with_ground_truth(built_lakehouse):
    _, lh_root, _ = built_lakehouse
    lh = Lakehouse(lh_root)
    gold = lh.read("gold", "die_summary").to_pandas()
    truth = lh.read("labels", "die_truth").to_pandas()
    m = gold.merge(truth[["die_uid", "final_bin", "shipped"]], on="die_uid", suffixes=("", "_true"))
    assert len(m) == len(truth)
    # Quarantined raw values can change a handful of bins; everything else must match.
    assert (m.final_bin == m.final_bin_true).mean() > 0.998
    assert (m.shipped == m.shipped_true).mean() > 0.998


def test_feature_table_is_wide_and_unique(built_lakehouse):
    _, lh_root, _ = built_lakehouse
    f = Lakehouse(lh_root).read("gold", "die_features").to_pandas()
    assert f.die_uid.is_unique
    assert {"ws1_icc_standby", "ws2_retention_rber", "ft_endurance_rber"} <= set(f.columns)
    assert pd.api.types.is_float_dtype(f.ws1_tprog)
