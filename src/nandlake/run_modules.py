"""Run Modules 2 to 6 end to end on a lakehouse and save every result.

    nandlake-run --lakehouse data/lakehouse --out data/results

Writes, under ``--out``:

* ``results.json``           every metric, gate check and promotion decision
* ``tables/*.csv``           commonality, adaptive frontier, test value, wafer predictions,
                             escape scores, defect matches
* ``defects/images.npz``     inspection images, masks and their metadata
* ``mlruns/``                MLflow tracking store and model registry (SQLite)

The same ``run_all`` is called from the Databricks notebooks with a ``SparkSource`` and a
Unity Catalog lifecycle.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nandlake.adaptive import simulator as sim
from nandlake.data import LocalSource, TableSource
from nandlake.defects import anomaly as an
from nandlake.defects import images as di
from nandlake.mlops.lifecycle import Lifecycle, check_gates
from nandlake.yield_intel import commonality as cm
from nandlake.yield_intel import failure_model as fm
from nandlake.yield_intel import wafermaps as wm


def _run(lc: Lifecycle | None, name: str):
    """Context manager for an MLflow run, or a no-op when tracking is off."""
    import contextlib

    if lc is None:
        return contextlib.nullcontext(None)
    return lc.mlflow.start_run(run_name=name)


def _finish(lc, model, metrics, run, model_uri):
    if lc is None:
        g = check_gates(model, metrics)
        return {"model": model, "gates_passed": g.passed, "checks": g.checks, "promoted": None}
    d = lc.finish(model, metrics, run.info.run_id, model_uri)
    g = check_gates(model, metrics, lc.gates)
    return {**d.__dict__, "checks": g.checks}


def module2(src: TableSource, out: Path, lc: Lifecycle | None, n_synth: int = 400) -> dict:
    res: dict = {}
    dies = src.table("gold.die_summary")
    dies["ws1_fail"] = dies.ws1_bin != 1
    maps = wm.maps_from_dies(dies)
    truth = src.table("labels.wafer_truth").set_index("wafer_id").spatial_signature
    with _run(lc, "wafer_classifier") as run:
        tm, tl = wm.synth_maps(n_synth, seed=1)
        clf = wm.train_classifier(tm, tl)
        ids = sorted(maps)
        pred = wm.predict(clf, [maps[i] for i in ids])
        ev = wm.evaluate([truth[i] for i in ids], pred)
        metrics = {"macro_f1": ev["macro_f1"], "accuracy": ev["accuracy"]}
        uri = None
        if run is not None:
            import mlflow.xgboost

            lc.mlflow.log_params(
                {"train_maps_per_class": n_synth, "features": wm.feature_matrix(tm[:1]).shape[1]}
            )
            lc.mlflow.log_metrics(metrics)
            lc.mlflow.log_dict(ev, "evaluation.json")
            X1 = pd.DataFrame(wm.feature_matrix([maps[ids[0]]]))
            X1.columns = [f"f{i}" for i in X1.columns]
            info = mlflow.xgboost.log_model(clf, name="model", input_example=X1)
            uri = info.model_uri
        res["wafer_classifier"] = {
            "metrics": metrics,
            "evaluation": ev,
            "lifecycle": _finish(lc, "wafer_classifier", metrics, run, uri),
        }
    pd.DataFrame({"wafer_id": ids, "predicted": pred, "true": [truth[i] for i in ids]}).to_csv(
        out / "tables" / "wafer_predictions.csv", index=False
    )
    np.savez_compressed(out / "wafer_maps.npz", ids=np.array(ids), maps=np.stack([maps[i] for i in ids]))

    com = cm.commonality(dies)
    com.to_csv(out / "tables" / "commonality.csv", index=False)
    res["commonality"] = com.drop(columns=["final_yield_range"]).to_dict("records")
    d = fm.die_dataset(src)
    cm.radial_profile(d, by="etch_chamber").to_csv(out / "tables" / "radial_by_etch.csv", index=False)
    cm.yield_by(dies, "etch_chamber").to_csv(out / "tables" / "yield_by_etch.csv", index=False)

    with _run(lc, "failure_model") as run:
        r = fm.train_failure_model(d)
        metrics = {**r.metrics, **{f"baseline_{k}": v for k, v in r.baseline.items()}}
        uri = None
        if run is not None:
            import mlflow.xgboost

            lc.mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})
            lc.mlflow.log_dict(
                r.feature_importance.head(25).astype(float).to_dict(), "feature_importance.json"
            )
            Xs, _ = fm.design_matrix(d[d.shipped].head(5), categories=r.categories)
            info = mlflow.xgboost.log_model(r.model, name="model", input_example=Xs)
            uri = info.model_uri
        res["failure_model"] = {
            "metrics": r.metrics,
            "baseline": r.baseline,
            "top_features": r.feature_importance.head(10).round(4).astype(float).to_dict(),
            "lifecycle": _finish(lc, "failure_model", metrics, run, uri),
        }
    r.test_scores.to_csv(out / "tables" / "escape_scores.csv", index=False)
    return res, d


def module3(d: pd.DataFrame, out: Path, lc: Lifecycle | None, dppm_budget: float = 150.0) -> dict:
    w = sim.counterfactual_outcomes(d)
    with _run(lc, "risk_model") as run:
        model, risk, test = sim.train_risk_model(w)
        uri = None
        if run is not None:
            import mlflow.xgboost

            lc.mlflow.log_metrics(model.metrics)
            from nandlake.yield_intel.failure_model import design_matrix

            Xs, _ = design_matrix(w.head(5), insertions=("WS1",), categories=model.categories)
            info = mlflow.xgboost.log_model(model.model, name="model", input_example=Xs)
            uri = info.model_uri
        frontier = sim.sweep(w, risk)
        op = sim.choose_operating_point(frontier, dppm_budget)
        if run is not None:
            lc.mlflow.log_metrics(
                {"op_time_saved_pct": float(op.time_saved_pct), "op_dppm_increase": float(op.dppm_increase)}
            )
        life = _finish(lc, "risk_model", model.metrics, run, uri)
    frontier.to_csv(out / "tables" / "adaptive_frontier.csv", index=False)
    tv = sim.test_value_table(d[d.ws1_bin.notna()])
    tv.to_csv(out / "tables" / "test_value.csv", index=False)
    return {
        "risk_model": {"metrics": model.metrics, "lifecycle": life},
        "operating_point": {k: float(v) for k, v in op.items()},
        "dppm_budget": dppm_budget,
        "baseline_dppm": float(frontier.expected_dppm.iloc[0]),
    }


def module4(src: TableSource, out: Path, lc: Lifecycle | None) -> tuple[dict, object]:
    ds = di.generate_image_set(src.table("gold.die_summary"), src.table("labels.wafer_truth"))
    m = ds.meta
    tr = (m.split == "train").to_numpy()
    g = np.flatnonzero(tr)
    h = len(g) // 2
    isd = (m.defect_type != "good").to_numpy()
    with _run(lc, "defect_segmentation") as run:
        model = an.PadimLite.fit(ds.images[g[:h]], ds.images[g[h:]], q=0.998)
        seg = an.segmentation_metrics(model, ds.images[~tr], ds.masks[~tr], isd[~tr])
        mean_img = ds.images[tr].mean(0)
        bad = np.flatnonzero(isd)
        vecs, masks = [], []
        for i in bad:
            s, mk = model.segment(ds.images[i])
            masks.append(mk)
            vecs.append(an.region_embedding(ds.images[i], s, mk, mean_img))
        vecs = np.array(vecs)
        index = an.DefectIndex(vecs, m.image_id.iloc[bad].tolist())
        p5 = an.precision_at_k(index, vecs, m.defect_type.iloc[bad].tolist())
        metrics = {**seg, "retrieval_precision_at_5": p5}
        if run is not None:
            lc.mlflow.log_metrics(metrics)
            np.savez_compressed(
                out / "defects" / "padim_lite.npz",
                mean=model.mean,
                inv_cov=model.inv_cov,
                threshold=model.threshold,
            )
            lc.mlflow.log_artifact(str(out / "defects" / "padim_lite.npz"))
        life = _finish(lc, "defect_segmentation", metrics, run, None)
    di.save(ds, str(out / "defects" / "images.npz"))
    np.savez_compressed(out / "defects" / "pred_masks.npz", idx=bad, masks=np.stack(masks))
    emb = pd.DataFrame(vecs, columns=[f"e{i}" for i in range(vecs.shape[1])])
    emb.insert(0, "image_id", m.image_id.iloc[bad].to_numpy())
    emb.insert(1, "die_uid", m.die_uid.iloc[bad].to_numpy())
    emb.to_csv(out / "defects" / "embeddings.csv", index=False)
    by_type = m[isd].groupby("defect_type").size().to_dict()
    return {
        "segmentation": metrics,
        "images": {"good": int((~isd).sum()), "defect": int(isd.sum()), "by_type": by_type},
        "lifecycle": life,
    }, (index, emb, vecs)


def defect_search_fn(index, emb: pd.DataFrame, vecs: np.ndarray, meta: pd.DataFrame | None = None):
    by_die = {u: i for i, u in enumerate(emb.die_uid)}
    info = meta.set_index("image_id") if meta is not None else None

    def search(die_uid: str, k: int = 5) -> list[dict]:
        if die_uid not in by_die:
            return [{"error": "no inspection image for this die"}]
        i = by_die[die_uid]
        hits = index.query(vecs[i], k=k, exclude=emb.image_id.iloc[i])
        out = []
        for img, sim_ in hits:
            row = {"image_id": img, "similarity": round(sim_, 3)}
            if info is not None:
                r = info.loc[img]
                row.update({"die_uid": r.die_uid, "wafer_id": r.wafer_id, "lot_id": r.lot_id})
            out.append(row)
        return out

    return search


def module5(src: TableSource, out: Path, search) -> dict:
    from nandlake.copilot.investigator import investigate
    from nandlake.copilot.toolkit import FAToolkit

    tk = FAToolkit(src, defect_search=search)
    dies = src.table("gold.die_summary")
    truth = src.table("labels.die_truth").set_index("die_uid").primary_mechanism
    sample = dies[dies.final_bin != 1].sample(300, random_state=1)
    sample = sample[truth.loc[sample.die_uid].to_numpy() != "none"]
    agree = []
    for u in sample.die_uid:
        r = investigate(tk, u)
        agree.append((r.hypotheses[0].mechanism if r.hypotheses else "none") == truth[u])
    examples = {}
    ret = dies[(dies.final_bin == 6) & (dies.etch_chamber == "ETCH-C")].die_uid.iloc[0]
    gross = dies[dies.final_bin == 2].die_uid.iloc[0]
    worst_lot = src.table("gold.lot_yield").sort_values("final_yield").lot_id.iloc[0]
    for name, tgt in {
        "retention_die": ret,
        "gross_defect_die": gross,
        "worst_lot": worst_lot,
        "question": "why do we lose yield at the wafer edge?",
    }.items():
        rep = investigate(tk, tgt)
        examples[name] = {"target": tgt, "markdown": rep.markdown}
        (out / "copilot").mkdir(exist_ok=True)
        (out / "copilot" / f"{name}.md").write_text(rep.markdown)
    return {"top1_agreement": float(np.mean(agree)), "n_evaluated": len(agree), "examples": examples}


def run_all(src: TableSource, out: str | Path, lifecycle: Lifecycle | None = None) -> dict:
    out = Path(out)
    for sub in ("tables", "defects", "copilot"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results: dict = {}
    results["module2"], d = module2(src, out, lifecycle)
    results["module3"] = module3(d, out, lifecycle)
    results["module4"], (index, emb, vecs) = module4(src, out, lifecycle)
    meta = pd.read_csv(out / "defects" / "images_meta.csv")
    results["module5"] = module5(src, out, defect_search_fn(index, emb, vecs, meta))
    results["runtime_s"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1, default=_json_default))
    return results


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run Modules 2-6 (analytics, models, MLOps) on a lakehouse.")
    ap.add_argument("--lakehouse", default="data/lakehouse")
    ap.add_argument("--out", default="data/results")
    ap.add_argument("--no-mlflow", action="store_true", help="skip MLflow tracking and the registry")
    args = ap.parse_args(argv)
    lc = None if args.no_mlflow else Lifecycle.local(Path(args.out) / "mlruns")
    res = run_all(LocalSource(args.lakehouse), args.out, lc)
    print(f"Done in {res['runtime_s']}s. Results in {args.out}/results.json")
    for k, v in [
        ("wafer macro-F1", res["module2"]["wafer_classifier"]["metrics"]["macro_f1"]),
        ("escape capture@5%", res["module2"]["failure_model"]["metrics"]["capture_top5pct"]),
        ("adaptive time saved %", res["module3"]["operating_point"]["time_saved_pct"]),
        ("defect mean IoU", res["module4"]["segmentation"]["mean_iou"]),
        ("copilot agreement", res["module5"]["top1_agreement"]),
    ]:
        print(f"  {k}: {v:.3f}")


if __name__ == "__main__":
    main()
