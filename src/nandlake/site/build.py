"""Build the static GitHub Pages site from a results directory.

nandlake-site --results data/results --out site
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

from nandlake.site.figures import build_all

REPO = "https://github.com/ravirs/nand-intelligence-lakehouse"


def md_to_html(md: str) -> str:
    """Tiny Markdown subset: headings, bullets, numbered lists, bold, italics, paragraphs."""
    out, in_ul, in_ol = [], False, False

    def inline(s):
        s = html.escape(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"\*(.+?)\*", r"<em>\1</em>", s)
        return re.sub(r"\[(E\d+)\]", r'<span class="cite">\1</span>', s)

    def close():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
        if in_ol:
            out.append("</ol>")
        in_ul = in_ol = False

    for line in md.splitlines():
        if line.startswith("#"):
            close()
            level = min(len(line) - len(line.lstrip("#")) + 2, 5)
            out.append(f"<h{level}>{inline(line.lstrip('# '))}</h{level}>")
        elif line.startswith("- "):
            if not in_ul:
                close()
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{inline(line[2:])}</li>")
        elif re.match(r"^\d+\. ", line):
            if not in_ol:
                close()
                out.append("<ol>")
                in_ol = True
            item = re.sub(r"^\d+\. ", "", line)
            out.append(f"<li>{inline(item)}</li>")
        elif line.strip():
            close()
            out.append(f"<p>{inline(line)}</p>")
        else:
            close()
    close()
    return "\n".join(out)


CSS = """
:root{color-scheme:light;--bg:#ffffff;--card:#f7f7f5;--text:#191919;--text2:#5c5c5c;--line:#e4e4e0;
--accent:#257de0;--good:#008a17;--warn:#b26b00}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#141414;--card:#1f1f1f;--text:#efefef;
--text2:#a5a5a5;--line:#333;--accent:#338ced;--good:#0aac23;--warn:#d28e05}
 figure img{background:#fff;border-radius:6px}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:1040px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:2.2rem;line-height:1.2;margin:0 0 8px}h2{margin:56px 0 8px;font-size:1.5rem}
h3{margin:28px 0 6px}.lede{font-size:1.15rem;color:var(--text2);max-width:760px}
.note{border-left:3px solid var(--warn);padding:8px 14px;background:var(--card);color:var(--text2);margin:20px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:24px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile .v{font-size:1.8rem;font-weight:700}.tile .k{color:var(--text2);font-size:.9rem}
figure{margin:20px 0}figure img{width:100%;height:auto}figcaption{color:var(--text2);font-size:.9rem}
table{border-collapse:collapse;width:100%;font-size:.92rem;margin:12px 0}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line)}th{color:var(--text2);font-weight:600}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.pass{color:var(--good);font-weight:600}.fail{color:var(--warn);font-weight:600}
.report{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:4px 22px 12px;font-size:.95rem}
.cite{font-size:.78rem;background:var(--accent);color:#fff;border-radius:4px;padding:0 4px;margin-left:2px}
code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.88rem}
pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;overflow:auto}
nav a{color:var(--accent);margin-right:14px;text-decoration:none}a{color:var(--accent)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px}@media(max-width:800px){.grid2{grid-template-columns:1fr}}
"""


def _pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def build(results_dir: Path, out: Path) -> Path:
    r = json.loads((results_dir / "results.json").read_text())
    figs = build_all(results_dir, out / "assets", r)
    m2, m3, m4, m5 = r["module2"], r["module3"], r["module4"], r["module5"]
    wc, fmod = m2["wafer_classifier"], m2["failure_model"]
    op = m3["operating_point"]
    seg = m4["segmentation"]

    tiles = [
        (
            f"{wc['metrics']['macro_f1']:.2f}",
            "wafer-map macro-F1 (9 classes, trained only on synthetic maps)",
        ),
        (
            _pct(fmod["metrics"]["capture_top5pct"]),
            f"field failures caught by screening the riskiest 5% "
            f"(heuristic: {_pct(fmod['baseline']['capture_top5pct'])})",
        ),
        (
            f"{op['time_saved_pct']:.0f}%",
            f"test time saved for +{op['dppm_increase']:.0f} DPPM "
            f"(random skipping: +{op['random_dppm_increase']:.0f})",
        ),
        (f"{seg['image_auroc']:.3f}", "defect detection image AUROC, no defect labels used"),
        (f"{seg['retrieval_precision_at_5']:.2f}", "similar-defect retrieval precision@5"),
        (_pct(m5["top1_agreement"]), "FA copilot's top hypothesis matches the true mechanism"),
    ]
    tiles_html = "".join(
        f'<div class="tile"><div class="v">{v}</div><div class="k">{html.escape(k)}</div></div>'
        for v, k in tiles
    )

    com_rows = "".join(
        f"<tr><td>{c['factor']}</td><td>{c['level']}</td><td>{c['bin']}</td><td class=num>{_pct(c['fail_rate'], 1)}</td>"
        f"<td class=num>{_pct(c['others_rate'], 1)}</td><td class=num>{c['p_value']:.1e}</td></tr>"
        for c in m2["commonality"]
    )
    life_rows = ""
    for name, block in [
        ("wafer_classifier", wc),
        ("failure_model", fmod),
        ("risk_model", m3["risk_model"]),
        ("defect_segmentation", m4),
    ]:
        lc = block["lifecycle"]
        checks = ", ".join(f"{c['metric']} {c['value']:.3f} ≥ {c['threshold']:.3f}" for c in lc["checks"])
        status = '<span class="pass">pass</span>' if lc["gates_passed"] else '<span class="fail">fail</span>'
        promo = {True: "champion", False: "not promoted", None: "not tracked"}[lc.get("promoted")]
        life_rows += (
            f"<tr><td>{name}</td><td>{status}</td><td>{html.escape(checks)}</td><td>{promo}</td></tr>"
        )

    ex = m5["examples"]
    reports = "".join(
        f"<h3>{html.escape(title)}: <code>{html.escape(ex[k]['target'])}</code></h3>"
        f'<div class="report">{md_to_html(ex[k]["markdown"])}</div>'
        for k, title in [
            ("retention_die", "A die that failed post-bake retention"),
            ("worst_lot", "The worst lot"),
        ]
    )
    top_feats = ", ".join(list(fmod["top_features"])[:5])

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NAND Intelligence Lakehouse</title><meta name="description" content="AI-powered NAND test, yield and failure analytics on synthetic and open semiconductor data.">
<style>{CSS}</style></head><body><main>
<nav><a href="{REPO}">GitHub repo</a><a href="#lakehouse">Lakehouse</a><a href="#yield">Yield</a>
<a href="#adaptive">Adaptive test</a><a href="#defects">Defects</a><a href="#copilot">FA copilot</a><a href="#mlops">MLOps</a></nav>
<h1>NAND Intelligence Lakehouse</h1>
<p class="lede">A public reference implementation of AI-powered semiconductor test, yield and failure analytics:
a Delta lakehouse of synthetic NAND test data, models for wafer maps, escapes and defects, an adaptive test
simulator, an evidence-based failure-analysis copilot, and an MLflow model lifecycle. Everything here was
produced by one run of <code>nandlake-run</code> on the default synthetic fab.</p>
<p class="note">All NAND data is synthetic, generated with documented assumptions and planted root causes so
every model can be checked against ground truth. It is not real electrical test data and does not describe any
real product or company. See the <a href="{REPO}/blob/main/docs/synthetic-data-assumptions.md">assumptions</a>.</p>
<div class="tiles">{tiles_html}</div>

<h2 id="lakehouse">1. Test data lakehouse</h2>
<p>20 lots, 500 wafers, 196,000 dies and 2.5 million ATE rows across wafer sort (WS1), post-bake sort (WS2) and
final test (FT), with retests, tester artefacts and corrupt raw values. Bronze keeps raw files with lineage, silver
types, de-duplicates and quarantines, gold holds per-die results, a wide feature table, genealogy
(lot → wafer → die → package with process tools) and yield tables. The same design runs locally on delta-rs and
DuckDB and on Databricks with Auto Loader and Unity Catalog.</p>

<h2 id="yield">2. Yield intelligence</h2>
<figure><img src="assets/{figs["wafers"]}" alt="Wafer maps by spatial signature"><figcaption>An XGBoost classifier
on 50 hand-built wafer-map features (region densities, radial and angular profiles, line projections, cluster
geometry), trained only on synthetic maps and scored on the 500 lakehouse wafers: accuracy
{_pct(wc["metrics"]["accuracy"])}, macro-F1 {wc["metrics"]["macro_f1"]:.2f}. The same extractor accepts WM-811K maps.</figcaption></figure>
<div class="grid2">
<figure><img src="assets/{figs["commonality"]}" alt="Commonality ratios"><figcaption>Commonality analysis tests
every factor against every fail bin and surfaces both planted causes: the drifting etch chamber and the
miscalibrated tester.</figcaption></figure>
<figure><img src="assets/{figs["radial"]}" alt="Yield by radius and etch chamber"><figcaption>The radial profile
points at the mechanism: ETCH-C loses yield only at the wafer edge.</figcaption></figure></div>
<table><tr><th>Factor</th><th>Worst level</th><th>Bin</th><th>Fail rate</th><th>Others</th><th>p-value</th></tr>{com_rows}</table>
<figure><img src="assets/{figs["capture"]}" alt="Escape capture curve"><figcaption>Field-failure prediction for
shipped dies, held-out lots: ROC-AUC {fmod["metrics"]["roc_auc"]:.3f}, PR-AUC {fmod["metrics"]["pr_auc"]:.3f}
against {fmod["baseline"]["pr_auc"]:.3f} for the margin-to-limit heuristic. Top features: {html.escape(top_feats)}.</figcaption></figure>

<h2 id="adaptive">3. Adaptive testing</h2>
<figure><img src="assets/{figs["frontier"]}" alt="Adaptive test frontier"><figcaption>A risk model that sees only
WS1 data (ROC-AUC {m3["risk_model"]["metrics"]["roc_auc"]:.3f}) decides which dies can skip the bake insertion and
FT cycling. With a budget of +{m3["dppm_budget"]:.0f} DPPM over the {m3["baseline_dppm"]:.0f} DPPM baseline, the chosen
operating point skips {_pct(op["skip_rate"])} of dies and saves {op["time_saved_pct"]:.1f}% of test time. Skipping the
same number of dies at random would add {op["random_dppm_increase"]:.0f} DPPM. Outcomes of tests the real flow never
ran are simulated from the latent die physics, which only synthetic data allows.</figcaption></figure>

<h2 id="defects">4. Defect intelligence</h2>
<figure><img src="assets/{figs["defects"]}" alt="Defect segmentation examples"><figcaption>A PaDiM-style model fitted
on good images only (per-pixel filter-bank statistics, Mahalanobis anomaly map): image AUROC {seg["image_auroc"]:.3f},
pixel AUROC {seg["pixel_auroc"]:.3f}, mean IoU {seg["mean_iou"]:.2f}. Region embeddings (shape, contrast,
orientation histograms) feed a cosine nearest-neighbour index with precision@5 of
{seg["retrieval_precision_at_5"]:.2f} on defect type. MVTec AD categories load into the same pipeline.</figcaption></figure>

<h2 id="copilot">5. FA copilot</h2>
<p>The copilot gathers evidence first (SQL over gold tables, die and wafer profiles, commonality, knowledge-base
retrieval, similar defects), numbers it, scores mechanisms by independent support, and cites evidence ids in every
claim. Over {m5["n_evaluated"]} failing dies its top hypothesis matched the true mechanism {_pct(m5["top1_agreement"])} of
the time. The same tools are served over MCP (<code>nandlake-mcp</code>), and an optional Claude layer writes the
narrative or runs a tool-use loop for free-form questions. The reports below are the rule-based version.</p>
{reports}

<h2 id="mlops">6. Enterprise MLOps</h2>
<p>Every model is trained inside an MLflow run, checked against evaluation gates, registered only if it passes, and
promoted to the <code>champion</code> alias only if it is at least as good as the current champion. On Databricks the
registry is Unity Catalog.</p>
<table><tr><th>Model</th><th>Gates</th><th>Checks</th><th>Registry</th></tr>{life_rows}</table>

<h2>Run it yourself</h2>
<pre>pip install -e ".[all]"
nandlake-generate --out data
nandlake-pipeline --landing data/landing --lakehouse data/lakehouse
nandlake-run --lakehouse data/lakehouse --out data/results
nandlake-fa L260004                       # investigate a lot
nandlake-site --results data/results --out site</pre>
<p>Source and Databricks notebooks: <a href="{REPO}">{REPO}</a>. Full pipeline runtime for Modules 2 to 6:
{r["runtime_s"]:.0f} s on a laptop-class CPU.</p>
</main></body></html>"""
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page)
    (out / ".nojekyll").write_text("")
    return out / "index.html"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the static demo site.")
    ap.add_argument("--results", default="data/results")
    ap.add_argument("--out", default="site")
    args = ap.parse_args(argv)
    print(build(Path(args.results), Path(args.out)))


if __name__ == "__main__":
    main()
