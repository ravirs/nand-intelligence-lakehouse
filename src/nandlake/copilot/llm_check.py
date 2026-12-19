"""End-to-end check of the copilot's Claude layer against the generator's ground truth.

nandlake-llm-check --lakehouse data/lakehouse --n 8 --out docs/llm_check

For a sample of failing dies with a known root cause it runs the rule-based investigator
and then ``write_report`` (Claude writes the report from the evidence pack), and checks:

* the mechanism Claude ranks first agrees with the ground truth (and with the rules),
* every evidence id Claude cites exists in the pack (no invented evidence),
* the report cites evidence at all.

It also runs one ``ask`` question through the tool-use loop. Needs Claude credentials
(``ant auth login`` or ANTHROPIC_API_KEY); costs a few dollars at most with the defaults.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

from nandlake.copilot.investigator import MECHANISM_DOC, investigate
from nandlake.copilot.toolkit import FAToolkit
from nandlake.data import LocalSource

MECHS = sorted(MECHANISM_DOC)
_CITE = re.compile(r"\bE(\d+)\b")
_PRIMARY = re.compile(r"Primary mechanism:\s*`?([a-z_]+)`?", re.I)


def score_report(text: str, n_evidence: int) -> dict:
    """Parse one Claude report: primary mechanism, cited ids, ids that do not exist."""
    cited = sorted({int(m) for m in _CITE.findall(text)})
    m = _PRIMARY.findall(text)
    primary = m[-1].lower() if m else None
    return {
        "primary": primary if primary in MECHS else None,
        "cited": cited,
        "invented": [c for c in cited if c < 1 or c > n_evidence],
    }


def main(argv: list[str] | None = None) -> None:
    from nandlake.copilot import llm

    ap = argparse.ArgumentParser(description="Check the copilot's Claude layer against ground truth.")
    ap.add_argument("--lakehouse", default="data/lakehouse")
    ap.add_argument("--n", type=int, default=8, help="dies to investigate")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--out", default="data/llm_check")
    ap.add_argument("--question", default="Why do we lose yield at the wafer edge? Which tool is involved?")
    a = ap.parse_args(argv)

    src = LocalSource(a.lakehouse)
    tk = FAToolkit(src)
    dies = src.table("gold.die_summary")
    truth = src.table("labels.die_truth").set_index("die_uid").primary_mechanism
    pool = dies[dies.final_bin != 1].sample(400, random_state=7)
    pool = pool[truth.loc[pool.die_uid].to_numpy() != "none"]
    # One die per mechanism first, so the sample covers every root cause the fab has.
    pool = pool.assign(mech=truth.loc[pool.die_uid].to_numpy())
    pick = pool.groupby("mech").head(1)
    pick = pd.concat([pick, pool.drop(pick.index)]).head(a.n)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for u in pick.die_uid:
        rep = investigate(tk, u)
        t0 = time.time()
        text = llm.write_report(rep, effort=a.effort)
        s = score_report(text, len(rep.evidence))
        rules = rep.hypotheses[0].mechanism if rep.hypotheses else "none"
        rows.append(
            {
                "die": u,
                "truth": truth[u],
                "rules_top1": rules,
                "claude_top1": s["primary"],
                "evidence_items": len(rep.evidence),
                "cited": s["cited"],
                "invented_ids": s["invented"],
                "seconds": round(time.time() - t0, 1),
            }
        )
        (out / f"{u}.md").write_text(text)
        print(json.dumps(rows[-1]))

    t0 = time.time()
    answer = llm.ask(tk, a.question, effort=a.effort)
    (out / "ask.md").write_text(f"**Q:** {a.question}\n\n{answer}\n")
    n = len(rows)
    summary = {
        "model": llm.MODEL,
        "effort": a.effort,
        "n": n,
        "claude_top1_agreement": sum(r["claude_top1"] == r["truth"] for r in rows) / max(n, 1),
        "rules_top1_agreement": sum(r["rules_top1"] == r["truth"] for r in rows) / max(n, 1),
        "reports_with_citations": sum(bool(r["cited"]) for r in rows) / max(n, 1),
        "reports_with_invented_ids": sum(bool(r["invented_ids"]) for r in rows),
        "ask_seconds": round(time.time() - t0, 1),
        "ask_cites_evidence": bool(_CITE.search(answer)),
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
    print("Saved", out)


if __name__ == "__main__":
    main()
