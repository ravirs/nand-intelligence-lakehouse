"""Evidence-first failure-analysis investigations.

``investigate()`` gathers evidence with the toolkit, numbers each piece (E1, E2, ...),
scores candidate mechanisms by how many independent pieces support them, and writes a
report in which every claim cites its evidence. It is deterministic and needs no LLM.
``nandlake.copilot.llm`` can then hand the same evidence pack to Claude to write a
richer narrative, still citing the same evidence ids.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from nandlake.copilot.toolkit import FAToolkit

TEST_TO_MECHANISM = {
    "CONT_OPEN_SHORT": "gross_defect",
    "ICC_READ": "wl_leakage",
    "ICC_STANDBY": "wl_leakage",
    "ICC_STANDBY_HOT": "wl_leakage",
    "BAD_BLOCKS": "wl_leakage",
    "TBERS": "wl_leakage",
    "TPROG": "slow_program",
    "TR": "slow_program",
    "VT_SIGMA": "slow_program",
    "RBER_FRESH": "slow_program",
    "RETENTION_RBER": "retention",
    "READ_DISTURB_RBER": "read_disturb",
    "ENDURANCE_RBER": "endurance",
}
BIN_TO_MECHANISM = {
    "OPEN_SHORT": "gross_defect",
    "LEAKAGE": "wl_leakage",
    "TIMING": "slow_program",
    "BIT_ERROR": "slow_program",
    "RETENTION_DISTURB": "retention",
    "ENDURANCE": "endurance",
}
MECHANISM_QUERY = {
    "gross_defect": "gross defects wafer spatial signature particle scratch",
    "wl_leakage": "word-line leakage tester correlation standby current",
    "slow_program": "slow program threshold distribution litho critical dimension",
    "retention": "data retention charge loss etch chamber tunnel oxide edge",
    "read_disturb": "read disturb deposition dielectric",
    "endurance": "endurance program erase cycling anneal excursion",
}
MECHANISM_DOC = {
    "gross_defect": "gross_defects.md",
    "wl_leakage": "leakage.md",
    "slow_program": "slow_program.md",
    "retention": "retention.md",
    "read_disturb": "read_disturb.md",
    "endurance": "endurance.md",
}
FACTOR_COLUMN = {
    "etch_chamber": "etch_chamber",
    "litho_tool": "litho_tool",
    "depo_tool": "depo_tool",
    "ws1_tester_id": "ws1_tester_id",
}


@dataclass
class Evidence:
    id: str
    kind: str
    title: str
    data: dict


@dataclass
class Hypothesis:
    mechanism: str
    score: int
    support: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


@dataclass
class Report:
    target: str
    target_type: str
    evidence: list[Evidence]
    hypotheses: list[Hypothesis]
    markdown: str

    def evidence_json(self) -> str:
        return json.dumps([e.__dict__ for e in self.evidence], default=str, indent=1)


class _Builder:
    def __init__(self):
        self.ev: list[Evidence] = []
        self.hyp: dict[str, Hypothesis] = {}

    def add(self, kind, title, data) -> str:
        eid = f"E{len(self.ev) + 1}"
        self.ev.append(Evidence(eid, kind, title, data))
        return eid

    def support(self, mech, eid, pts, reason):
        h = self.hyp.setdefault(mech, Hypothesis(mech, 0))
        h.score += pts
        if eid not in h.support:
            h.support.append(eid)
        h.reasons.append(f"{reason} [{eid}]")


def _target_type(target: str) -> str:
    if re.fullmatch(r"L\d+-W\d+-X\d+Y\d+", target):
        return "die"
    if re.fullmatch(r"L\d+-W\d+", target):
        return "wafer"
    if re.fullmatch(r"L\d+", target):
        return "lot"
    return "question"


def _commonality_support(b: _Builder, tk: FAToolkit, scope_lot: str | None, tools: dict):
    c = tk.commonality_scan(scope_lot)
    eid = b.add("commonality", f"Commonality scan ({c['scope']})", c)
    for f in c["findings"]:
        if not f["significant"]:
            continue
        mech = BIN_TO_MECHANISM.get(f["bin"])
        if mech is None:
            continue
        matches = tools is None or tools.get(f["factor"]) == f["level"]
        # For a die or wafer, equipment evidence only strengthens a mechanism its own tests show.
        if matches and (tools is None or mech in b.hyp):
            b.support(
                mech,
                eid,
                2,
                f"{f['factor']} {f['level']} shows {f['ratio']:.1f}x the {f['bin']} rate "
                f"of other levels (p={f['p_value']:.1e})",
            )
    return c


def investigate(tk: FAToolkit, target: str) -> Report:
    b = _Builder()
    ttype = _target_type(target)

    if ttype == "die":
        prof = tk.die_profile(target)
        if "error" in prof:
            return Report(target, ttype, [], [], f"**{prof['error']}**")
        e1 = b.add("die_profile", f"Die profile {target}", prof)
        die = prof["die"]
        first_fail = True
        for p in prof["parametrics"]:  # program order, so the first fail is the binning test
            mech = TEST_TO_MECHANISM.get(p["test"])
            if p["fails"]:
                pts = 4 if first_fail else 1
                first_fail = False
                b.support(
                    mech,
                    e1,
                    pts,
                    f"fails {p['test']} at {p['insertion']} ({p['value']} {p['units']} "
                    f"against limit {p['hi_limit']})",
                )
            elif p["percentile"] >= 97 and p["insertion"] in ("WS2", "FT"):
                b.support(mech, e1, 1, f"{p['test']} passes but sits at the {p['percentile']}th percentile")
        ws = tk.wafer_summary(die["wafer_id"])
        e2 = b.add("wafer_summary", f"Wafer {die['wafer_id']}", ws)
        rings = ws["yield_by_radius_ring"]
        if die["r_norm"] > 0.75 and rings and rings[max(rings)] < rings[min(rings)] - 0.05:
            for m in ("retention", "slow_program"):
                if m in b.hyp:
                    b.support(m, e2, 1, "die sits at the wafer edge, where this wafer loses most yield")
        tools = {k: die.get(v) for k, v in FACTOR_COLUMN.items()}
        _commonality_support(b, tk, None, tools)
        if "gross_defect" in b.hyp and tk.defect_search is not None:
            sim = tk.similar_defects(target)
            if "error" not in sim:
                b.add("similar_defects", "Similar past defects", sim)

    elif ttype == "wafer":
        ws = tk.wafer_summary(target)
        if "error" in ws:
            return Report(target, ttype, [], [], f"**{ws['error']}**")
        e1 = b.add("wafer_summary", f"Wafer {target}", ws)
        bins = {k: v for k, v in ws["final_bins"].items() if k != "PASS"}
        for name, n in sorted(bins.items(), key=lambda kv: -kv[1])[:2]:
            if name in BIN_TO_MECHANISM:
                b.support(BIN_TO_MECHANISM[name], e1, 2, f"{n} dies end in bin {name}")
        _commonality_support(b, tk, None, ws["tools"])

    elif ttype == "lot":
        ls = tk.lot_summary(target)
        if "error" in ls:
            return Report(target, ttype, [], [], f"**{ls['error']}**")
        e1 = b.add("lot_summary", f"Lot {target}", ls)
        for name, share in ls["bin_share"].items():
            other = ls["other_lots_bin_share"].get(name, 0.0)
            if name in BIN_TO_MECHANISM and share > 1.5 * other and share > 0.01:
                b.support(
                    BIN_TO_MECHANISM[name],
                    e1,
                    2,
                    f"bin {name} is {share:.1%} of dies against {other:.1%} on other lots",
                )
        _commonality_support(b, tk, target, None)

    else:
        kb = tk.search_knowledge(target, k=4)
        e1 = b.add("knowledge", "Knowledge base search", kb)
        for r in kb["results"]:
            for mech, q in MECHANISM_QUERY.items():
                if r["doc"].split(".")[0] in q.replace(" ", "_") or mech.split("_")[0] in r["doc"]:
                    b.support(mech, e1, 1, f"question matches '{r['heading']}'")
        _commonality_support(b, tk, None, None)

    hyps = sorted(b.hyp.values(), key=lambda h: -h.score)
    for h in hyps[:2]:
        doc = MECHANISM_DOC[h.mechanism]
        chunks = [
            {"doc": c.doc, "heading": c.heading, "text": c.text}
            for c in tk.retriever.chunks
            if c.doc == doc and any(w in c.heading for w in ("Investigation", "Containment", "check"))
        ]
        eid = b.add("knowledge", f"Knowledge: {h.mechanism}", {"results": chunks})
        h.support.append(eid)
    return Report(target, ttype, b.ev, hyps, _render(target, ttype, b.ev, hyps))


def _render(target, ttype, ev, hyps) -> str:
    lines = [f"# FA investigation: {target}", "", f"Target type: {ttype}. Evidence items: {len(ev)}.", ""]
    if not hyps:
        lines += ["No mechanism has supporting evidence. The unit looks normal on every recorded test.", ""]
    else:
        top = hyps[0]
        lines += [
            "## Most likely mechanism",
            "",
            f"**{top.mechanism}** (score {top.score}), supported by {', '.join(top.support)}.",
            "",
        ]
        lines += [f"- {r}" for r in top.reasons] + [""]
        if len(hyps) > 1:
            lines += ["## Other candidates", ""]
            for h in hyps[1:4]:
                lines.append(f"- **{h.mechanism}** (score {h.score}): " + "; ".join(h.reasons[:3]))
            lines.append("")
        kb = next((e for e in reversed(ev) if e.kind == "knowledge" and top.mechanism in e.title), None)
        if kb and kb.data["results"]:
            lines += ["## Recommended next steps", ""]
            for r in kb.data["results"]:
                body = "\n".join(r["text"].splitlines()[1:]).strip()
                lines += [f"From *{r['heading']}* [{kb.id}]:", "", body, ""]
    lines += ["## Evidence", ""] + [f"- **{e.id}** {e.kind}: {e.title}" for e in ev]
    return "\n".join(lines)
