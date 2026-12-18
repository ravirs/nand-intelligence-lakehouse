"""Evidence tools for the FA copilot: SQL, knowledge retrieval, die profiles, commonality.

The same tools back three front ends: the deterministic investigator, the optional
Claude tool-use loop, and the MCP server. Nothing here reads the ``labels`` schema:
the copilot sees only what a real fab would see.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import resources

import duckdb
import numpy as np
import pandas as pd

from nandlake.data import TableSource, add_positions
from nandlake.generator.ate import BIN_NAMES, TEST_PROGRAM
from nandlake.yield_intel.commonality import commonality

COPILOT_TABLES = [
    "gold.die_summary",
    "gold.die_features",
    "gold.genealogy",
    "gold.wafer_yield",
    "gold.lot_yield",
    "gold.bin_pareto",
    "silver.test_program",
]


# ----------------------------------------------------------------------- retrieval
@dataclass
class KBChunk:
    doc: str
    heading: str
    text: str


def load_kb() -> list[KBChunk]:
    chunks = []
    for f in sorted(resources.files("nandlake.copilot").joinpath("kb").iterdir(), key=lambda p: p.name):
        if not f.name.endswith(".md"):
            continue
        text = f.read_text()
        title = text.splitlines()[0].lstrip("# ").strip()
        for part in re.split(r"\n(?=## )", text):
            heading = part.splitlines()[0].lstrip("# ").strip()
            chunks.append(
                KBChunk(f.name, f"{title} / {heading}" if heading != title else title, part.strip())
            )
    return chunks


class Retriever:
    def __init__(self, chunks: list[KBChunk] | None = None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.chunks = chunks or load_kb()
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.m = self.vec.fit_transform([f"{c.heading}\n{c.text}" for c in self.chunks])

    def search(self, query: str, k: int = 3) -> list[dict]:
        s = (self.m @ self.vec.transform([query]).T).toarray().ravel()
        top = np.argsort(-s)[:k]
        return [
            {
                "doc": self.chunks[i].doc,
                "heading": self.chunks[i].heading,
                "score": round(float(s[i]), 3),
                "text": self.chunks[i].text,
            }
            for i in top
            if s[i] > 0
        ]


# --------------------------------------------------------------------------- toolkit
_READ_ONLY = re.compile(r"^\s*(with|select)\b", re.IGNORECASE)
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|copy|install|load|pragma|call)\b", re.IGNORECASE
)


class FAToolkit:
    def __init__(self, src: TableSource, defect_search=None):
        self.src = src
        self.retriever = Retriever()
        self.defect_search = defect_search  # callable(die_uid, k) -> list[dict], optional
        self.con = duckdb.connect()
        for name in COPILOT_TABLES:
            try:
                self.con.register(name.replace(".", "_"), src.table(name))
            except Exception:  # a table may be missing on a partial lakehouse
                pass
        self._dies = None
        self._commonality: dict[str, pd.DataFrame] = {}

    @property
    def dies(self) -> pd.DataFrame:
        if self._dies is None:
            self._dies = add_positions(self.src.table("gold.die_summary"))
        return self._dies

    # -- tools ------------------------------------------------------------------
    def sql(self, query: str, limit: int = 50) -> dict:
        """Run a read-only SQL query. Tables: gold_die_summary, gold_die_features, gold_genealogy,
        gold_wafer_yield, gold_lot_yield, gold_bin_pareto, silver_test_program."""
        if not _READ_ONLY.match(query) or _FORBIDDEN.search(query) or ";" in query.strip().rstrip(";"):
            return {"error": "Only a single SELECT/WITH query is allowed."}
        try:
            df = self.con.execute(query).df()
        except Exception as e:  # return the error to the caller instead of raising
            return {"error": str(e)}
        return {"rows": len(df), "columns": list(df.columns), "data": _records(df.head(limit))}

    def search_knowledge(self, query: str, k: int = 3) -> dict:
        """Search the failure-analysis knowledge base."""
        return {"results": self.retriever.search(query, k)}

    def die_profile(self, die_uid: str) -> dict:
        """Genealogy, bins and every parametric value of one die, with margin to each limit."""
        d = self.dies[self.dies.die_uid == die_uid]
        if d.empty:
            return {"error": f"die {die_uid} not found"}
        row = d.iloc[0]
        feats = self.src.table("gold.die_features")
        f = feats[feats.die_uid == die_uid]
        params = []
        if not f.empty:
            for t in TEST_PROGRAM:
                col = f"{t.insertion.lower()}_{t.test_name.lower()}"
                v = f.iloc[0].get(col)
                if v is None or pd.isna(v):
                    continue
                pop = feats[col].dropna()
                params.append(
                    {
                        "test": t.test_name,
                        "insertion": t.insertion,
                        "value": round(float(v), 4),
                        "units": t.units,
                        "hi_limit": t.hi_limit,
                        "fails": bool(v > t.hi_limit),
                        "percentile": round(float((pop < v).mean() * 100), 1),
                    }
                )
        keep = [
            "die_uid",
            "lot_id",
            "wafer_id",
            "die_x",
            "die_y",
            "r_norm",
            "product",
            "litho_tool",
            "etch_chamber",
            "depo_tool",
            "ws1_tester_id",
            "package_id",
            "ws1_bin",
            "ws2_bin",
            "ft_bin",
            "final_bin",
            "shipped",
        ]
        info = {k: _py(row[k]) for k in keep if k in row}
        info["final_bin_name"] = BIN_NAMES.get(int(row.final_bin), "?")
        return {"die": info, "parametrics": params}

    def wafer_summary(self, wafer_id: str) -> dict:
        """Yield, bins, tools and radial profile of one wafer."""
        w = self.dies[self.dies.wafer_id == wafer_id]
        if w.empty:
            return {"error": f"wafer {wafer_id} not found"}
        ring = np.minimum((w.r_norm * 5).astype(int), 4)
        return {
            "wafer_id": wafer_id,
            "lot_id": w.lot_id.iloc[0],
            "tools": {c: w[c].iloc[0] for c in ["litho_tool", "etch_chamber", "depo_tool"]},
            "dies": int(len(w)),
            "ws1_yield": round(float((w.ws1_bin == 1).mean()), 4),
            "final_yield": round(float(w.shipped.mean()), 4),
            "final_bins": {BIN_NAMES[int(k)]: int(v) for k, v in w.final_bin.value_counts().items()},
            "yield_by_radius_ring": {
                int(k): round(float(v), 3) for k, v in w.groupby(ring).shipped.mean().items()
            },
        }

    def lot_summary(self, lot_id: str) -> dict:
        """Yield and bin pareto of one lot compared with all other lots."""
        lot = self.dies[self.dies.lot_id == lot_id]
        if lot.empty:
            return {"error": f"lot {lot_id} not found"}
        rest = self.dies[self.dies.lot_id != lot_id]

        def pareto(x):
            return {
                BIN_NAMES[int(k)]: round(float(v), 4)
                for k, v in x.final_bin.value_counts(normalize=True).items()
            }

        return {
            "lot_id": lot_id,
            "product": lot["product"].iloc[0],
            "wafers": int(lot.wafer_id.nunique()),
            "final_yield": round(float(lot.shipped.mean()), 4),
            "other_lots_yield": round(float(rest.shipped.mean()), 4),
            "bin_share": pareto(lot),
            "other_lots_bin_share": pareto(rest),
        }

    def commonality_scan(self, lot_id: str | None = None) -> dict:
        """Which tool, chamber or tester is over-represented in fails (whole fab or one lot)."""
        key = lot_id or "__all__"
        if key not in self._commonality:
            d = self.dies if lot_id is None else self.dies[self.dies.lot_id == lot_id]
            self._commonality[key] = commonality(d)
        c = self._commonality[key]
        cols = ["factor", "level", "bin", "fail_rate", "others_rate", "ratio", "p_value", "significant"]
        return {"scope": lot_id or "all lots", "findings": _records(c[cols])}

    def similar_defects(self, die_uid: str, k: int = 5) -> dict:
        """Past defects that look like this die's inspection image (needs the defect index)."""
        if self.defect_search is None:
            return {"error": "defect image index not loaded"}
        return {"die_uid": die_uid, "matches": self.defect_search(die_uid, k)}

    # -- tool schemas for the Claude API and MCP -----------------------------------
    TOOL_SPECS = {
        "sql": {"query": ("string", "One read-only SELECT or WITH query.")},
        "search_knowledge": {"query": ("string", "What to look up in the FA knowledge base.")},
        "die_profile": {"die_uid": ("string", "Die id such as L260001-W03-X10Y07.")},
        "wafer_summary": {"wafer_id": ("string", "Wafer id such as L260001-W03.")},
        "lot_summary": {"lot_id": ("string", "Lot id such as L260001.")},
        "commonality_scan": {"lot_id": ("string", "Optional lot id; omit for all lots.")},
        "similar_defects": {"die_uid": ("string", "Die id with an inspection image.")},
    }

    def call(self, name: str, args: dict) -> dict:
        if name not in self.TOOL_SPECS:
            return {"error": f"unknown tool {name}"}
        return getattr(self, name)(**args)


def _py(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: _py(v) for k, v in r.items()} for r in df.to_dict("records")]
