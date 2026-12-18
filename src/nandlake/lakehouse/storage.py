"""Thin helpers over delta-rs so pipeline code reads like SQL over named tables."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pyarrow as pa
from deltalake import DeltaTable, write_deltalake


class Lakehouse:
    """A directory of Delta tables laid out as <root>/<layer>/<table>."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, layer: str, table: str) -> Path:
        return self.root / layer / table

    def exists(self, layer: str, table: str) -> bool:
        return (self.path(layer, table) / "_delta_log").exists()

    def write(
        self, layer: str, table: str, data: pa.Table | pa.RecordBatchReader, mode: str = "overwrite"
    ) -> int:
        if isinstance(data, pa.RecordBatchReader):  # duckdb >= 1.4 returns a reader from .arrow()
            data = data.read_all()
        p = self.path(layer, table)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_deltalake(str(p), data, mode=mode, schema_mode="overwrite" if mode == "overwrite" else None)
        return data.num_rows

    def read(self, layer: str, table: str) -> pa.Table:
        return DeltaTable(str(self.path(layer, table))).to_pyarrow_dataset().to_table()

    def connect(self, layers: tuple[str, ...] = ("bronze", "silver", "gold")) -> duckdb.DuckDBPyConnection:
        """A DuckDB connection with every existing table registered as a view <layer>_<table>."""
        con = duckdb.connect()
        for layer in layers:
            d = self.root / layer
            if not d.exists():
                continue
            for t in sorted(p.name for p in d.iterdir() if (p / "_delta_log").exists()):
                ds = DeltaTable(str(d / t)).to_pyarrow_dataset()
                con.register(f"{layer}_{t}", ds)
        return con

    def tables(self) -> dict[str, int]:
        out = {}
        for layer in ("bronze", "silver", "gold", "labels"):
            d = self.root / layer
            if d.exists():
                for p in sorted(d.iterdir()):
                    if (p / "_delta_log").exists():
                        out[f"{layer}.{p.name}"] = DeltaTable(str(p)).to_pyarrow_dataset().count_rows()
        return out
