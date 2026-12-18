"""One way to read lakehouse tables, locally (Delta files) or on Databricks (Unity Catalog).

Every analytics module takes a ``TableSource`` so the same code runs in both places:

    src = LocalSource("data/lakehouse")                 # laptop / CI
    src = SparkSource(spark, catalog="nand_intelligence")  # Databricks notebook
    dies = src.table("gold.die_summary")                # -> pandas DataFrame
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from nandlake.config import load_default_config
from nandlake.generator.genealogy import die_grid


class TableSource(Protocol):
    def table(self, name: str) -> pd.DataFrame: ...


class LocalSource:
    def __init__(self, lakehouse_root: str | Path):
        from nandlake.lakehouse.storage import Lakehouse

        self.lh = Lakehouse(lakehouse_root)
        self._cache: dict[str, pd.DataFrame] = {}

    def table(self, name: str) -> pd.DataFrame:
        if name not in self._cache:
            layer, tbl = name.split(".", 1)
            self._cache[name] = self.lh.read(layer, tbl).to_pandas()
        return self._cache[name].copy()


class SparkSource:
    def __init__(self, spark, catalog: str = "nand_intelligence"):
        self.spark, self.catalog = spark, catalog
        self._cache: dict[str, pd.DataFrame] = {}

    def table(self, name: str) -> pd.DataFrame:
        if name not in self._cache:
            self._cache[name] = self.spark.table(f"{self.catalog}.{name}").toPandas()
        return self._cache[name].copy()


@lru_cache(maxsize=1)
def die_positions() -> pd.DataFrame:
    """die_x, die_y -> x_mm, y_mm, r_norm, theta for the default wafer layout."""
    return die_grid(load_default_config().wafer)[["die_x", "die_y", "x_mm", "y_mm", "r_norm", "theta"]]


def add_positions(df: pd.DataFrame) -> pd.DataFrame:
    pos = die_positions()
    out = df.merge(pos, on=["die_x", "die_y"], how="left")
    out["edge_distance"] = 1.0 - out["r_norm"]
    return out


def lot_split(lots: pd.Series, test_frac: float = 0.3, seed: int = 7) -> np.ndarray:
    """Boolean test mask that keeps whole lots together, so no lot leaks across the split."""
    uniq = np.array(sorted(lots.unique()))
    rng = np.random.default_rng(seed)
    n_test = max(1, int(round(test_frac * len(uniq))))
    test_lots = set(rng.choice(uniq, size=n_test, replace=False))
    return lots.isin(test_lots).to_numpy()
