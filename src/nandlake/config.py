"""Typed configuration for the synthetic NAND data generator."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class Product(BaseModel):
    name: str
    weight: float = Field(gt=0)
    dies_per_package: int = Field(ge=1)


class ProcessTools(BaseModel):
    litho: list[str]
    etch: list[str]
    depo: list[str]


class FabConfig(BaseModel):
    n_lots: int = Field(ge=1)
    wafers_per_lot: int = Field(ge=1, le=25)
    products: list[Product]
    process_tools: ProcessTools
    drifting_etch_chamber: str
    anneal_excursion_lot_rate: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _chamber_exists(self) -> FabConfig:
        if self.drifting_etch_chamber not in self.process_tools.etch:
            raise ValueError("drifting_etch_chamber must be one of process_tools.etch")
        return self


class WaferConfig(BaseModel):
    diameter_mm: float = 300.0
    edge_exclusion_mm: float = 3.0
    die_width_mm: float = 11.0
    die_height_mm: float = 14.0
    signature_weights: dict[str, float]


class AteConfig(BaseModel):
    testers: list[str]
    sites_per_touchdown: int = 8
    offset_tester: str
    offset_tester_icc_shift_ua: float = 4.0
    retest_on_fail_rate: float = Field(0.6, ge=0, le=1)
    corrupt_value_rate: float = Field(0.0005, ge=0, le=0.1)
    test_program_version: str = "NANDTP-3.4.1"


class ReliabilityConfig(BaseModel):
    field_fail_base_logit: float = -10.0


class GeneratorConfig(BaseModel):
    seed: int = 42
    start_date: date
    fab: FabConfig
    wafer: WaferConfig
    ate: AteConfig
    reliability: ReliabilityConfig = ReliabilityConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> GeneratorConfig:
        with open(path) as fh:
            return cls.model_validate(yaml.safe_load(fh))

    def scaled(self, n_lots: int | None = None, wafers_per_lot: int | None = None) -> GeneratorConfig:
        """Return a copy with a smaller or larger fab, for tests and quick demos."""
        fab = self.fab.model_copy(
            update={
                k: v for k, v in {"n_lots": n_lots, "wafers_per_lot": wafers_per_lot}.items() if v is not None
            }
        )
        return self.model_copy(update={"fab": fab})


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "defaults" / "generator.yaml"


def load_default_config() -> GeneratorConfig:
    return GeneratorConfig.from_yaml(DEFAULT_CONFIG_PATH)
