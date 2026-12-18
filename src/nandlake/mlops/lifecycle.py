"""Model lifecycle with MLflow: track, evaluate against gates, register, promote.

Flow for every model:

1. Train and evaluate inside an MLflow run (params, metrics, artifacts, the model).
2. Check the metrics against the model's **evaluation gates** (``defaults/gates.yaml``).
3. If the gates pass, register a new model version and give it the ``challenger`` alias.
4. Compare the challenger with the current ``champion`` on the model's primary metric.
   Promote (move the ``champion`` alias) only when the challenger is at least as good
   within a tolerance. Every decision is written to a promotion log.

Locally the tracking store and registry are a SQLite file. On Databricks, the same code
uses the workspace tracking server and Unity Catalog (``catalog.schema.model`` names).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path

import yaml


@dataclass
class GateResult:
    model: str
    passed: bool
    checks: list[dict]


@dataclass
class PromotionDecision:
    model: str
    registered_name: str | None
    version: str | None
    gates_passed: bool
    primary_metric: str
    challenger_value: float
    champion_value: float | None
    promoted: bool
    reason: str
    run_id: str
    timestamp: float


def load_gates() -> dict:
    text = resources.files("nandlake").joinpath("defaults", "gates.yaml").read_text()
    return yaml.safe_load(text)


def check_gates(model: str, metrics: dict, gates: dict | None = None) -> GateResult:
    spec = (gates or load_gates())[model]
    checks = []
    for metric, rule in spec["gates"].items():
        value = metrics.get(metric)
        if isinstance(rule, dict) and "min_vs" in rule:
            threshold = metrics.get(rule["min_vs"], float("nan")) + rule.get("margin", 0.0)
            ok = value is not None and value >= threshold
        else:
            threshold = float(rule)
            ok = value is not None and value >= threshold
        checks.append({"metric": metric, "value": value, "threshold": threshold, "passed": bool(ok)})
    return GateResult(model, all(c["passed"] for c in checks), checks)


class Lifecycle:
    def __init__(
        self,
        tracking_uri: str | None = None,
        registry_uri: str | None = None,
        experiment: str = "nand-intelligence",
        name_prefix: str = "nandlake",
        log_path: str | Path | None = None,
    ):
        import os

        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        os.environ.setdefault("DO_NOT_TRACK", "true")
        import mlflow

        self.mlflow = mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        if registry_uri:
            mlflow.set_registry_uri(registry_uri)
        mlflow.set_experiment(experiment)
        self.client = mlflow.MlflowClient()
        self.prefix = name_prefix
        self.gates = load_gates()
        self.log_path = Path(log_path) if log_path else None

    @classmethod
    def local(cls, root: str | Path) -> Lifecycle:
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        uri = f"sqlite:///{root / 'mlflow.db'}"
        return cls(tracking_uri=uri, registry_uri=uri, log_path=root / "promotions.jsonl")

    def registered_name(self, model: str) -> str:
        return f"{self.prefix}.{model}" if "." in self.prefix else f"{self.prefix}-{model}"

    def _champion_value(self, name: str, metric: str) -> float | None:
        try:
            mv = self.client.get_model_version_by_alias(name, "champion")
        except Exception:
            return None
        run = self.client.get_run(mv.run_id)
        return run.data.metrics.get(metric)

    def finish(self, model: str, metrics: dict, run_id: str, model_uri: str | None) -> PromotionDecision:
        """Gate, register, and promote the model logged in ``run_id``."""
        spec = self.gates[model]
        primary = spec["primary_metric"]
        tol = float(spec.get("tolerance", 0.0))
        gate = check_gates(model, metrics, self.gates)
        self.client.log_dict(run_id, {"passed": gate.passed, "checks": gate.checks}, "evaluation_gates.json")
        self.client.set_tag(run_id, "gates_passed", str(gate.passed))
        name = self.registered_name(model)
        value = float(metrics[primary])
        if not gate.passed or model_uri is None:
            reason = "failed evaluation gates" if not gate.passed else "no model artifact to register"
            return self._log(
                PromotionDecision(
                    model, None, None, gate.passed, primary, value, None, False, reason, run_id, time.time()
                )
            )
        mv = self.mlflow.register_model(model_uri, name)
        self.client.set_registered_model_alias(name, "challenger", mv.version)
        champ = self._champion_value(name, primary)
        if champ is None or value >= champ - tol:
            self.client.set_registered_model_alias(name, "champion", mv.version)
            reason = (
                "first champion"
                if champ is None
                else f"{primary} {value:.4f} >= champion {champ:.4f} - {tol}"
            )
            promoted = True
        else:
            reason = f"{primary} {value:.4f} below champion {champ:.4f} - {tol}; kept as challenger"
            promoted = False
        return self._log(
            PromotionDecision(
                model,
                name,
                str(mv.version),
                True,
                primary,
                value,
                champ,
                promoted,
                reason,
                run_id,
                time.time(),
            )
        )

    def _log(self, d: PromotionDecision) -> PromotionDecision:
        if self.log_path:
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(asdict(d)) + "\n")
        return d
