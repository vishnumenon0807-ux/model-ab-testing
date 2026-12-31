"""Experiment definitions, loaded from experiments.yaml."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Arm:
    name: str
    model: str
    weight: float
    # Fault injection, for testing that guardrails catch a slow or flaky model.
    extra_latency_ms: float = 0.0
    error_rate: float = 0.0


@dataclass
class Guardrails:
    max_latency_p95_increase: float = 0.25   # relative, treatment vs control
    max_error_rate_increase: float = 0.01    # absolute


@dataclass
class Experiment:
    id: str
    salt: str
    arms: list[Arm]
    baseline_ctr: float          # expected control CTR, used for sample size
    min_detectable_lift: float   # relative, e.g. 0.10 for +10%
    alpha: float = 0.05
    power: float = 0.80
    variance_inflation: float = 1.0  # repeat-user correction for the sample size
    early_stop_alpha: float = 0.01   # part of alpha spent on mSPRT early stopping
    guardrails: Guardrails = field(default_factory=Guardrails)

    @property
    def control(self) -> Arm:
        return self.arms[0]

    @property
    def treatment(self) -> Arm:
        return self.arms[1]

    def arm(self, name: str) -> Arm:
        return next(a for a in self.arms if a.name == name)


def load_experiments(path: str | Path | None = None) -> dict[str, Experiment]:
    path = Path(path or os.environ.get("EXPERIMENTS_FILE", "experiments.yaml"))
    raw = yaml.safe_load(path.read_text())
    experiments = {}
    for e in raw["experiments"]:
        arms = [Arm(**a) for a in e.pop("arms")]
        if len(arms) != 2:
            raise ValueError(f"{e['id']}: exactly two arms (control first) are supported")
        guardrails = Guardrails(**e.pop("guardrails", {}))
        exp = Experiment(arms=arms, guardrails=guardrails, **e)
        experiments[exp.id] = exp
    return experiments
