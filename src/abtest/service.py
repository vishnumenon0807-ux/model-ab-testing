"""The serving API.

GET  /recommend?user_id=..&experiment_id=..   assign an arm, run its model, log the exposure
POST /events/click {"request_id": ...}        log a click on a recommendation
GET  /experiments                             list experiments
GET  /experiments/{id}/results                analysis and decision
GET  /dashboard?experiment_id=..              live dashboard

Run:  uvicorn abtest.service:app --port 8000
"""

import math
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import storage
from .analysis import analyse
from .assignment import assign
from .config import load_experiments
from .models import build_models
from .world import make_world, simulate_history

app = FastAPI(title="Model A/B testing")

EXPERIMENTS = load_experiments()
# The catalogue and the historical log are what a real team would have.
# The world's hidden user tastes are never passed to the models.
_world = make_world(int(os.environ.get("WORLD_SEED", "42")))
MODELS = build_models(simulate_history(_world), _world.item_category)
ENGINE = storage.make_engine()

for _exp in EXPERIMENTS.values():
    for _arm in _exp.arms:
        if _arm.model not in MODELS:
            raise RuntimeError(f"{_exp.id}/{_arm.name}: unknown model {_arm.model}")

_local = threading.local()


def _rng() -> np.random.Generator:
    # numpy generators aren't thread-safe and FastAPI runs sync handlers in a
    # thread pool, so each thread gets its own.
    if not hasattr(_local, "rng"):
        _local.rng = np.random.default_rng()
    return _local.rng


class InjectedFault(Exception):
    pass


def _get_experiment(experiment_id: str):
    exp = EXPERIMENTS.get(experiment_id)
    if exp is None:
        raise HTTPException(404, f"Unknown experiment {experiment_id}")
    return exp


@app.get("/healthz")
def healthz():
    return {"ok": True, "models": sorted(MODELS), "experiments": sorted(EXPERIMENTS)}


@app.get("/experiments")
def list_experiments():
    return [{"id": e.id, "arms": [{"name": a.name, "model": a.model, "weight": a.weight}
                                  for a in e.arms]}
            for e in EXPERIMENTS.values()]


@app.get("/recommend")
def recommend(user_id: int = Query(..., ge=0), experiment_id: str = "featured-item-v1"):
    exp = _get_experiment(experiment_id)
    arm = exp.arm(assign(exp.salt, user_id, [(a.name, a.weight) for a in exp.arms]))
    rng = _rng()

    start = time.perf_counter()
    error = False
    try:
        if arm.extra_latency_ms:
            time.sleep(arm.extra_latency_ms / 1000)
        if arm.error_rate and rng.random() < arm.error_rate:
            raise InjectedFault(f"{arm.model} failed")
        item_id = MODELS[arm.model].recommend(user_id, rng)
    except Exception:
        # The user still gets a recommendation: fall back to the control model.
        # The exposure stays in the treatment arm (intent to treat) and is
        # flagged, so the error-rate guardrail can see it.
        error = True
        item_id = MODELS[exp.control.model].recommend(user_id, rng)
    latency_ms = (time.perf_counter() - start) * 1000

    request_id = str(uuid.uuid4())
    storage.log_exposure(ENGINE, request_id=request_id, experiment_id=exp.id, user_id=user_id,
                         arm=arm.name, model=arm.model, item_id=item_id,
                         latency_ms=latency_ms, error=error)
    return {"request_id": request_id, "experiment_id": exp.id, "arm": arm.name,
            "model": arm.model, "item_id": item_id}


class Click(BaseModel):
    request_id: str


@app.post("/events/click")
def click(body: Click):
    if not storage.log_click(ENGINE, body.request_id):
        raise HTTPException(404, "Unknown request_id")
    return {"ok": True}


def _json_safe(x):
    """numpy types to Python, NaN/inf to None, so the response is valid JSON."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


@app.get("/experiments/{experiment_id}/results")
def results(experiment_id: str):
    exp = _get_experiment(experiment_id)
    return _json_safe(analyse(storage.load_events(ENGINE, exp.id), exp))


_STATIC = Path(__file__).parent / "static"
_DASHBOARD = (_STATIC / "dashboard.html").read_text()
app.mount("/static", StaticFiles(directory=_STATIC), name="static")   # Chart.js, vendored


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return _DASHBOARD


@app.get("/")
def root():
    return RedirectResponse("/dashboard")
