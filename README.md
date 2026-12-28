# Online A/B testing for ML models

A small experimentation platform: it serves two recommendation models to
users, splits traffic between them, logs what was shown and clicked, and
decides whether the new model should ship. The models are deliberately simple.
The project is about the machinery around them.

Because there are no real users, a simulated world plays them. Each simulated
user has hidden tastes, so the true effect of each model is known and the
whole pipeline can be checked against it.

![Dashboard](docs/dashboard.png)

## Layout

```
experiments.yaml          experiment definitions (arms, models, split, guardrails, sample size inputs)
src/abtest/
  world.py                simulated catalogue and users (hidden tastes, click model)
  models.py               popularity-v1 (control) and affinity-v1 (treatment)
  assignment.py           sticky hash-based user -> arm assignment
  config.py               loads experiments.yaml
  storage.py              exposure and click log (SQLite or Postgres)
  stats.py                delta-method CTR variance, z-test, sample size, SRM, mSPRT
  analysis.py             event log -> results and a ship / stop / keep running decision
  service.py              FastAPI app
  static/dashboard.html   live dashboard (Chart.js is vendored next to it)
scripts/
  ground_truth.py         each model's true CTR from the hidden click probabilities
  validate_stats.py       1,000s of simulated experiments: false positive rate, power, CI coverage
  simulate_traffic.py     sends simulated users at the running API over HTTP
tests/                    assignment, statistics, analysis and API tests
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## Run it locally (Windows PowerShell)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .

pytest -q
python scripts/ground_truth.py
python scripts/validate_stats.py --sims 500

python -m uvicorn abtest.service:app --port 8000
```

In a second terminal (with the venv activated):

```
python scripts/simulate_traffic.py --experiment featured-item-v1 --requests 75000
python scripts/simulate_traffic.py --experiment featured-item-faulty --requests 5000
python scripts/simulate_traffic.py --experiment aa-check --requests 75000
```

Open http://localhost:8000/dashboard and switch between experiments. The
75,000-request runs take about two minutes. To start over, stop the API and
delete `abtest.db`.

## Run it with Docker

```
docker compose up --build
docker compose run --rm traffic
docker compose run --rm traffic --experiment featured-item-faulty --requests 5000
```

This uses Postgres instead of SQLite. `docker compose down -v` deletes the data.

## The three experiments

- `featured-item-v1`: popularity-v1 against affinity-v1. True lift is about +10%.
  Expected result: ship.
- `featured-item-faulty`: the same models, but the treatment adds 15 ms and fails
  3% of the time. Expected result: stopped by the guardrails within a few thousand requests.
- `aa-check`: the same model in both arms. Expected result: no difference. If this
  ever ships, the pipeline is broken.

## Validation results (1,000 simulated experiments each)

```
A/A false positive rate
  fixed-horizon test, one look                       5.5%
  impressions treated as independent                  7.4%
  peeking daily, stop at first p < 0.05              20.0%
  rule used by the service                            4.7%
A/B power (true lift +9.8%, planned for +10%)
  rule used by the service                           77.9%
95% CI contains the true lift                        94.2%
```

## How the decision is made

1. Sample ratio mismatch: if the user split differs from the configured split
   (chi-square p < 0.001), the experiment is invalid.
2. Guardrails: once each arm has 1,000 exposures, the treatment is stopped if its
   p95 latency is more than 25% above control or its error rate is more than one
   percentage point higher.
3. Early stop: an mSPRT (Johari, Pekelis and Walsh, 2017) is checked every 1,000
   exposures with alpha 0.01. It stays valid however often the dashboard is refreshed.
4. Final test: when the planned sample is reached, one two-sided z-test with
   the remaining alpha (0.04) runs on exactly that data, and the result is frozen.

CTR variance is computed per user with the delta method, because one user's
impressions aren't independent. The sample size includes a variance inflation
factor (1.2) for repeat users, measured with `validate_stats.py`; the dashboard
shows the observed value so the assumption can be checked.
