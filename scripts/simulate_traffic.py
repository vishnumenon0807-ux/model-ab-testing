"""Play the users: send recommendation requests to the running API and click
(or not) according to each user's hidden tastes.

This is the only part of the system that knows how users really behave. The
API never sees it; it only sees requests and clicks, like a real service.

  python scripts/simulate_traffic.py --experiment featured-item-v1 --requests 80000
"""

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from abtest.world import N_USERS, make_world  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--experiment", default="featured-item-v1")
    ap.add_argument("--requests", type=int, default=20_000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--world-seed", type=int, default=42, help="must match the API's WORLD_SEED")
    args = ap.parse_args()

    world = make_world(args.world_seed)
    rng = np.random.default_rng(args.seed)
    # Active users show up more often.
    visitors = rng.choice(N_USERS, size=args.requests, p=world.user_activity / world.user_activity.sum())
    # One uniform draw per request decides the click, fixed up front so runs are reproducible.
    coin = rng.random(args.requests)

    client = httpx.Client(base_url=args.api, timeout=30,
                          limits=httpx.Limits(max_connections=args.workers * 2))
    client.get("/healthz").raise_for_status()

    lock = threading.Lock()
    counts = {"requests": 0, "clicks": 0, "errors": 0}

    def visit(i: int):
        user = int(visitors[i])
        try:
            r = client.get("/recommend", params={"user_id": user, "experiment_id": args.experiment})
            r.raise_for_status()
            rec = r.json()
            clicked = coin[i] < world.click_prob(user, rec["item_id"])
            if clicked:
                client.post("/events/click", json={"request_id": rec["request_id"]}).raise_for_status()
            with lock:
                counts["requests"] += 1
                counts["clicks"] += clicked
        except httpx.HTTPError:
            with lock:
                counts["errors"] += 1

    start = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for done, _ in enumerate(pool.map(visit, range(args.requests)), 1):
            if done % 5000 == 0 or done == args.requests:
                rate = done / (time.time() - start)
                print(f"{done:>7} requests  {counts['clicks']:>6} clicks  "
                      f"{counts['errors']} errors  {rate:.0f} req/s", flush=True)

    print(f"Done in {time.time() - start:.0f}s. Dashboard: "
          f"{args.api}/dashboard?experiment_id={args.experiment}")


if __name__ == "__main__":
    main()
