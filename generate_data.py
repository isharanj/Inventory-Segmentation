"""
Generate a synthetic engine-parts dataset with planted problems.

Outputs (in ./data):
  parts.csv         master data: unit cost, planned lead time (MRP), MOQ, category
  demand.csv        weekly demand, 104 weeks (weeks 1-52 = training, 53-104 = test)
  receipts.csv      observed receipts with actual lead times (used to measure lead time)
  ground_truth.csv  planted answers, for checking the pipeline. The pipeline never reads this.

Everything is synthetic. Nothing here comes from a real plant.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_PARTS = 300
WEEKS = 104
STALE_SHARE = 0.15  # share of parts whose planned lead time is out of date
OUT = Path(__file__).parent / "data"

CATEGORIES = ["Piston", "Injector", "Turbo part", "Gasket", "Fuel pump", "Bearing", "Sensor", "Filter"]
PROFILES = ["steady", "variable", "lumpy", "declining", "dead"]
PROFILE_P = [0.40, 0.30, 0.18, 0.07, 0.05]


def build(seed: int = SEED) -> None:
    rng = np.random.default_rng(seed)
    OUT.mkdir(exist_ok=True)
    n = N_PARTS
    ids = [f"P{i:04d}" for i in range(1, n + 1)]

    category = rng.choice(CATEGORIES, n)
    unit_cost = np.clip(np.round(np.exp(rng.normal(np.log(400), 1.0, n)), 2), 20, 20000)
    planned_lt = rng.integers(1, 9, n)  # weeks, from master data
    moq = rng.choice([1, 5, 10, 25, 50], n, p=[0.35, 0.25, 0.20, 0.12, 0.08])
    base_mean = np.exp(rng.normal(np.log(4), 1.1, n))  # weekly units
    profile = rng.choice(PROFILES, n, p=PROFILE_P)

    # Planted problem 1: stale planned lead times. The true lead time has drifted up.
    stale = rng.random(n) < STALE_SHARE
    actual_lt = planned_lt.copy()
    actual_lt[stale] = np.minimum(planned_lt[stale] + rng.integers(2, 4, stale.sum()), 12)
    # Small random drift on the rest, so not every mismatch is planted
    drift = (~stale) & (rng.random(n) < 0.05)
    actual_lt[drift] = np.clip(actual_lt[drift] + rng.choice([-1, 1], drift.sum()), 1, 12)

    # Weekly demand by profile
    t = np.arange(WEEKS)
    demand = np.zeros((n, WEEKS), dtype=int)
    for i in range(n):
        m = base_mean[i]
        p = profile[i]
        if p == "steady":
            lam = np.full(WEEKS, m)
            demand[i] = rng.poisson(lam)
        elif p == "variable":
            x = rng.normal(m, 0.7 * m, WEEKS)
            demand[i] = np.maximum(0, np.round(x)).astype(int)
        elif p == "lumpy":
            hit = rng.random(WEEKS) < 0.25
            demand[i] = np.where(hit, rng.poisson(m * 4, WEEKS), 0)
        elif p == "declining":  # heading toward obsolescence after week ~70
            fade = 1 - 0.7 * np.clip((t - 70) / 34, 0, 1)
            demand[i] = rng.poisson(m * fade)
        elif p == "dead":  # demand stops at week 78
            lam = np.where(t < 78, m, 0.0)
            demand[i] = rng.poisson(lam)

    # Observed receipts: about 26 per part over two years, with noisy actual lead times
    rows = []
    for i in range(n):
        weeks = np.sort(rng.choice(np.arange(0, WEEKS - 10), size=26, replace=False))
        for w in weeks:
            lt = max(1, actual_lt[i] + rng.choice([-1, 0, 0, 0, 1]))
            rows.append((ids[i], int(w) + 1, int(lt), int(rng.integers(1, 3)) * int(moq[i])))
    receipts = pd.DataFrame(rows, columns=["part_id", "order_week", "actual_lead_time_wks", "qty"])

    parts = pd.DataFrame({
        "part_id": ids,
        "category": category,
        "unit_cost_inr": unit_cost,
        "planned_lead_time_wks": planned_lt,
        "moq": moq,
    })
    dem = pd.DataFrame(demand, columns=[f"w{w+1:03d}" for w in range(WEEKS)])
    dem.insert(0, "part_id", ids)
    dem_long = dem.melt(id_vars="part_id", var_name="week", value_name="units")
    dem_long["week"] = dem_long["week"].str[1:].astype(int)
    truth = pd.DataFrame({
        "part_id": ids,
        "profile": profile,
        "actual_lead_time_wks": actual_lt,
        "planned_lead_time_wks": planned_lt,
        "stale_lead_time": stale | (np.abs(actual_lt - planned_lt) >= 2),
    })

    parts.to_csv(OUT / "parts.csv", index=False)
    dem_long.sort_values(["part_id", "week"]).to_csv(OUT / "demand.csv", index=False)
    receipts.to_csv(OUT / "receipts.csv", index=False)
    truth.to_csv(OUT / "ground_truth.csv", index=False)
    print(f"Wrote {n} parts, {WEEKS} weeks of demand, {len(receipts)} receipts to {OUT}")
    print(truth["profile"].value_counts().to_string())
    print(f"Planted stale lead times: {int(truth['stale_lead_time'].sum())}")


if __name__ == "__main__":
    build()
