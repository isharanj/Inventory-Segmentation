"""
Inventory segmentation and policy optimizer.

Steps
  1. Classify each part on TRAINING weeks only (1-52):
       ABC  by annual consumption value (A = top 80%, B = next 15%, C = last 5%)
       XYZ  by coefficient of variation of weekly demand (X <= 0.5, Y <= 1.0, Z > 1.0)
       FSN  by movement in the last 26 training weeks (F >= 20 weeks with demand,
            S = 1-19 weeks, N = none)
     That gives 3 x 3 x 3 = 27 segments.
  2. Give each segment a policy: service level, safety-stock method, review cycle.
  3. Simulate the CURRENT policy (one service level, weekly review, planned lead time)
     and the RECOMMENDED policy (segment policy, measured lead time) on TEST weeks
     (53-104). Parameters are re-estimated every 13 weeks from the trailing 26 weeks,
     so nothing uses future data.
  4. Report average inventory value and fill rate for both policies.
  5. Build a sensitivity table for the Power BI slider: for each segment, the portfolio
     totals when only that segment's service level changes.

Run generate_data.py first.
"""
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE / "output"

TRAIN = slice(0, 52)   # weeks 1-52
TEST_START = 52        # week 53, index 52
TEST_END = 104
REVIEW_REFRESH = 13    # re-estimate parameters every 13 weeks
HIST = 26              # trailing window for forecast parameters
CURRENT_Z = NormalDist().inv_cdf(0.95)  # current policy: one service level for all parts
CURRENT_CYCLE = 1      # current policy: weekly review
MEASURE_GAP = 2        # flag a lead time as stale if measured and planned differ by 2+ weeks

SERVICE_BASE = {"A": 0.98, "B": 0.95, "C": 0.90}
SERVICE_ADJ = {"X": 0.00, "Y": -0.01, "Z": -0.03}
REVIEW_CYCLE = {"A": 1, "B": 2, "C": 4}
N_REVIEW = 13          # non-moving parts are reviewed quarterly
COVER_WEEKS = 2        # safety stock used by Z segments ("cover" method)


# ---------- 1. Load and classify ----------
def load():
    parts = pd.read_csv(DATA / "parts.csv")
    dem = pd.read_csv(DATA / "demand.csv")
    rec = pd.read_csv(DATA / "receipts.csv")
    dem_wide = dem.pivot(index="part_id", columns="week", values="units").loc[parts["part_id"]]
    matrix = dem_wide.to_numpy(dtype=float)  # shape (parts, 104)
    return parts, matrix, rec


def classify(parts: pd.DataFrame, matrix: np.ndarray) -> pd.DataFrame:
    train = matrix[:, TRAIN]
    annual_units = train.sum(axis=1)
    annual_value = annual_units * parts["unit_cost_inr"].to_numpy()

    df = parts[["part_id", "category", "unit_cost_inr", "planned_lead_time_wks", "moq"]].copy()
    df["annual_units"] = annual_units
    df["annual_value_inr"] = annual_value

    # ABC on value
    order = np.argsort(-annual_value)
    total = annual_value.sum()
    cum_before = np.zeros(len(df))
    running = 0.0
    for idx in order:
        cum_before[idx] = running / total if total > 0 else 1.0
        running += annual_value[idx]
    share = np.where(annual_value > 0, cum_before, 1.0)
    df["abc"] = np.where(share < 0.80, "A", np.where(share < 0.95, "B", "C"))

    # XYZ on demand variability
    mean = train.mean(axis=1)
    sd = train.std(axis=1, ddof=0)
    cv = np.where(mean > 0, sd / np.where(mean > 0, mean, 1), np.inf)
    df["cv_weekly"] = np.where(mean > 0, cv, np.nan)
    df["xyz"] = np.where(cv <= 0.5, "X", np.where(cv <= 1.0, "Y", "Z"))

    # FSN on movement in the last 26 training weeks
    recent_weeks_with_demand = (matrix[:, 26:52] > 0).sum(axis=1)
    df["weeks_with_demand_last26"] = recent_weeks_with_demand
    df["fsn"] = np.where(recent_weeks_with_demand == 0, "N",
                         np.where(recent_weeks_with_demand >= 20, "F", "S"))

    df["segment"] = df["abc"] + df["xyz"] + "-" + df["fsn"]
    return df


# ---------- 2. Segment policies ----------
def segment_policy(abc: str, xyz: str, fsn: str) -> dict:
    if fsn == "N":
        return {"service_level": None, "ss_method": "none", "review_wks": N_REVIEW}
    service = min(0.99, max(0.80, SERVICE_BASE[abc] + SERVICE_ADJ[xyz]))
    method = "statistical" if xyz in ("X", "Y") else "cover"
    return {"service_level": round(service, 2), "ss_method": method,
            "review_wks": REVIEW_CYCLE[abc]}


def all_27_policies() -> pd.DataFrame:
    rows = []
    for abc in "ABC":
        for xyz in "XYZ":
            for fsn in "FSN":
                p = segment_policy(abc, xyz, fsn)
                rows.append({"segment": f"{abc}{xyz}-{fsn}", "abc": abc, "xyz": xyz, "fsn": fsn, **p})
    return pd.DataFrame(rows)


# ---------- 3. Lead times ----------
def measured_lead_times(rec: pd.DataFrame, parts: pd.DataFrame) -> pd.DataFrame:
    train_rec = rec[rec["order_week"] <= 52]
    med = train_rec.groupby("part_id")["actual_lead_time_wks"].median()
    med = np.ceil(med)
    out = parts[["part_id", "planned_lead_time_wks"]].copy()
    out["measured_lead_time_wks"] = out["part_id"].map(med).fillna(out["planned_lead_time_wks"]).astype(int)
    out["lead_time_gap_wks"] = out["measured_lead_time_wks"] - out["planned_lead_time_wks"]
    return out


# ---------- 4. Parameters and simulation ----------
def params_at(hist: np.ndarray):
    return float(hist.mean()), float(hist.std(ddof=0))


def current_S(hist, planned_lt):
    mean, sd = params_at(hist)
    T = planned_lt + CURRENT_CYCLE
    return ceil(mean * T + CURRENT_Z * sd * sqrt(T)), CURRENT_CYCLE


def recommended_S(hist, measured_lt, fsn, method, service, review):
    if fsn == "N":
        return 0, N_REVIEW
    mean, sd = params_at(hist)
    T = measured_lt + review
    if method == "statistical":
        z = NormalDist().inv_cdf(service)
        return ceil(mean * T + z * sd * sqrt(T)), review
    return ceil(mean * (T + COVER_WEEKS)), review


def simulate_part(demand_row, cost, moq, lt_true, param_fn):
    """Weekly simulation with periodic review and lost sales. Returns totals."""
    onhand = 0
    pipeline = {}
    served_total = 0
    dem_total = 0
    onhand_sum = 0.0
    S, R = param_fn(TEST_START)
    onhand = S  # start with the order-up-to level on hand
    for t in range(TEST_START, TEST_END):
        if (t - TEST_START) % REVIEW_REFRESH == 0 and t != TEST_START:
            S, R = param_fn(t)
        onhand += pipeline.pop(t, 0)
        d = demand_row[t]
        served = min(onhand, d)
        onhand -= served
        served_total += served
        dem_total += d
        onhand_sum += onhand
        if (t - TEST_START) % R == 0 and S > 0:
            ip = onhand + sum(pipeline.values())
            q = max(0, S - ip)
            if q > 0:
                q = ceil(q / moq) * moq
                arrive = t + lt_true
                pipeline[arrive] = pipeline.get(arrive, 0) + q
    weeks = TEST_END - TEST_START
    avg_onhand = onhand_sum / weeks
    return {"demand": dem_total, "served": served_total,
            "avg_onhand_units": avg_onhand, "avg_value_inr": avg_onhand * cost}


def run_policies(parts, matrix, cls, lt_df, policy_df, service_override=None):
    """Simulate current and recommended policies for every part.

    service_override: optional (segment, level) to change one segment's service level.
    """
    lt_by_part = lt_df.set_index("part_id")
    pol_by_seg = policy_df.set_index("segment")
    cls_idx = cls.set_index("part_id")
    current, recommended = [], []
    for i, pid in enumerate(parts["part_id"]):
        row = cls_idx.loc[pid]
        cost = float(row["unit_cost_inr"])
        moq = int(row["moq"])
        planned_lt = int(row["planned_lead_time_wks"])
        measured_lt = int(lt_by_part.loc[pid, "measured_lead_time_wks"])
        seg = row["segment"]
        pol = pol_by_seg.loc[seg]
        service = pol["service_level"]
        if service_override and service_override[0] == seg and service is not None:
            service = service_override[1]
        demand_row = matrix[i]
        hist_fn = lambda t, dr=demand_row: dr[max(0, t - HIST):t]

        cur = simulate_part(
            demand_row, cost, moq, lt_true=_true_lt(pid, planned_lt, lt_by_part),
            param_fn=lambda t, h=hist_fn, plt=planned_lt: current_S(h(t), plt),
        )
        rec = simulate_part(
            demand_row, cost, moq, lt_true=_true_lt(pid, planned_lt, lt_by_part),
            param_fn=lambda t, h=hist_fn, mlt=measured_lt, f=pol["fsn"], m=pol["ss_method"],
                             s=service, r=pol["review_wks"]: recommended_S(h(t), mlt, f, m, s, r),
        )
        current.append({"part_id": pid, **cur})
        recommended.append({"part_id": pid, "segment": seg, **rec})
    return pd.DataFrame(current), pd.DataFrame(recommended)


def _true_lt(pid, planned_lt, lt_by_part):
    """Actual lead time used in the simulation. Set in generate_data.py and held in ground_truth.csv.
    The pipeline reads it only to drive the simulated arrivals, the same way a real ERP would
    see receipts. Parts not in the truth file fall back to the planned lead time.
    """
    return int(TRUE_LT.get(pid, planned_lt))


TRUE_LT = {}


def load_true_lt():
    gt = pd.read_csv(DATA / "ground_truth.csv")
    TRUE_LT.update(dict(zip(gt["part_id"], gt["actual_lead_time_wks"])))


def summarize(cur: pd.DataFrame, rec: pd.DataFrame) -> pd.DataFrame:
    def fr(df):
        return df["served"].sum() / df["demand"].sum() if df["demand"].sum() else np.nan
    rows = [
        {"policy": "Current", "avg_inventory_value_inr": cur["avg_value_inr"].sum(),
         "fill_rate": fr(cur), "avg_onhand_units": cur["avg_onhand_units"].sum()},
        {"policy": "Recommended", "avg_inventory_value_inr": rec["avg_value_inr"].sum(),
         "fill_rate": fr(rec), "avg_onhand_units": rec["avg_onhand_units"].sum()},
    ]
    return pd.DataFrame(rows)


def segment_comparison(cls, cur, rec):
    c = cur.rename(columns={"demand": "cur_demand", "served": "cur_served",
                            "avg_value_inr": "cur_avg_value_inr", "avg_onhand_units": "cur_avg_onhand_units"})
    r = rec[["part_id", "demand", "served", "avg_value_inr", "avg_onhand_units"]].rename(columns={
        "demand": "rec_demand", "served": "rec_served",
        "avg_value_inr": "rec_avg_value_inr", "avg_onhand_units": "rec_avg_onhand_units"})
    m = cls[["part_id", "segment"]].merge(c, on="part_id").merge(r, on="part_id")
    g = m.groupby("segment").agg(
        parts=("part_id", "count"),
        cur_value_inr=("cur_avg_value_inr", "sum"),
        rec_value_inr=("rec_avg_value_inr", "sum"),
        cur_demand=("cur_demand", "sum"), cur_served=("cur_served", "sum"),
        rec_demand=("rec_demand", "sum"), rec_served=("rec_served", "sum"),
    ).reset_index()
    g["cur_fill_rate"] = g["cur_served"] / g["cur_demand"].replace(0, np.nan)
    g["rec_fill_rate"] = g["rec_served"] / g["rec_demand"].replace(0, np.nan)
    g["value_change_pct"] = (g["rec_value_inr"] - g["cur_value_inr"]) / g["cur_value_inr"].replace(0, np.nan) * 100
    return g.drop(columns=["cur_demand", "cur_served", "rec_demand", "rec_served"])


def sensitivity(parts, matrix, cls, lt_df, policy_df, base_rec, cur, levels):
    """For each statistical segment, portfolio totals when only that segment's service level changes."""
    base_value = base_rec["avg_value_inr"].sum()
    base_fr = base_rec["served"].sum() / base_rec["demand"].sum()
    rows = []
    stat_segments = policy_df.loc[policy_df["ss_method"] == "statistical", "segment"].tolist()
    present = set(cls["segment"])
    for seg in stat_segments:
        if seg not in present:
            continue
        seg_parts = set(cls.loc[cls["segment"] == seg, "part_id"])
        others = base_rec[~base_rec["part_id"].isin(seg_parts)]
        other_value = others["avg_value_inr"].sum()
        other_served = others["served"].sum()
        other_demand = others["demand"].sum()
        for L in levels:
            _, seg_rec = run_policies_subset(parts, matrix, cls, lt_df, policy_df, seg_parts, (seg, L))
            value = other_value + seg_rec["avg_value_inr"].sum()
            fr = (other_served + seg_rec["served"].sum()) / (other_demand + seg_rec["demand"].sum())
            rows.append({
                "segment": seg, "service_level": round(float(L), 2),
                "portfolio_inventory_value_inr": round(value, 2),
                "portfolio_fill_rate": round(fr, 4),
                "value_vs_recommended_pct": round((value - base_value) / base_value * 100, 3),
                "fill_rate_vs_recommended_pts": round((fr - base_fr) * 100, 3),
            })
    return pd.DataFrame(rows)


def run_policies_subset(parts, matrix, cls, lt_df, policy_df, seg_parts, override):
    mask = parts["part_id"].isin(seg_parts).to_numpy()
    sub_parts = parts[mask].reset_index(drop=True)
    sub_matrix = matrix[mask]
    cur, rec = run_policies(sub_parts, sub_matrix, cls, lt_df, policy_df, service_override=override)
    return cur, rec


# ---------- Main ----------
def main():
    OUT.mkdir(exist_ok=True)
    load_true_lt()
    parts, matrix, rec_hist = load()
    cls = classify(parts, matrix)
    lt_df = measured_lead_times(rec_hist, parts)
    policy_df = all_27_policies()

    cur, rec = run_policies(parts, matrix, cls, lt_df, policy_df)
    summary = summarize(cur, rec)
    seg_cmp = segment_comparison(cls, cur, rec)
    levels = np.round(np.arange(0.80, 0.995, 0.01), 2)
    sens = sensitivity(parts, matrix, cls, lt_df, policy_df, rec, cur, levels)

    # Lead-time check against the planted answers
    gt = pd.read_csv(DATA / "ground_truth.csv")
    lt_check = lt_df.merge(gt[["part_id", "stale_lead_time"]], on="part_id")
    lt_check["flagged"] = lt_check["lead_time_gap_wks"].abs() >= MEASURE_GAP
    tp = int((lt_check["flagged"] & lt_check["stale_lead_time"]).sum())
    fp = int((lt_check["flagged"] & ~lt_check["stale_lead_time"]).sum())
    fn = int((~lt_check["flagged"] & lt_check["stale_lead_time"]).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan

    part_out = cls.merge(lt_df[["part_id", "measured_lead_time_wks", "lead_time_gap_wks"]], on="part_id")
    part_out = part_out.merge(policy_df[["segment", "service_level", "ss_method", "review_wks"]], on="segment", how="left")

    part_out.to_csv(OUT / "part_segmentation.csv", index=False)
    policy_df.to_csv(OUT / "segment_policies.csv", index=False)
    seg_cmp.to_csv(OUT / "segment_comparison.csv", index=False)
    summary.to_csv(OUT / "portfolio_summary.csv", index=False)
    sens.to_csv(OUT / "sensitivity_for_slider.csv", index=False)
    lt_check.to_csv(OUT / "lead_time_check.csv", index=False)

    print("Segment counts (27 possible):")
    counts = cls["segment"].value_counts()
    print(f"  populated segments: {len(counts)} of 27")
    print("\nPortfolio summary (test weeks 53-104):")
    print(summary.to_string(index=False))
    change = (summary.loc[1, "avg_inventory_value_inr"] - summary.loc[0, "avg_inventory_value_inr"]) / summary.loc[0, "avg_inventory_value_inr"] * 100
    print(f"\nInventory value change: {change:.1f}%")
    print(f"Fill rate change: {(summary.loc[1,'fill_rate']-summary.loc[0,'fill_rate'])*100:+.2f} pts")
    print(f"\nLead-time check vs planted stale lead times: precision={precision:.2f} recall={recall:.2f} (TP={tp}, FP={fp}, FN={fn})")
    print(f"\nSensitivity rows: {len(sens)}")


if __name__ == "__main__":
    main()
