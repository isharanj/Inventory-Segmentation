# Inventory Segmentation and Policy Optimizer

Classifies 300 engine parts into 27 segments (ABC × XYZ × FSN), sets a policy for each segment, and compares the current stocking policy with the recommended one by simulation. A Power BI what-if slider shows how changing one segment's service level moves total inventory value and fill rate.

**All data is synthetic.** `generate_data.py` creates it with planted problems. No real plant data is used.

## Run it

```bash
python3 generate_data.py   # writes ./data
python3 pipeline.py        # writes ./output
python3 tests.py           # 9 checks
```

Requires Python 3.10+, pandas and numpy.

## Method

| Step | Rule | Data used |
|---|---|---|
| ABC | By annual consumption value: A = top 80%, B = next 15%, C = last 5% | Weeks 1–52 |
| XYZ | By coefficient of variation of weekly demand: X ≤ 0.5, Y ≤ 1.0, Z > 1.0 | Weeks 1–52 |
| FSN | F = demand in ≥ 20 of the last 26 weeks, S = 1–19 weeks, N = none | Weeks 27–52 |
| Service level | A 98%, B 95%, C 90%, minus 0 / 1 / 3 points for X / Y / Z. N segments have no target. | Policy |
| Review cycle | A weekly, B every 2 weeks, C every 4 weeks, N quarterly | Policy |
| Safety stock | X and Y: statistical (z·σ·√T). Z: 2 weeks of cover. N: none. | Policy |
| Lead time | Current policy: planned lead time from master data. Recommended: median of observed receipts. | Master data and receipts |

**Simulation:** weeks 53–104. Weekly periodic review, lost sales, orders arrive after the actual lead time. Parameters are re-estimated every 13 weeks from the trailing 26 weeks, so nothing uses future data.

**Current policy:** 95% service for every part, weekly review, planned lead time.

## Results (synthetic data, seed 42)

| | Average inventory value | Fill rate |
|---|---|---|
| Current policy | ₹50.8 lakh | 97.7% |
| Recommended policy | ₹53.4 lakh (+5.2%) | 97.3% (−0.34 pts) |

**The recommended policy does not reduce inventory in this run.** The original goal was to show lower inventory at the same service. The first version of the policy does not do that, and the output shows why:

- **Z segments (erratic demand) cut inventory 20–39%, but fill rate fell** from about 93–95% to 78–83%. The fixed 2-week cover rule is too lean for them.
- **X and Y segments gained stock.** Their service targets (95–98%) are above what the current policy already delivers, so the extra stock buys little fill rate.
- **Stale lead times are accounted for.** The recommended policy uses measured lead times, which raises stock for parts whose lead time has drifted. This is the intended effect, but it adds inventory.
- **Dead parts keep their stock after demand stops.** All 19 planted dead parts hold stock through the test weeks, even though their demand stops at week 78. The FSN rule uses weeks 27–52 only, so it can't see that yet. This is the obsolescence problem covered in project 3.
- **Lumpy parts lose the most fill rate.** They served about 80% of demand (9,982 of 12,426 units). Most of them fall in Z segments, which use the cover rule, but I haven't tested whether that rule is the cause.

Service targets and cover weeks are assumptions set in `pipeline.py`, not fitted values. I didn't tune them to the test weeks, because that would just overfit. The honest next step is to tune on a validation period and test on a held-out one. Doing that is also a good interview discussion.

**Lead-time check:** the pipeline flags parts whose measured lead time differs from the planned one by 2 or more weeks. Against the 34 planted stale lead times it has precision 1.00 and recall 1.00. The planted errors are simple, so treat that as a sanity check, not evidence of accuracy on real data.

**Populated segments:** 13 of 27. Most combinations are empty. Only one part is N, because FSN N requires zero demand over weeks 27–52 and the planted dead parts still had demand then.

## Sensitivity table for the slider

`output/sensitivity_for_slider.csv` shows, for each X or Y segment and each service level from 80% to 99%, the total portfolio inventory value and fill rate when only that segment changes.

- Fill rate rises with service in all 9 segments. Inventory value rises in 7 of 9. In the two small C segments (CX-F, CY-S) it dips by at most ₹1,623 (about 0.03% of the portfolio) at some levels, due to integer order quantities. This is a simulation artifact.
- Z and N segments are not in the table, because their policies don't use a service target.

## Power BI

1. Load these files from `output/`: `portfolio_summary.csv`, `sensitivity_for_slider.csv`, `segment_policies.csv`, `segment_comparison.csv`, `part_segmentation.csv`.
2. Create the slider: Modeling → New parameter → Numeric range, 0.80 to 0.99, step 0.01.
3. Paste the measures from `powerbi/measures.dax`.
4. Add a slicer for the segment, a card for scenario inventory value and fill rate, and a bar chart comparing current and recommended by segment.

The slider does not re-run the simulation. It looks up the precomputed result, so it is exact at the 0.01 grid points.

## Files

| File | Purpose |
|---|---|
| `generate_data.py` | Synthetic data with planted stale lead times and dead parts |
| `pipeline.py` | Classification, policies, simulation, sensitivity table |
| `tests.py` | Invariant checks, including lead-time recall |
| `powerbi/measures.dax` | Slider and comparison measures |
| `output/` | Results for Power BI |
| `data/ground_truth.csv` | Planted answers. The pipeline does not read it for classification. |

## Limitations

- One plant, one part-level policy. No multi-echelon effects, no MOQ optimization, no supplier capacity.
- The simulator uses the same ground-truth lead times the planted data was built with. Real results would need real receipt timing.
- Demand is generated from simple distributions. Real demand has seasonality and trend breaks that will change the results.
- The SQL layer (window functions for ABC and XYZ on Oracle or Databricks) is not written yet. It's the obvious next step for the JD's SQL requirement.
- The Power BI visuals are not built here. The DAX is tested only by reading it, not by opening it in Power BI Desktop.
