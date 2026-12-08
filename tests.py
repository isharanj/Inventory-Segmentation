"""Checks on the pipeline outputs. Run after generate_data.py and pipeline.py: python3 tests.py"""
import numpy as np
import pandas as pd

from pipeline import HERE, segment_policy

OUT = HERE / "output"


def test_27_segment_policies_defined():
    seen = {f"{a}{x}-{f}" for a in "ABC" for x in "XYZ" for f in "FSN"}
    pol = pd.read_csv(OUT / "segment_policies.csv")
    assert set(pol["segment"]) == seen and len(pol) == 27


def test_every_part_in_one_segment():
    seg = pd.read_csv(OUT / "part_segmentation.csv")
    assert seg["part_id"].is_unique
    assert seg["segment"].notna().all()
    assert len(seg) == 300


def test_non_moving_segments_have_no_service_target():
    for f in "FS":
        assert segment_policy("A", "X", f)["service_level"] is not None
    assert segment_policy("A", "X", "N")["service_level"] is None
    assert segment_policy("A", "X", "N")["ss_method"] == "none"


def test_service_levels_in_range():
    pol = pd.read_csv(OUT / "segment_policies.csv").dropna(subset=["service_level"])
    assert pol["service_level"].between(0.80, 0.99).all()


def test_portfolio_totals_match_part_level():
    summary = pd.read_csv(OUT / "portfolio_summary.csv").set_index("policy")
    seg = pd.read_csv(OUT / "segment_comparison.csv")
    assert np.isclose(seg["rec_value_inr"].sum(), summary.loc["Recommended", "avg_inventory_value_inr"], rtol=1e-9)
    assert np.isclose(seg["cur_value_inr"].sum(), summary.loc["Current", "avg_inventory_value_inr"], rtol=1e-9)


def test_fill_rates_are_fractions():
    summary = pd.read_csv(OUT / "portfolio_summary.csv")
    assert summary["fill_rate"].between(0, 1).all()


def test_sensitivity_grid_covers_slider_range():
    s = pd.read_csv(OUT / "sensitivity_for_slider.csv")
    assert s["service_level"].min() == 0.80 and s["service_level"].max() == 0.99
    assert s.groupby("segment")["service_level"].nunique().eq(20).all()


def test_sensitivity_only_for_statistical_segments():
    s = pd.read_csv(OUT / "sensitivity_for_slider.csv")
    pol = pd.read_csv(OUT / "segment_policies.csv").set_index("segment")
    assert (pol.loc[s["segment"].unique(), "ss_method"] == "statistical").all()


def test_lead_time_check_finds_planted_errors():
    lt = pd.read_csv(OUT / "lead_time_check.csv")
    planted = lt["stale_lead_time"]
    flagged = lt["flagged"]
    recall = (flagged & planted).sum() / planted.sum()
    assert recall >= 0.9, f"recall {recall:.2f}"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} checks passed")
