import numpy as np
import pandas as pd

from backend.app.ml.experiments.temporal_stacking_exp10 import (
    EXPECTED_FEATURES, candidate_blends, chronological_oof, common_holdout_splits,
    holdout_fingerprint,
)


def test_current_production_contract_is_the_exact_25_feature_contract():
    assert len(EXPECTED_FEATURES) == 25
    assert len(set(EXPECTED_FEATURES)) == 25


def test_common_holdout_is_fixed_and_project_disjoint():
    frame = pd.DataFrame({"canonical_project_id": ["a", "b", "c"], "completion_year": [2019, 2021, 2022]})
    a, b, test = common_holdout_splits(frame)
    assert set(a.canonical_project_id).isdisjoint(test.canonical_project_id)
    assert set(b.canonical_project_id).isdisjoint(test.canonical_project_id)


def test_simple_and_weighted_blends_are_oof_only_and_normalized():
    frame = pd.DataFrame({"actual": [1., 2., 3.], "sample_weight": [1., 1., 1.], "lightgbm": [1., 2., 4.], "xgboost": [2., 2., 2.], "extra_trees": [1., 3., 3.]})
    diag, selected = candidate_blends(frame, "actual")
    assert "holdout" not in str(diag).lower()
    for spec in diag["strategies"].values():
        if spec["weights"] is not None:
            assert all(v >= 0 for v in spec["weights"].values())
            assert np.isclose(sum(spec["weights"].values()), 1)


def test_temporal_oof_folds_are_chronological_and_project_disjoint():
    rows = []
    for year in (2017, 2018, 2019):
        for project in (f"p{year}a", f"p{year}b"):
            rows.append({"completion_year": year, "canonical_project_id": project, "snapshot_date": f"{year}-01-01", "sample_weight": .5, "target": 1., "f": float(year)})
    frame = pd.DataFrame(rows)
    oof, diag = chronological_oof(frame, ["f"], "target", 3, min_train_years=1)
    assert diag["chronological"]
    assert set(oof.canonical_project_id).isdisjoint(set(frame[frame.completion_year.eq(2017)].canonical_project_id))
    assert all(f["train_year_max"] < f["validation_year"] for f in diag["folds"])


def test_holdout_fingerprint_is_order_invariant():
    frame = pd.DataFrame({"canonical_project_id": ["b", "a"], "snapshot_date": ["2022-02-01", "2022-01-01"], "actual_cost_overrun_percentage": [2, 1], "actual_delay_days": [4, 3]})
    assert holdout_fingerprint(frame) == holdout_fingerprint(frame.iloc[::-1].reset_index(drop=True))
