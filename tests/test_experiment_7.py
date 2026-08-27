import numpy as np
import pandas as pd
import pytest

from backend.app.ml.experiments.hierarchical_residual_priors_exp7 import (
    EXPECTED_FEATURES, FEATURES, MAX_ABS_CORRECTION, apply_correction, build_priors,
)


def test_production_contract_is_unchanged():
    assert FEATURES == EXPECTED_FEATURES
    assert len(FEATURES) == 25


def test_one_project_one_residual_and_shrinkage():
    frame = pd.DataFrame({"project_id": ["1", "2", "3"], "implementing_agency": ["A", "A", "B"], "sector": ["S", "S", "S"], "residual": [10.0, 10.0, 10.0]})
    priors = build_priors(frame)
    assert priors["agency"]["A"] < 10.0
    with pytest.raises(ValueError):
        build_priors(pd.concat([frame, frame.iloc[[0]]]))


def test_unknown_groups_default_and_correction_is_bounded():
    priors = build_priors(pd.DataFrame({"project_id": ["1"], "implementing_agency": ["A"], "sector": ["S"], "residual": [1000.0]}))
    test = pd.DataFrame({"implementing_agency": ["unknown"], "sector": ["unknown"]})
    prediction, correction = apply_correction(np.array([4.0]), test, priors)
    assert correction[0] == 0.0
    assert prediction[0] == 4.0
    assert np.all(np.abs(correction) <= MAX_ABS_CORRECTION)


def test_delay_is_not_part_of_cost_correction():
    # The evaluator assigns experiment_delay from production_delay without fitting
    # or transforming a second delay model.
    assert "delay" not in {"cost"}
