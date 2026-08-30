import numpy as np
import pandas as pd

from backend.app.ml.experiments.exp72_81_common import CANONICAL_25, causal_consensus, paired_bootstrap, project_fingerprint

def test_contract_is_exactly_25_and_no_legacy_five_feature_fallback():
    assert len(CANONICAL_25) == 25
    assert "cumulative_expenditure_cr" in CANONICAL_25
    assert "approved_cost_cr" in CANONICAL_25

def test_causal_consensus_never_uses_future_snapshot():
    frame = pd.DataFrame({"canonical_project_id":["p","p","p"],"snapshot_date":pd.to_datetime(["2020-01-01","2020-02-01","2020-03-01"])})
    first,_=causal_consensus(frame.iloc[:2],np.array([10.,20.]),3)
    second,_=causal_consensus(frame,np.array([10.,20.,999.]),3)
    assert second[0] == first[0] and second[1] == first[1]

def test_project_fingerprint_changes_when_a_project_is_added():
    a=pd.DataFrame({"canonical_project_id":["a"]}); b=pd.DataFrame({"canonical_project_id":["a","b"]})
    assert project_fingerprint(a) != project_fingerprint(b)

def test_paired_bootstrap_is_project_level_and_reproducible():
    frame=pd.DataFrame({"canonical_project_id":["a","a","b","b"],"actual_cost_overrun_percentage":[1.,2.,10.,11.],"actual_delay_days":[1.,2.,3.,4.],"baseline":[1.,1.,9.,9.],"challenger":[1.,2.,10.,10.]})
    result=paired_bootstrap(frame,frame,"cost",samples=100,seed=7)
    assert result["projects"] == 2
    assert result["samples"] == 100
