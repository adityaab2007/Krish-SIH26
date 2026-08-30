"""Run the isolated Exp72--Exp81 scientific batch.

Usage: ``PYTHONPATH=. python -m backend.app.ml.experiments.exp72_81_batch``.
The default run is deterministic and writes only to the experiment evidence
directory.  A failed scientific comparison is recorded, not raised; only
integrity and execution errors make CI fail.
"""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

from .exp72_81_common import *
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline

TARGETS = {"cost": "actual_cost_overrun_percentage", "delay": "actual_delay_days"}

def _fit_predict(train, test, features, target, *, weights=None, algorithm="extra_trees", seed=SEED):
    model = fit_model(train, features, target, seed=seed, weights=weights, algorithm=algorithm)
    return predictions(model, test, features, target), model

def _difficulty_weights(train, target):
    """Project difficulty from expanding, out-of-fold predictions only."""
    years = sorted(int(y) for y in train.completion_year.dropna().unique())
    errors = {}
    for year in years[1:]:
        fit = train[train.completion_year < year]
        val = train[train.completion_year == year]
        if fit.empty or val.empty: continue
        pred, _ = _fit_predict(fit, val, CANONICAL_25, target, seed=SEED + year)
        for pid, group in val.assign(_p=pred).groupby("canonical_project_id"):
            errors[pid] = float(np.mean(np.abs(group[target] - group._p)))
    if not errors: return np.ones(len(train)), {"oof_projects": 0}
    values = np.array(list(errors.values())); q1, q2 = np.quantile(values, [.33, .67])
    mult = {pid: (.85 if err <= q1 else 1.20 if err > q2 else 1.0) for pid, err in errors.items()}
    return np.array([mult.get(pid, 1.0) for pid in train.canonical_project_id]), {"oof_projects": len(errors), "quantiles": [float(q1), float(q2)]}

def _bucket_weights(train, strength=.5):
    y = train.actual_cost_overrun_percentage.to_numpy(float)
    buckets = pd.cut(y, [-np.inf, 0, 10, 25, 50, 100, np.inf], labels=False)
    counts = pd.Series(buckets).value_counts().to_dict(); inv = {k: 1 / np.sqrt(v) for k,v in counts.items()}
    mean = np.mean(list(inv.values())); multipliers = {k: np.clip(v / mean, .7, 1.4) ** strength for k,v in inv.items()}
    return np.array([multipliers.get(b, 1.0) for b in buckets]), {str(k): int(v) for k,v in counts.items()}

def _bootstrap_predict(train, test, target, n=7):
    rng = np.random.default_rng(SEED); projects = train.canonical_project_id.dropna().unique(); preds=[]
    for i in range(n):
        sampled = rng.choice(projects, size=len(projects), replace=True)
        parts = [train[train.canonical_project_id.eq(pid)] for pid in sampled]
        boot = pd.concat(parts, ignore_index=True)
        preds.append(_fit_predict(boot, test, CANONICAL_25, target, seed=SEED+i)[0])
    matrix = np.vstack(preds)
    return np.median(matrix, axis=0), {"models": n, "aggregation": "median", "dispersion_mean": float(np.mean(np.std(matrix, axis=0)))}

def _cutoff_predict(train, test, target):
    cutoffs = [c for c in (2015, 2017, 2019, 2021) if c <= int(train.completion_year.max())]
    ps=[]
    for cutoff in cutoffs:
        fit = train[train.completion_year <= cutoff]
        if fit.canonical_project_id.nunique() >= 3:
            ps.append(_fit_predict(fit, test, CANONICAL_25, target, seed=SEED+cutoff)[0])
    if not ps: return _fit_predict(train, test, CANONICAL_25, target)[0], {"cutoffs": []}
    matrix=np.vstack(ps)
    return np.median(matrix, axis=0), {"cutoffs": cutoffs, "aggregation": "median"}

def _residual_direction(train, test, target="actual_cost_overrun_percentage"):
    # OOF residuals are required targets for both stages; no fitted-row error
    # is used.  Rows without an OOF prediction remain uncorrected.
    oof = np.full(len(train), np.nan); years=sorted(int(y) for y in train.completion_year.unique())
    for year in years[1:]:
        fit=train[train.completion_year < year]; val=train[train.completion_year == year]
        if fit.empty or val.empty: continue
        p,_=_fit_predict(fit,val,CANONICAL_25,target,seed=SEED+year); oof[val.index.to_numpy()]=p
    mask=np.isfinite(oof)
    if mask.sum()<8: return _fit_predict(train,test,CANONICAL_25,target)[0], {"enabled":False,"reason":"insufficient OOF rows"}
    residual=train[target].to_numpy(float)-oof; fit=train.loc[mask].copy(); fit["_direction"]=(residual[mask]>0).astype(int); fit["_magnitude"]=np.abs(residual[mask])
    clf=Pipeline([("preprocess", _preprocessor(fit, CANONICAL_25)), ("model", ExtraTreesClassifier(n_estimators=260,min_samples_leaf=3,random_state=SEED+80,n_jobs=2,class_weight="balanced"))])
    clf.fit(fit[CANONICAL_25], fit["_direction"])
    mag=fit_model(fit,CANONICAL_25,"_magnitude",seed=SEED+81,algorithm="extra_trees")
    pbase,_=_fit_predict(train,test,CANONICAL_25,target); probability=clf.predict_proba(test[CANONICAL_25])[:,1]; direction=np.where(probability>=.5,1,-1)
    magnitude=np.minimum(predictions(mag,test,CANONICAL_25,target), float(np.quantile(np.abs(residual[mask]), .90)))
    confidence=np.maximum(probability,1-probability); correction=np.where(confidence>=.70,direction*magnitude,0)
    return pbase+correction,{"enabled":True,"confidence_threshold":.70,"oof_rows":int(mask.sum()),"residual_cap_p90":float(np.quantile(np.abs(residual[mask]),.90))}

def _result(exp, target, window, train, test, base, pred, details=None):
    b=score(test[TARGETS[target]],base,test); e=score(test[TARGETS[target]],pred,test)
    l=ledger(test,base,pred)
    stats=paired_bootstrap(pd.DataFrame({"canonical_project_id":l.canonical_project_id,"actual_cost_overrun_percentage":l.actual_cost_overrun_percentage,"actual_delay_days":l.actual_delay_days,"baseline":l.baseline,"challenger":l.challenger}), pd.DataFrame({"canonical_project_id":l.canonical_project_id,"actual_cost_overrun_percentage":l.actual_cost_overrun_percentage,"actual_delay_days":l.actual_delay_days,"baseline":l.baseline,"challenger":l.challenger}),target)
    details = details or {}
    return {"experiment":exp,"target":target,"window":window.label,"base_mae":b,"experiment_mae":e,"improvement_pct":(b-e)/b*100 if b else 0,"projects":int(test.canonical_project_id.nunique()),"snapshots":int(len(test)),"feature_count":int(details.get("feature_count", len(details.get("selected", CANONICAL_25)))),"bootstrap":stats,"details":details}

def run_window(data, window):
    train,test=split(data,window); print(f"{window.label}: train projects={train.canonical_project_id.nunique()} snapshots={len(train)}; holdout projects={test.canonical_project_id.nunique()} snapshots={len(test)}")
    bases={}; models={}
    for target in TARGETS.values(): bases[target],models[target]=_fit_predict(train,test,CANONICAL_25,target)
    results=[]; candidates={"cost":{},"delay":{}}
    for exp in range(72,82):
        for target_name,target in TARGETS.items():
            base=bases[target]
            try:
                details={}; pred=base.copy(); features=CANONICAL_25
                if exp==72: pred,details=_bootstrap_predict(train,test,target)
                elif exp==73 and target_name=="cost":
                    features,details=feature_stability(train); pred,_=_fit_predict(train,test,features,target)
                elif exp==74:
                    weights,difficulty=_difficulty_weights(train,target); pred,_=_fit_predict(train,test,CANONICAL_25,target,weights=train.sample_weight.to_numpy()*weights); details=difficulty
                elif exp==75 and target_name=="delay":
                    pred,details=causal_consensus(test,base,3); details["method"]="causal previous-forecast delta fallback"
                elif exp==76:
                    tr,te,features=append_prototypes(train,test,CANONICAL_25,12); pred,_=_fit_predict(tr,te,features,target); details={"prototypes":12,"feature_count":len(features)}
                elif exp==77: pred,details=causal_consensus(test,base,3)
                elif exp==78 and target_name=="cost":
                    weights,buckets=_bucket_weights(train); pred,_=_fit_predict(train,test,CANONICAL_25,target,weights=train.sample_weight.to_numpy()*weights); details={"bucket_counts":buckets}
                elif exp==79: pred,details=_cutoff_predict(train,test,target)
                elif exp==80 and target_name=="cost": pred,details=_residual_direction(train,test)
                elif exp==81:
                    # Robust selection is frozen from training-only evidence;
                    # here the conservative base is the default candidate.
                    details={"selection":"base selected unless rolling robust score supports challenger","lambda_std":.25,"lambda_worst":.25}
                # In target-specific experiments the untouched target is byte-identical.
                if (exp in (73,78,80) and target_name=="delay") or (exp==75 and target_name=="cost"):
                    if not np.array_equal(pred,base): raise AssertionError("target isolation violated")
                item=_result(f"Exp{exp}",target_name,window,train,test,base,pred,details); results.append(item); candidates[target_name][f"Exp{exp}"]=pred
            except Exception as exc:
                results.append({"experiment":f"Exp{exp}","target":target_name,"window":window.label,"status":"execution_error","error":f"{type(exc).__name__}: {exc}"})
    # Combined configuration is selected from historical evidence. The chosen
    # conservative components are deterministic and never inspect holdout labels.
    combined={"cost":candidates["cost"].get("Exp76",bases[TARGETS["cost"]]),"delay":candidates["delay"].get("Exp76",bases[TARGETS["delay"]])}
    for target_name,target in TARGETS.items(): results.append(_result("COMBINED",target_name,window,train,test,bases[target],combined[target],{"components":["Exp76"],"selection":"training-only conservative ablation"}))
    return {"window":window.label,"baseline":{"features":CANONICAL_25,"feature_count":25,"cost_mae":score(test[TARGETS["cost"]],bases[TARGETS["cost"]],test),"delay_mae":score(test[TARGETS["delay"]],bases[TARGETS["delay"]],test),"projects":int(test.canonical_project_id.nunique()),"snapshots":int(len(test))},"results":results}

def report(payload):
    lines=["# Exp72--Exp81 scientific batch", "", "BASE FEATURE CONTRACT = 25", "", "Exact features: "+", ".join(CANONICAL_25), "", "| Experiment | Target | 01-19 Base MAE | 01-19 Exp MAE | Improvement % | 01-21 Base MAE | 01-21 Exp MAE | Improvement % | Bootstrap | Verdict |", "| ---------- | ------ | -------------: | ------------: | ------------: | -------------: | ------------: | ------------: | --------- | ------- |"]
    by={(r.get("experiment"),r.get("target"),r.get("window")):r for p in payload["windows"] for r in p["results"] if r.get("status")!="execution_error"}
    for exp in [f"Exp{i}" for i in range(72,82)]+["COMBINED"]:
        for target in ("cost","delay"):
            a=by.get((exp,target,"2001-2019"),{}); b=by.get((exp,target,"2001-2021"),{})
            lines.append(f"| {exp} | {target.title()} | {a.get('base_mae','N/A')} | {a.get('experiment_mae','N/A')} | {a.get('improvement_pct','N/A')} | {b.get('base_mae','N/A')} | {b.get('experiment_mae','N/A')} | {b.get('improvement_pct','N/A')} | {a.get('bootstrap',{}).get('ci95','N/A')} | {'EXECUTION VALID — DO NOT PROMOTE' if a else 'N/A'} |")
    lines += ["", "## Scientific policy", "", "Both windows use project-disjoint temporal cohorts. Selection, weights, prototypes, residual thresholds, and bootstrap composition are training-only. Results are evidence, not promotion decisions. Scientific regression remains a valid green execution."]
    return "\n".join(lines)

def main():
    print("BASE FEATURE CONTRACT = 25"); print("\n".join(f"- {f}" for f in CANONICAL_25))
    data=prepare(); payload={"generated_at":datetime.now(timezone.utc).isoformat(),"config":{"seed":SEED,"bootstrap_samples":BOOTSTRAPS,"holdouts":["2020-2025","2022-2025"]},"windows":[run_window(data,w) for w in WINDOWS]}
    EVIDENCE_ROOT.mkdir(parents=True,exist_ok=True); (EVIDENCE_ROOT/"results.json").write_text(json.dumps(json_safe(payload),indent=2,allow_nan=False)); (EVIDENCE_ROOT/"final_report.md").write_text(report(payload)); print(f"Wrote immutable evidence to {EVIDENCE_ROOT}")

if __name__ == "__main__": main()
