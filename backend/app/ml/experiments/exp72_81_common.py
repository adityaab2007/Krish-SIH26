"""Shared, leakage-audited machinery for the Exp72--Exp81 batch.

This module intentionally trains only from the monthly lifecycle dataset.  It
does not import or write any production model directory.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error

from backend.app.ml.monthly_lifecycle import build_training_dataset
from backend.app.ml.monthly_training import (
    _preprocessor, _regressors, _select_regressor, temporal_project_split,
)

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE_ROOT = ROOT / "models" / "monthly_lifecycle" / "experiments" / "exp72_81_batch"
SEED = 72681
BOOTSTRAPS = 5000

# This is the exact canonical contract selected by the existing lifecycle
# audit on the official monthly archive.  The 32-feature candidate universe is
# deliberately not used as an implicit fallback.
CANONICAL_25 = [
    "approved_cost_cr", "sector_average_delay", "sector_average_cost_overrun",
    "sector", "project_size_category", "cumulative_expenditure_cr",
    "expenditure_ratio", "schedule_slippage_days", "schedule_slippage_ratio",
    "elapsed_duration_days", "planned_duration_days", "duration_ratio",
    "expected_progress_percentage", "revised_cost_cr", "cost_escalation_percentage",
    "implementing_agency", "cost_growth_velocity_3m", "cost_growth_velocity_6m",
    "cost_acceleration", "sector_delay_rate", "sector_cost_overrun_rate",
    "agency_average_delay", "agency_average_cost_overrun", "agency_delay_rate",
    "agency_cost_overrun_rate",
]

@dataclass(frozen=True)
class Window:
    label: str
    train_end: int
    test_start: int
    test_end: int = 2025

WINDOWS = (Window("2001-2019", 2019, 2020), Window("2001-2021", 2021, 2022))

def json_safe(value):
    if isinstance(value, dict): return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating)): value = value.item()
    if isinstance(value, float) and not math.isfinite(value): return None
    return value

def project_fingerprint(frame: pd.DataFrame) -> str:
    ids = sorted(str(x) for x in frame.canonical_project_id.dropna().unique())
    return hashlib.sha256("|".join(ids).encode()).hexdigest()

def prepare() -> pd.DataFrame:
    data, _ = build_training_dataset()
    missing = [f for f in CANONICAL_25 if f not in data.columns]
    if missing or len(CANONICAL_25) != 25:
        raise AssertionError(f"Invalid canonical 25-feature contract: {missing}")
    return data.copy()

def split(data: pd.DataFrame, window: Window) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = data[data.completion_year.between(2001, window.train_end)].copy().reset_index(drop=True)
    test = data[data.completion_year.between(window.test_start, window.test_end)].copy().reset_index(drop=True)
    overlap = set(train.canonical_project_id) & set(test.canonical_project_id)
    if overlap: raise AssertionError("project identities cross temporal boundary")
    if train.empty or test.empty: raise ValueError(f"empty cohort for {window.label}")
    return train, test

def fit_model(train: pd.DataFrame, features: list[str], target: str, seed: int = SEED,
              weights: np.ndarray | None = None, algorithm: str | None = None):
    choices = _regressors(seed)
    name = algorithm or "extra_trees"
    if name not in choices: raise ValueError(name)
    frame = train.copy()
    frame["_batch_weight"] = weights if weights is not None else frame.sample_weight.to_numpy(float)
    pipe = Pipeline([("preprocess", _preprocessor(frame, features)), ("model", choices[name])])
    pipe.fit(frame[features], frame[target], model__sample_weight=frame._batch_weight.to_numpy(float))
    return pipe

def score(actual: pd.Series, predicted: np.ndarray, frame: pd.DataFrame) -> float:
    # The existing contract gives each project total mass one. Recalculate it
    # after every cohort/filter operation, never reuse a stale weight column.
    counts = frame.groupby("canonical_project_id").canonical_project_id.transform("size")
    weights = 1.0 / counts.to_numpy(float)
    return float(mean_absolute_error(actual.to_numpy(float), np.asarray(predicted), sample_weight=weights))

def predictions(model, frame: pd.DataFrame, features: list[str], target: str) -> np.ndarray:
    p = np.asarray(model.predict(frame[features]), dtype=float)
    return np.maximum(0.0, p) if target == "actual_delay_days" else p

def paired_bootstrap(base: pd.DataFrame, challenger: pd.DataFrame, target: str,
                     samples: int = BOOTSTRAPS, seed: int = SEED) -> dict:
    required = {"canonical_project_id", f"actual_{'cost_overrun_percentage' if target == 'cost' else 'delay_days'}", "baseline", "challenger"}
    if not required.issubset(base.columns): raise AssertionError("incomplete prediction ledger")
    key = f"actual_{'cost_overrun_percentage' if target == 'cost' else 'delay_days'}"
    left = base.groupby("canonical_project_id").apply(lambda x: np.mean(np.abs(x[key]-x.baseline)), include_groups=False)
    right = challenger.groupby("canonical_project_id").apply(lambda x: np.mean(np.abs(x[key]-x.challenger)), include_groups=False)
    joined = pd.concat([left.rename("base"), right.rename("challenger")], axis=1).dropna()
    delta = joined.base.to_numpy() - joined.challenger.to_numpy()
    rng = np.random.default_rng(seed); draws = rng.choice(delta, size=(samples, len(delta)), replace=True).mean(axis=1)
    return {"samples": samples, "projects": int(len(delta)), "mean_improvement": float(np.mean(delta)),
            "median_improvement": float(np.median(delta)), "ci95": [float(np.quantile(draws,.025)), float(np.quantile(draws,.975))],
            "probability_challenger_beats_baseline": float(np.mean(draws > 0)),
            "project_win_rate": float(np.mean(delta > 0))}

def ledger(test: pd.DataFrame, base: np.ndarray, challenger: np.ndarray) -> pd.DataFrame:
    out = test[["canonical_project_id", "snapshot_date", "actual_cost_overrun_percentage", "actual_delay_days"]].copy()
    out["baseline"] = base; out["challenger"] = challenger
    return out

def causal_consensus(frame: pd.DataFrame, predictions_: np.ndarray, count: int = 3) -> tuple[np.ndarray, dict]:
    out = np.asarray(predictions_, dtype=float).copy(); available = []
    ordered = frame.assign(_p=out, _position=np.arange(len(frame))).sort_values(["canonical_project_id", "snapshot_date"])
    for _, group in ordered.groupby("canonical_project_id", sort=False):
        vals = group._p.to_numpy()
        for pos in range(len(group)):
            history = vals[max(0, pos-count+1):pos+1]
            out[int(group.iloc[pos]._position)] = float(np.median(history))
            available.append(len(history))
    return out, {str(n): int(available.count(n)) for n in range(1, 5)} | {"4+": int(sum(n >= 4 for n in available))}

def append_prototypes(train: pd.DataFrame, test: pd.DataFrame, features: list[str], k: int) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    numeric = [f for f in features if f not in {"sector", "project_size_category", "implementing_agency", "ministry"}]
    imputer = SimpleImputer(strategy="median"); scaler = StandardScaler()
    a = scaler.fit_transform(imputer.fit_transform(train[numeric])); b = scaler.transform(imputer.transform(test[numeric]))
    km = KMeans(n_clusters=min(k, max(2, len(train)//3)), random_state=SEED, n_init=10).fit(a)
    ta, tb = train.copy(), test.copy()
    distances_a, distances_b = km.transform(a), km.transform(b)
    names = []
    for i in range(distances_a.shape[1]):
        name = f"prototype_distance_{i+1}"; names.append(name); ta[name] = distances_a[:, i]; tb[name] = distances_b[:, i]
    ta["nearest_prototype"] = km.predict(a).astype(str); tb["nearest_prototype"] = km.predict(b).astype(str)
    names.append("nearest_prototype")
    return ta, tb, features + names

def feature_stability(train: pd.DataFrame, threshold: float = .6) -> tuple[list[str], dict]:
    years = sorted(int(y) for y in train.completion_year.dropna().unique())
    folds = []
    for year in years[2:]:
        fit = train[train.completion_year < year]; val = train[train.completion_year == year]
        if fit.empty or val.empty: continue
        model = fit_model(fit, CANONICAL_25, "actual_cost_overrun_percentage", seed=SEED + year)
        importance = getattr(model.named_steps["model"], "feature_importances_", np.zeros(len(model.named_steps["preprocess"].get_feature_names_out())))
        names = model.named_steps["preprocess"].get_feature_names_out()
        grouped = {f: float(sum(v for n,v in zip(names,importance) if n.split("__",1)[-1] == f or n.split("__",1)[-1].startswith(f+"_"))) for f in CANONICAL_25}
        folds.append(sorted(grouped, key=grouped.get, reverse=True))
    stability = {f: float(np.mean([f in ranking[:max(1, len(ranking)//2)] for ranking in folds])) if folds else 1.0 for f in CANONICAL_25}
    selected = [f for f in CANONICAL_25 if stability[f] >= threshold] or CANONICAL_25[:]
    return selected, {"threshold": threshold, "fold_rankings": folds, "stability": stability, "selected": selected, "rejected": [f for f in CANONICAL_25 if f not in selected]}
