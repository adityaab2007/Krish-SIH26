"""Experiment 7: isolated hierarchical agency/sector residual correction.

This module never writes production model artifacts.  It trains the existing
25-feature lifecycle contract, then applies a cost-only correction learned
from one cross-fitted residual per training project.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from backend.app.ml.monthly_lifecycle import training_as_of_invariants
from backend.app.ml.monthly_training import _fit_pipeline, _regression_metrics, _regressors

AGENCY_K = 12.0
SECTOR_K = 20.0
AGENCY_WEIGHT = 0.65
SECTOR_WEIGHT = 0.35
MAX_ABS_CORRECTION = 15.0
EXPECTED_FEATURES = [
    "approved_cost_cr", "sector_average_delay", "sector_average_cost_overrun", "sector",
    "project_size_category", "cumulative_expenditure_cr", "expenditure_ratio",
    "schedule_slippage_days", "schedule_slippage_ratio", "elapsed_duration_days",
    "planned_duration_days", "duration_ratio", "expected_progress_percentage", "revised_cost_cr",
    "cost_escalation_percentage", "implementing_agency", "cost_growth_velocity_3m",
    "cost_growth_velocity_6m", "cost_acceleration", "sector_delay_rate", "sector_cost_overrun_rate",
    "agency_average_delay", "agency_average_cost_overrun", "agency_delay_rate", "agency_cost_overrun_rate",
]
FEATURES = EXPECTED_FEATURES.copy()


def shrink(mean: float, count: int, k: float) -> float:
    return float(mean * count / (count + k))


def _group_prior(rows: pd.DataFrame, group: str, k: float) -> dict[str, float]:
    grouped = rows.groupby(group, dropna=False).residual.agg(["mean", "count"])
    return {str(key): shrink(float(value["mean"]), int(value["count"]), k) for key, value in grouped.iterrows()}


def build_priors(project_residuals: pd.DataFrame) -> dict:
    """Build priors from exactly one residual row per training project."""
    required = {"project_id", "implementing_agency", "sector", "residual"}
    missing = required - set(project_residuals.columns)
    if missing:
        raise ValueError(f"missing residual columns: {sorted(missing)}")
    if project_residuals.project_id.duplicated().any():
        raise ValueError("one-project-one-residual invariant violated")
    frame = project_residuals.copy()
    frame["implementing_agency"] = frame.implementing_agency.fillna("__UNKNOWN__").astype(str)
    frame["sector"] = frame.sector.fillna("__UNKNOWN__").astype(str)
    return {
        "agency": _group_prior(frame, "implementing_agency", AGENCY_K),
        "sector": _group_prior(frame, "sector", SECTOR_K),
        "agency_raw_means": frame.groupby("implementing_agency").residual.mean().to_dict(),
        "sector_raw_means": frame.groupby("sector").residual.mean().to_dict(),
        "agency_counts": frame.groupby("implementing_agency").size().astype(int).to_dict(),
        "sector_counts": frame.groupby("sector").size().astype(int).to_dict(),
    }


def apply_correction(predictions: np.ndarray, frame: pd.DataFrame, priors: dict) -> tuple[np.ndarray, np.ndarray]:
    agency = frame.implementing_agency.fillna("__UNKNOWN__").astype(str)
    sector = frame.sector.fillna("__UNKNOWN__").astype(str)
    a = agency.map(priors.get("agency", {})).fillna(0.0).to_numpy(float)
    s = sector.map(priors.get("sector", {})).fillna(0.0).to_numpy(float)
    correction = np.clip(AGENCY_WEIGHT * a + SECTOR_WEIGHT * s, -MAX_ABS_CORRECTION, MAX_ABS_CORRECTION)
    return np.asarray(predictions, dtype=float) + correction, correction


def fingerprint(frame: pd.DataFrame) -> str:
    columns = [c for c in ["canonical_project_id", "snapshot_date", "actual_cost_overrun_percentage"] if c in frame]
    payload = frame[columns].sort_values(columns).to_csv(index=False).encode()
    return hashlib.sha256(payload).hexdigest()


def project_bootstrap(rows: pd.DataFrame, seed: int = 26107, iterations: int = 2000) -> list[float]:
    grouped = rows.assign(
        production_abs=(rows.actual_cost_overrun_percentage - rows.production_cost).abs(),
        experiment_abs=(rows.actual_cost_overrun_percentage - rows.experiment_cost).abs(),
    ).groupby("canonical_project_id")[["production_abs", "experiment_abs"]].mean()
    if grouped.empty:
        return [None, None]
    rng = np.random.default_rng(seed)
    values = grouped.to_numpy(float)
    diffs = np.empty(iterations)
    for i in range(iterations):
        sample = values[rng.integers(0, len(values), len(values))]
        diffs[i] = np.mean(sample[:, 0] - sample[:, 1])
    return [round(float(np.quantile(diffs, .025)), 4), round(float(np.quantile(diffs, .975)), 4)]


def _cross_fitted_project_residuals(train: pd.DataFrame, features: list[str], selected_name: str) -> pd.DataFrame:
    """Predict each training project from an earlier-year model only."""
    years = sorted(int(y) for y in train.completion_year.dropna().unique())
    pieces = []
    # Four chronological blocks keep the cross-fit practical while ensuring
    # every scored block is predicted only from strictly earlier years.
    blocks = np.array_split(np.asarray(years[1:], dtype=int), min(4, max(1, len(years) - 1)))
    for block in blocks:
        if len(block) == 0:
            continue
        earlier = train[train.completion_year < int(block[0])]
        current = train[train.completion_year.isin(block)]
        if earlier.canonical_project_id.nunique() < 5 or current.empty:
            continue
        model = _fit_pipeline(_regressors(26701 + int(block[0]))[selected_name], earlier, features, "actual_cost_overrun_percentage")
        current = current.copy()
        current["prediction"] = model.predict(current[features])
        pieces.append(current)
    if not pieces:
        raise ValueError("insufficient temporal folds for cross-fitted residuals")
    scored = pd.concat(pieces, ignore_index=True)
    scored["residual"] = scored.actual_cost_overrun_percentage - scored.prediction
    scored = scored.sort_values(["canonical_project_id", "completion_year", "snapshot_date"])
    return scored.groupby("canonical_project_id", as_index=False).first()[
        ["canonical_project_id", "implementing_agency", "sector", "residual"]
    ].rename(columns={"canonical_project_id": "project_id"})


def evaluate_window(train: pd.DataFrame, test: pd.DataFrame, *, window: str, out_dir: Path) -> dict:
    if len(FEATURES) != 25:
        raise AssertionError("production feature contract is not exactly 25 features")
    if set(train.canonical_project_id) & set(test.canonical_project_id):
        raise AssertionError("training/test project leakage")
    for frame in (train, test):
        if not training_as_of_invariants(frame)["passed"]:
            raise AssertionError("as-of invariant failure")
    # This is the currently selected production algorithm in the verified
    # 25-feature artifacts. Both arms use the exact same freshly fit models.
    cost_name = delay_name = "extra_trees"
    cost_model = _fit_pipeline(_regressors(26601)[cost_name], train, FEATURES, "actual_cost_overrun_percentage")
    delay_model = _fit_pipeline(_regressors(26602)[delay_name], train, FEATURES, "actual_delay_days")
    production_cost = cost_model.predict(test[FEATURES])
    production_delay = np.maximum(0, delay_model.predict(test[FEATURES]))
    residual_rows = _cross_fitted_project_residuals(train, FEATURES, cost_name)
    priors = build_priors(residual_rows)
    experiment_cost, correction = apply_correction(production_cost, test, priors)
    rows = test[["canonical_project_id", "project_name", "snapshot_date", "lifecycle_stage", "actual_cost_overrun_percentage", "actual_delay_days", "sample_weight"]].copy()
    rows["production_cost"] = production_cost; rows["experiment_cost"] = experiment_cost
    rows["production_delay"] = production_delay; rows["experiment_delay"] = production_delay
    rows["correction"] = correction
    cost_p = _regression_metrics(rows.actual_cost_overrun_percentage, production_cost, rows.sample_weight, rows.canonical_project_id)
    cost_e = _regression_metrics(rows.actual_cost_overrun_percentage, experiment_cost, rows.sample_weight, rows.canonical_project_id)
    delay = _regression_metrics(rows.actual_delay_days, production_delay, rows.sample_weight, rows.canonical_project_id)
    stage = {}
    for name in ["early", "mid", "late", "very_late"]:
        part = rows[rows.lifecycle_stage.eq(name)]
        if not part.empty:
            production_mae = _regression_metrics(part.actual_cost_overrun_percentage, part.production_cost, part.sample_weight, part.canonical_project_id)["MAE"]
            experiment_mae = _regression_metrics(part.actual_cost_overrun_percentage, part.experiment_cost, part.sample_weight, part.canonical_project_id)["MAE"]
            stage[name] = {"production_cost_mae": production_mae, "experiment_cost_mae": experiment_mae, "improvement_pct": round((production_mae - experiment_mae) / production_mae * 100, 4) if production_mae else 0.0}
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out_dir / "prediction_validation.csv", index=False)
    (out_dir / "agency_priors.json").write_text(json.dumps(priors["agency"], indent=2))
    (out_dir / "sector_priors.json").write_text(json.dumps(priors["sector"], indent=2))
    raw_means = list(priors["agency_raw_means"].values()) + list(priors["sector_raw_means"].values())
    bootstrap = project_bootstrap(rows)
    result = {"experiment": 7, "train_window": window, "test_window": "2022-2025", "feature_count": len(FEATURES), "features": FEATURES, "production_cost_mae": cost_p["MAE"], "experiment_cost_mae": cost_e["MAE"], "cost_improvement_pct": round((cost_p["MAE"]-cost_e["MAE"])/cost_p["MAE"]*100, 4), "production_cost_mape": cost_p["MAPE"], "experiment_cost_mape": cost_e["MAPE"], "production_delay_mae": delay["MAE"], "experiment_delay_mae": delay["MAE"], "delay_improvement_pct": 0.0, "production_cost_rmse": cost_p["RMSE"], "experiment_cost_rmse": cost_e["RMSE"], "production_cost_r2": cost_p["R2"], "experiment_cost_r2": cost_e["R2"], "bootstrap_ci_95": bootstrap, "train_projects": int(train.canonical_project_id.nunique()), "train_snapshots": int(len(train)), "test_projects": int(test.canonical_project_id.nunique()), "test_snapshots": int(len(test)), "holdout_fingerprint": fingerprint(test), "selected_cost_algorithm": cost_name, "selected_delay_algorithm": delay_name, "delay_predictions_unchanged": bool(np.array_equal(production_delay, rows.experiment_delay.to_numpy())), "lifecycle_stages": stage, "prior_diagnostics": {"agency_groups": len(priors["agency"]), "sector_groups": len(priors["sector"]), "sparse_agencies": sum(v < 3 for v in priors["agency_counts"].values()), "max_raw_residual_mean": max(raw_means, default=0.0), "max_shrunk_agency_prior": max(priors["agency"].values(), default=0.0), "min_shrunk_agency_prior": min(priors["agency"].values(), default=0.0), "max_applied_correction": max(correction, default=0.0), "min_applied_correction": min(correction, default=0.0), "test_agency_correction_pct": round(float((np.abs(test.implementing_agency.astype(str).map(priors["agency"]).fillna(0).to_numpy()) > 0).mean()*100), 3), "test_sector_correction_pct": round(float((test.sector.astype(str).map(priors["sector"]).fillna(0).to_numpy()!=0).mean()*100), 3), "test_zero_correction_pct": round(float((correction == 0).mean()*100), 3), "cap_pct": round(float((np.abs(correction) >= MAX_ABS_CORRECTION).mean()*100), 3)}, "conservative_robust": bool(bootstrap[0] is not None and bootstrap[0] > 0 and all(v.get("improvement_pct", 0) >= 0 for v in stage.values() if v.get("production_cost_mae")))}
    result["decision"] = "IMPROVED" if result["cost_improvement_pct"] > 0 else "REGRESSED"
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result
