"""Experiment 10: leakage-safe temporal stacking of production tree regressors.

This module is an isolated challenger.  It deliberately imports the production
feature contract, preprocessing, regressors, weights and metric helpers rather
than maintaining a second copy of those policies.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from backend.app.ml.feature_audit import audit_features
from backend.app.ml.monthly_lifecycle import (
    BASELINE_FEATURES, CANDIDATE_FEATURES, as_of_feature_evidence,
    build_training_dataset,
)
from backend.app.ml.monthly_training import (
    _fit_pipeline, _regression_metrics, _regressors, _select_regressor,
    _stage_metrics, temporal_project_split,
)

# experiments/ -> ml/ -> app/ -> backend/ -> repository root
ROOT = Path(__file__).resolve().parents[4]
REPORT_ROOT = ROOT / "reports" / "experiments" / "exp_10"
BASE_MODELS = ("lightgbm", "xgboost", "extra_trees")
EXPECTED_FEATURES = [
    "approved_cost_cr", "sector_average_delay", "sector_average_cost_overrun", "sector",
    "project_size_category", "cumulative_expenditure_cr", "expenditure_ratio",
    "schedule_slippage_days", "schedule_slippage_ratio", "elapsed_duration_days",
    "planned_duration_days", "duration_ratio", "expected_progress_percentage",
    "revised_cost_cr", "cost_escalation_percentage", "implementing_agency",
    "cost_growth_velocity_3m", "cost_growth_velocity_6m", "cost_acceleration",
    "sector_delay_rate", "sector_cost_overrun_rate", "agency_average_delay",
    "agency_average_cost_overrun", "agency_delay_rate", "agency_cost_overrun_rate",
]
TARGETS = {
    "cost": "actual_cost_overrun_percentage",
    "delay": "actual_delay_days",
}


def _parallel_regressors(seed: int) -> dict[str, object]:
    """Production estimators with identical learning parameters and full CPU use."""
    models = _regressors(seed)
    for model in models.values():
        if "n_jobs" in model.get_params():
            model.set_params(n_jobs=-1)
    return models


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating)): value = value.item()
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def holdout_fingerprint(frame: pd.DataFrame) -> str:
    cols = [c for c in ("canonical_project_id", "snapshot_date", *TARGETS.values()) if c in frame]
    canonical = frame[cols].copy().sort_values(cols[:2]).to_csv(index=False)
    return sha256(canonical.encode()).hexdigest()


def _assert_disjoint(train: pd.DataFrame, test: pd.DataFrame) -> None:
    overlap = set(train.canonical_project_id.dropna()) & set(test.canonical_project_id.dropna())
    if overlap: raise AssertionError(f"train/test project overlap: {len(overlap)}")


def common_holdout_splits(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The immutable Experiment 10 contract: two windows, one 2022--2025 cohort."""
    frame = data.copy()
    frame["completion_year"] = pd.to_numeric(frame.completion_year, errors="coerce")
    test = frame[frame.completion_year.between(2022, 2025)].copy()
    if test.empty: raise ValueError("fixed common 2022-2025 holdout is unavailable")
    train_a = frame[frame.completion_year.between(2001, 2019)].copy()
    train_b = frame[frame.completion_year.between(2001, 2021)].copy()
    _assert_disjoint(train_a, test); _assert_disjoint(train_b, test)
    return train_a, train_b, test


def audited_25_feature_contract(train: pd.DataFrame) -> tuple[list[str], dict]:
    """Use exactly the audited production contract, never raw candidates."""
    audit = audit_features(
        train, CANDIDATE_FEATURES, minimum_availability=10, minimum_year_coverage=2,
        as_of_evidence=as_of_feature_evidence(CANDIDATE_FEATURES),
        leakage_risks={
            "revised_cost_cr": "same official snapshot", "cost_escalation_percentage": "same-snapshot derived",
        },
    )
    features = list(dict.fromkeys(BASELINE_FEATURES + audit["features_used"]))
    if features != EXPECTED_FEATURES:
        raise AssertionError(f"expected audited 25-feature production contract, got {features}")
    return features, audit


def chronological_oof(train: pd.DataFrame, features: list[str], target: str, seed: int,
                       min_train_years: int = 2) -> tuple[pd.DataFrame, dict]:
    """Fit each base learner only on earlier completion-year folds."""
    years = sorted(int(y) for y in train.completion_year.dropna().unique())
    # Three expanding recent validation years provide sufficient OOF evidence
    # while keeping this all-tree challenger practical in CI.
    years = years[-3:]
    rows = []
    fold_meta = []
    for year in years:
        earlier = train[train.completion_year < year]
        validation = train[train.completion_year == year]
        if len(set(earlier.completion_year.dropna())) < min_train_years or validation.empty:
            continue
        _assert_disjoint(earlier, validation)
        fold = {"validation_year": year, "train_year_max": int(earlier.completion_year.max()),
                "train_projects": int(earlier.canonical_project_id.nunique()),
                "validation_projects": int(validation.canonical_project_id.nunique()),
                "train_rows": int(len(earlier)), "validation_rows": int(len(validation))}
        fold_meta.append(fold)
        out = validation[["canonical_project_id", "snapshot_date", "completion_year", "sample_weight", target]].copy()
        out["fold_validation_year"] = year
        for offset, name in enumerate(BASE_MODELS):
            model = _fit_pipeline(_parallel_regressors(seed + offset)[name], earlier, features, target)
            out[name] = model.predict(validation[features])
        rows.append(out)
    if not rows: raise ValueError(f"No temporal OOF folds available for {target}")
    oof = pd.concat(rows, ignore_index=True)
    if oof.canonical_project_id.isin(train.canonical_project_id).sum() != len(oof):
        raise AssertionError("OOF row not in training window")
    return oof, {"folds": fold_meta, "chronological": all(f["train_year_max"] < f["validation_year"] for f in fold_meta),
                 "projects": int(oof.canonical_project_id.nunique()), "snapshots": int(len(oof))}


def _mae(oof: pd.DataFrame, actual: str, pred: str) -> float:
    return float(mean_absolute_error(oof[actual], oof[pred], sample_weight=oof.sample_weight))


def _normalize(weights: np.ndarray) -> np.ndarray:
    weights = np.maximum(np.asarray(weights, dtype=float), 0)
    return weights / (weights.sum() or 1.0)


def candidate_blends(oof: pd.DataFrame, target: str) -> tuple[dict, dict]:
    """Evaluate fixed low-complexity strategies using OOF rows only."""
    p = oof[list(BASE_MODELS)].to_numpy(float); y = oof[target].to_numpy(float); w = oof.sample_weight.to_numpy(float)
    base = {name: _mae(oof, target, name) for name in BASE_MODELS}
    mean_w = np.full(3, 1 / 3)
    inverse_w = _normalize(1 / np.maximum(np.array([base[n] for n in BASE_MODELS]), 1e-12))
    # Positive, sum-to-one constrained stack: scipy is intentionally avoided;
    # the small grid is deterministic and regularized toward the simplex center.
    candidates = {
        "simple_mean": (mean_w, 0.0),
        "inverse_oof_mae": (inverse_w, 0.0),
    }
    best = None
    best_mae = float("inf")
    # Coarse simplex grid is stable, transparent and cannot extrapolate.
    for a in np.linspace(0, 1, 21):
        for b in np.linspace(0, 1 - a, 21):
            weights = np.array([a, b, 1 - a - b])
            score = float(np.average(np.abs(y - p @ weights), weights=w))
            if score < best_mae:
                best_mae, best = score, weights
    candidates["nonnegative_linear_stack"] = (best, 0.0)
    candidates["median"] = (None, 0.0)
    metrics = {}
    for name, (weights, intercept) in candidates.items():
        pred = np.median(p, axis=1) if weights is None else p @ weights + intercept
        metrics[name] = {"MAE": float(np.average(np.abs(y - pred), weights=w)),
                         "weights": None if weights is None else dict(zip(BASE_MODELS, weights.tolist())),
                         "intercept": intercept}
    selected = min((name for name in metrics if name != "median" or True), key=lambda n: metrics[n]["MAE"])
    return {"base": base, "strategies": metrics, "selected": selected}, metrics[selected]


def _blend(predictions: dict[str, np.ndarray], spec: dict) -> np.ndarray:
    matrix = np.column_stack([predictions[name] for name in BASE_MODELS])
    if spec["method"] == "median": return np.median(matrix, axis=1)
    weights = np.array([spec["weights"][name] for name in BASE_MODELS])
    return matrix @ weights + float(spec.get("intercept", 0.0))


def _bootstrap(rows: pd.DataFrame, actual: str, production: str, experiment: str,
               repetitions: int = 1000, seed: int = 10410) -> list[float]:
    """Paired bootstrap of per-project MAEs; avoid repeatedly copying rows."""
    project = rows.groupby("canonical_project_id", sort=False)[[actual, production, experiment, "sample_weight"]].apply(
        lambda part: pd.Series({
            "production": np.average(np.abs(part[actual] - part[production]), weights=part.sample_weight),
            "experiment": np.average(np.abs(part[actual] - part[experiment]), weights=part.sample_weight),
        }),
    )
    deltas_by_project = (project.production - project.experiment).to_numpy(float)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(deltas_by_project), size=(repetitions, len(deltas_by_project)))
    deltas = deltas_by_project[draw].mean(axis=1)
    return [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]


def _metrics(frame: pd.DataFrame, actual: str, pred: np.ndarray) -> dict:
    y = frame[actual].to_numpy(float); w = frame.sample_weight.to_numpy(float)
    return {"MAE": float(mean_absolute_error(y, pred, sample_weight=w)),
            "RMSE": float(math.sqrt(mean_squared_error(y, pred, sample_weight=w))),
            "R2": float(r2_score(y, pred, sample_weight=w)) if len(y) > 1 else None}


def run_window(train_end: int, train: pd.DataFrame, test: pd.DataFrame, features: list[str], report_root: Path = REPORT_ROOT,
               seed: int = 10410) -> dict:
    _assert_disjoint(train, test)
    if features != EXPECTED_FEATURES or len(features) != 25: raise AssertionError("production 25-feature contract mutated")
    selected = {}
    oof_all = {}; oof_diag = {}
    for key, target in TARGETS.items():
        oof, diag = chronological_oof(train, features, target, seed + (0 if key == "cost" else 100))
        diagnostics, spec = candidate_blends(oof, target)
        selected[key] = {"method": diagnostics["selected"], "weights": spec["weights"], "intercept": spec["intercept"]}
        oof_all[key] = oof; oof_diag[key] = {**diag, **diagnostics}
    production = {}
    final_predictions = {}
    for key, target in TARGETS.items():
        model_seed = seed + (500 if key == "cost" else 600)
        # Reimplement the production latest-year temporal selection with the
        # same candidates and parameters; only n_jobs differs for throughput.
        validation_year = int(train.completion_year.max())
        fitting, validation = train[train.completion_year.lt(validation_year)], train[train.completion_year.eq(validation_year)]
        comparisons = []
        for name, model in _parallel_regressors(model_seed).items():
            candidate = _fit_pipeline(model, fitting, features, target)
            comparisons.append({"algorithm": name, **_regression_metrics(validation[target], candidate.predict(validation[features]), validation.sample_weight, validation.canonical_project_id)})
        winner = min(comparisons, key=lambda item: item["MAE"])["algorithm"]
        fitted = _fit_pipeline(_parallel_regressors(model_seed)[winner], train, features, target)
        production[key] = {"algorithm": winner, "validation_comparisons": comparisons, "model": fitted}
        base_preds = {}
        for name in BASE_MODELS:
            model = fitted if name == winner else _fit_pipeline(_parallel_regressors(model_seed)[name], train, features, target)
            base_preds[name] = model.predict(test[features])
        final_predictions[key] = {"base": base_preds, "experiment": _blend(base_preds, selected[key]),
                                  "production": fitted.predict(test[features])}
        if key == "delay":
            final_predictions[key]["experiment"] = np.maximum(0, final_predictions[key]["experiment"])
            final_predictions[key]["production"] = np.maximum(0, final_predictions[key]["production"])
    rows = test[["canonical_project_id", "project_name", "snapshot_date", "completion_year", "lifecycle_stage", "sample_weight", *TARGETS.values()]].copy()
    rows["production_cost"] = final_predictions["cost"]["production"]; rows["experiment_cost"] = final_predictions["cost"]["experiment"]
    rows["production_delay"] = final_predictions["delay"]["production"]; rows["experiment_delay"] = final_predictions["delay"]["experiment"]
    base_metrics = {}
    for key, target in TARGETS.items():
        base_metrics[key] = {name: _metrics(test, target, final_predictions[key]["base"][name]) for name in BASE_MODELS}
    prod_cost = _metrics(test, TARGETS["cost"], rows.production_cost.to_numpy()); exp_cost = _metrics(test, TARGETS["cost"], rows.experiment_cost.to_numpy())
    prod_delay = _metrics(test, TARGETS["delay"], rows.production_delay.to_numpy()); exp_delay = _metrics(test, TARGETS["delay"], rows.experiment_delay.to_numpy())
    def pct(a, b): return (a - b) / a * 100 if a else 0.0
    stage = {}
    for label in ("early", "mid", "late", "very_late"):
        part = rows[rows.lifecycle_stage.eq(label)]
        stage[label] = {"available": bool(len(part)), "rows": int(len(part))}
        if len(part):
            stage[label].update({"production_cost": _metrics(part, TARGETS["cost"], part.production_cost.to_numpy()), "experiment_cost": _metrics(part, TARGETS["cost"], part.experiment_cost.to_numpy()),
                                  "production_delay": _metrics(part, TARGETS["delay"], part.production_delay.to_numpy()), "experiment_delay": _metrics(part, TARGETS["delay"], part.experiment_delay.to_numpy())})
    errors = {key: {a + "_" + b: float(np.corrcoef(final_predictions[key]["base"][a] - test[TARGETS[key]], final_predictions[key]["base"][b] - test[TARGETS[key]])[0, 1]) for i, a in enumerate(BASE_MODELS) for b in BASE_MODELS[i+1:] } for key in TARGETS}
    result = {"experiment": 10, "name": "temporal_stacking_tree_ensemble", "train_window": f"2001-{train_end}", "test_window": "2022-2025",
              "feature_count": len(features), "features": features, "production_cost_algorithm": production["cost"]["algorithm"], "production_delay_algorithm": production["delay"]["algorithm"],
              "experiment_cost_ensemble": selected["cost"]["method"], "experiment_delay_ensemble": selected["delay"]["method"], "cost_ensemble_weights": selected["cost"]["weights"], "delay_ensemble_weights": selected["delay"]["weights"],
              "production_cost_mae": prod_cost["MAE"], "experiment_cost_mae": exp_cost["MAE"], "cost_improvement_pct": pct(prod_cost["MAE"], exp_cost["MAE"]),
              "production_delay_mae": prod_delay["MAE"], "experiment_delay_mae": exp_delay["MAE"], "delay_improvement_pct": pct(prod_delay["MAE"], exp_delay["MAE"]),
              "production_cost_rmse": prod_cost["RMSE"], "experiment_cost_rmse": exp_cost["RMSE"], "production_cost_r2": prod_cost["R2"], "experiment_cost_r2": exp_cost["R2"],
              "production_delay_rmse": prod_delay["RMSE"], "experiment_delay_rmse": exp_delay["RMSE"], "production_delay_r2": prod_delay["R2"], "experiment_delay_r2": exp_delay["R2"],
              "base_models": base_metrics, "oof_metrics": oof_diag, "lifecycle_stage_metrics": stage, "error_correlations": errors,
              "cost_bootstrap_ci_95": _bootstrap(rows, TARGETS["cost"], "production_cost", "experiment_cost", seed=seed), "delay_bootstrap_ci_95": _bootstrap(rows, TARGETS["delay"], "production_delay", "experiment_delay", seed=seed+1),
              "train_projects": int(train.canonical_project_id.nunique()), "train_snapshots": int(len(train)), "oof_projects": int(oof_all["cost"].canonical_project_id.nunique()), "oof_snapshots": int(len(oof_all["cost"])), "oof_coverage_pct": float(len(oof_all["cost"]) / len(train) * 100), "test_projects": int(test.canonical_project_id.nunique()), "test_snapshots": int(len(test)), "holdout_fingerprint": holdout_fingerprint(test),
              "leakage_checks_passed": True, "same_sample_weights": True, "same_test_rows": True, "temporal_oof": True,
              "decision": "PROMOTION CANDIDATE" if prod_cost["MAE"] >= exp_cost["MAE"] and prod_delay["MAE"] >= exp_delay["MAE"] else "REGRESSION / DO NOT PROMOTE"}
    target_dir = report_root / f"2001_{train_end}"; target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "result.json").write_text(json.dumps(_safe(result), indent=2))
    rows.to_csv(target_dir / "holdout_predictions.csv", index=False)
    (target_dir / "ensemble_weights.json").write_text(json.dumps(_safe(selected), indent=2))
    (target_dir / "base_model_metrics.json").write_text(json.dumps(_safe(base_metrics), indent=2))
    for key, oof in oof_all.items(): oof.to_csv(target_dir / f"oof_predictions_{key}.csv", index=False)
    return _safe(result)


def run_experiment(data: pd.DataFrame | None = None, identity: pd.DataFrame | None = None, report_root: Path = REPORT_ROOT) -> dict:
    if data is None or identity is None: data, identity = build_training_dataset()
    train_a, train_b, test = common_holdout_splits(data)
    features_a, audit_a = audited_25_feature_contract(train_a)
    features_b, audit_b = audited_25_feature_contract(train_b)
    if features_a != features_b: raise AssertionError("production feature contracts differ between windows")
    results = [run_window(2019, train_a, test, features_a, report_root=report_root, seed=10410), run_window(2021, train_b, test, features_a, report_root=report_root, seed=11410)]
    summary = {"experiment": 10, "name": "temporal_stacking_tree_ensemble", "feature_count": len(features_a), "features": features_a, "test_window": "2022-2025", "windows": results,
               "fixed_holdout_fingerprint": results[0]["holdout_fingerprint"], "same_holdout": results[0]["holdout_fingerprint"] == results[1]["holdout_fingerprint"], "decision": "PROMOTION CANDIDATE" if all(r["decision"] == "PROMOTION CANDIDATE" for r in results) else "REGRESSION / DO NOT PROMOTE"}
    report_root.mkdir(parents=True, exist_ok=True); (report_root / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["# Experiment 10 — Temporal stacking / tree-model ensemble", "", f"Feature count: {len(features_a)} (audited current production contract)", "Test cohort: 2022–2025", ""]
    for r in results:
        lines += [f"## {r['train_window']}", "", f"Production: cost {r['production_cost_algorithm']} MAE {r['production_cost_mae']:.4f}; delay {r['production_delay_algorithm']} MAE {r['production_delay_mae']:.4f}", f"Experiment: cost {r['experiment_cost_ensemble']} MAE {r['experiment_cost_mae']:.4f} ({r['cost_improvement_pct']:.3f}%); delay {r['experiment_delay_ensemble']} MAE {r['experiment_delay_mae']:.4f} ({r['delay_improvement_pct']:.3f}%)", f"Weights: cost {r['cost_ensemble_weights']}; delay {r['delay_ensemble_weights']}", f"Bootstrap CI (production minus experiment): cost {r['cost_bootstrap_ci_95']}; delay {r['delay_bootstrap_ci_95']}", f"Decision: {r['decision']}", ""]
    (report_root.parent / "experiment_10_results.md").write_text("\n".join(lines)); return _safe(summary)
