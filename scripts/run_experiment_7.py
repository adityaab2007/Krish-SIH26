"""Run isolated Experiment 7 on fixed 2022-2025 common holdout."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.ml.experiments.hierarchical_residual_priors_exp7 import evaluate_window
from backend.app.ml.monthly_lifecycle import TRAINING_DATA, build_training_dataset
OUT = ROOT / "reports" / "experiments" / "exp_7"


def main() -> None:
    if TRAINING_DATA.exists():
        data = __import__("pandas").read_csv(TRAINING_DATA, low_memory=False)
        for column in ("snapshot_date", "completion_date", "planned_start_date", "planned_completion_date"):
            if column in data:
                data[column] = __import__("pandas").to_datetime(data[column], errors="coerce")
    else:
        data, _identity = build_training_dataset()
    data["completion_year"] = data.completion_year.astype(int)
    common_test = data[data.completion_year.between(2022, 2025)].copy()
    if common_test.empty:
        raise RuntimeError("fixed 2022-2025 common holdout is unavailable")
    results = []
    for end in (2019, 2021):
        train = data[data.completion_year.between(2001, end)].copy()
        overlap = set(train.canonical_project_id) & set(common_test.canonical_project_id)
        if overlap:
            raise AssertionError(f"train/test overlap for {end}: {len(overlap)}")
        result = evaluate_window(train, common_test, window=f"2001-{end}", out_dir=OUT / f"2001_{end}")
        results.append(result)
        print(f"\n================================\nTRAIN 2001-{end}\nTEST 2022-2025\n================================")
        for key in ("production_cost_mae", "experiment_cost_mae", "cost_improvement_pct", "production_delay_mae", "experiment_delay_mae", "delay_improvement_pct", "train_projects", "train_snapshots", "test_projects", "test_snapshots", "feature_count", "holdout_fingerprint", "decision"):
            print(f"{key}: {result[key]}")
    (OUT / "summary.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(results, indent=2))
    verdict = "PROMOTION CANDIDATE" if all(r["decision"] == "IMPROVED" and r["delay_predictions_unchanged"] and r["conservative_robust"] for r in results) else "REGRESSION / DO NOT PROMOTE"
    lines = ["# Experiment 7 results", "", "| Training | Production cost MAE | Experiment cost MAE | Cost improvement | Production MAPE | Experiment MAPE | Verdict |", "|---|---:|---:|---:|---:|---:|---|"]
    for r in results:
        lines.append(f"| {r['train_window']} | {r['production_cost_mae']} | {r['experiment_cost_mae']} | {r['cost_improvement_pct']}% | {r['production_cost_mape']}% | {r['experiment_cost_mape']}% | {r['decision']} |")
    lines += ["", f"Overall verdict: **{verdict}**", "", "Production model artifacts are not written by this runner."]
    (ROOT / "reports" / "experiments" / "experiment_7_results.md").write_text("\n".join(lines))
    print(f"\nVerdict: {verdict}")


if __name__ == "__main__":
    main()
