"""Run Experiment 10 on the fixed 2022-2025 cohort."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.ml.experiments.temporal_stacking_exp10 import run_experiment
import pandas as pd

if __name__ == "__main__":
    import json
    root = Path(__file__).resolve().parents[1]
    cached = root / "data" / "processed" / "paimana_snapshot_training_dataset.csv"
    identity_path = root / "data" / "processed" / "paimana_identity_audit.csv"
    data = pd.read_csv(cached, low_memory=False) if cached.exists() and identity_path.exists() else None
    identity = pd.read_csv(identity_path, low_memory=False) if data is not None else None
    print(json.dumps(run_experiment(data, identity), indent=2))
