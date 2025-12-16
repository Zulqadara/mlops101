import os
import joblib
import uuid
import json
from datetime import datetime
from pathlib import Path

from train import train_model  # Import your training function


# ------------------------------------------------------------
# 1. CONFIG
# ------------------------------------------------------------
DATASETS_DIR = Path("data/processed/splits")  # contains split1.csv, split2.csv, split3.csv
MODELS_DIR = Path("models/versions")          # where versioned models will be stored
METADATA_FILE = MODELS_DIR / "model_registry.json"  # registry of all versions

MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. Load metadata or initialize it
# ------------------------------------------------------------
def load_registry():
    if METADATA_FILE.exists():
        with open(METADATA_FILE, "r") as f:
            return json.load(f)
    return {"models": []}


def save_registry(registry):
    with open(METADATA_FILE, "w") as f:
        json.dump(registry, f, indent=4)


# ------------------------------------------------------------
# 3. Generate new version number
# ------------------------------------------------------------
def generate_version(registry):
    if not registry["models"]:
        return "v1.0"

    last_version = registry["models"][-1]["version"]
    major, minor = map(int, last_version[1:].split("."))  # drop 'v' prefix
    new_minor = minor + 1
    return f"v{major}.{new_minor}"


# ------------------------------------------------------------
# 4. Retrain on multiple datasets
# ------------------------------------------------------------
def retrain_all():
    registry = load_registry()
    new_version = generate_version(registry)

    print(f"\n🚀 Starting batch retraining — New Version: {new_version}")

    dataset_files = sorted(DATASETS_DIR.glob("*.csv"))

    if not dataset_files:
        raise Exception("❌ No split datasets found. Run split_data.py first.")

    for dataset_path in dataset_files:
        print(f"\n📌 Training on dataset: {dataset_path.name}")

        # Train model on one dataset
        model, metrics = train_model(dataset_path)

        # Create version directory for this dataset
        version_id = uuid.uuid4().hex[:8]
        version_dir = MODELS_DIR / f"{new_version}-{version_id}"
        version_dir.mkdir(exist_ok=True)

        # Save model
        model_path = version_dir / "model.pkl"
        joblib.dump(model, model_path)

        # Save metrics
        metrics_file = version_dir / "metrics.json"
        with open(metrics_file, "w") as f:
            json.dump(metrics, f, indent=4)

        # Update registry
        registry["models"].append({
            "version": new_version,
            "dataset": dataset_path.name,
            "model_path": str(model_path),
            "metrics_path": str(metrics_file),
            "timestamp": datetime.now().isoformat(),
            "uuid": version_id
        })

    save_registry(registry)

    print("\n✅ Batch retraining complete. Model registry updated.")
    print(f"📁 Saved under versions: {new_version}\n")


if __name__ == "__main__":
    retrain_all()
