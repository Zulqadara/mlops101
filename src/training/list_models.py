import json
from pathlib import Path

# Path to your model registry
METADATA_FILE = Path("models/versions/model_registry.json")

def list_models():
    if not METADATA_FILE.exists():
        print("❌ No model registry found. Run retrain_and_version.py first.")
        return

    with open(METADATA_FILE, "r") as f:
        registry = json.load(f)

    models = registry.get("models", [])
    if not models:
        print("❌ No models found in registry.")
        return

    print(f"\n📋 List of models in registry ({len(models)} total):\n")
    for m in models:
        print(f"Version: {m['version']}")
        print(f"Dataset: {m['dataset']}")
        print(f"UUID: {m['uuid']}")
        print(f"Timestamp: {m['timestamp']}")
        print(f"Model Path: {m['model_path']}")
        print(f"Metrics Path: {m['metrics_path']}")
        print("-" * 40)


if __name__ == "__main__":
    list_models()
