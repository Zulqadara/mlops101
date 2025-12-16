import joblib
import json
from pathlib import Path

# Path to model registry
METADATA_FILE = Path("models/versions/model_registry.json")


def load_model(version=None, dataset=None):
    """
    Load a model from the registry.

    Args:
        version (str): Version number (e.g., 'v1.0'). If None, loads latest.
        dataset (str): Optional dataset name to pick a specific model.

    Returns:
        model: Trained sklearn model object
        metadata: Dictionary with model info
    """

    if not METADATA_FILE.exists():
        raise FileNotFoundError("Model registry not found. Run retrain_and_version.py first.")

    with open(METADATA_FILE, "r") as f:
        registry = json.load(f)

    models = registry.get("models", [])
    if not models:
        raise Exception("No models found in registry.")

    # Filter by version if given
    if version:
        models = [m for m in models if m["version"] == version]
        if not models:
            raise Exception(f"No models found for version {version}")

    # Filter by dataset if given
    if dataset:
        models = [m for m in models if m["dataset"] == dataset]
        if not models:
            raise Exception(f"No models found for dataset {dataset}")

    # Pick the latest (last) model
    model_info = models[-1]

    model_path = Path(model_info["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = joblib.load(model_path)
    return model, model_info


# -----------------------------
# CLI usage
# -----------------------------
if __name__ == "__main__":
    import sys

    version = None
    dataset = None

    if len(sys.argv) > 1:
        version = sys.argv[1]
    if len(sys.argv) > 2:
        dataset = sys.argv[2]

    model, info = load_model(version=version, dataset=dataset)

    print("✅ Model loaded successfully!")
    print("Version:", info["version"])
    print("Dataset:", info["dataset"])
    print("UUID:", info["uuid"])
    print("Path:", info["model_path"])
