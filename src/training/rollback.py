import json
from pathlib import Path
import shutil

# Registry and models path
METADATA_FILE = Path("models/versions/model_registry.json")
PRODUCTION_DIR = Path("models/production")

PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)


def rollback(version=None, dataset=None):
    """
    Rollback/Promote a previous model version to production.

    Args:
        version (str): Version number to promote (e.g., "v1.0"). If None, uses latest.
        dataset (str): Dataset name to filter by.
    """
    if not METADATA_FILE.exists():
        raise FileNotFoundError("Model registry not found. Run retrain_and_version.py first.")

    with open(METADATA_FILE, "r") as f:
        registry = json.load(f)

    models = registry.get("models", [])
    if not models:
        raise Exception("No models found in registry.")

    # Filter by version and dataset
    if version:
        models = [m for m in models if m["version"] == version]
        if not models:
            raise Exception(f"No models found for version {version}")
    if dataset:
        models = [m for m in models if m["dataset"] == dataset]
        if not models:
            raise Exception(f"No models found for dataset {dataset}")

    # Pick latest matching entry
    model_info = models[-1]

    model_path = Path(model_info["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Clear previous production model
    for file in PRODUCTION_DIR.glob("*"):
        file.unlink()

    # Copy selected model to production directory
    shutil.copy(model_path, PRODUCTION_DIR / "model.pkl")

    print(f"✅ Rolled back/promoted model {model_info['version']} from dataset {model_info['dataset']} to production.")


# -----------------------------
# CLI usage
# -----------------------------
if __name__ == "__main__":
    import sys

    version = sys.argv[1] if len(sys.argv) > 1 else None
    dataset = sys.argv[2] if len(sys.argv) > 2 else None

    rollback(version=version, dataset=dataset)
