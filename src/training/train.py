import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import warnings

from src.preprocessing.preprocess import preprocess_data, split_features_target

warnings.filterwarnings("ignore")


def train_model(dataset_path, model_type="logreg", test_size=0.2, random_state=42):
    """
    Train a model on the provided dataset.

    Args:
        dataset_path (str): path to CSV dataset
        model_type (str): "logreg" or "rf"
        test_size (float): fraction of data to use as validation
        random_state (int): seed for reproducibility

    Returns:
        model: trained model object
        metrics: dictionary of validation metrics
    """

    # 1. Load dataset
    df = pd.read_csv(dataset_path)
    print(f"Loaded {len(df)} rows from {dataset_path}")

    # 2. Preprocess
    df_proc = preprocess_data(df)

    # 3. Split into features and target
    X, y = split_features_target(df_proc)

    # 4. Train/Validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 5. Initialize model
    if model_type == "logreg":
        model = LogisticRegression(max_iter=500, random_state=random_state)
        print("Training Logistic Regression...")
    elif model_type == "rf":
        model = RandomForestClassifier(n_estimators=150, random_state=random_state)
        print("Training Random Forest...")
    else:
        raise ValueError("model_type must be 'logreg' or 'rf'")

    # 6. Fit model
    model.fit(X_train, y_train)

    # 7. Evaluate
    y_pred = model.predict(X_val)
    acc = float(accuracy_score(y_val, y_pred))
    class_report = classification_report(y_val, y_pred, output_dict=True)

    metrics = {
        "validation_accuracy": acc,
        "classification_report": class_report
    }

    print(f"Validation Accuracy: {acc:.4f}")

    return model, metrics


# -----------------------------
# CLI mode
# -----------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python train.py <dataset_path.csv> [logreg|rf]")
        sys.exit(1)

    dataset_path = sys.argv[1]
    model_type = sys.argv[2] if len(sys.argv) > 2 else "logreg"

    model, metrics = train_model(dataset_path, model_type=model_type)
    print("✅ Training complete. Metrics:")
    print(metrics)
