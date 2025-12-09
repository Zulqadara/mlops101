"""
This script will:
Load one batch (e.g., telco_part1.csv)
Preprocess it
Split into train/validation
Train Logistic Regression
Evaluate it
Save the trained model
"""

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

from preprocessing.preprocess import preprocess_data, split_features_target


def train_model(data_path: str, model_path: str = "models/logistic_model.pkl"):
    """
    Train a churn prediction model using a single dataset batch.
    """

    # ------- 1. Load data -------
    print(f"Loading data from {data_path} ...")
    df = pd.read_csv(data_path)



    # ------- 2. Preprocess data -------
    print("Preprocessing data ...")
    df = preprocess_data(df)



    # ------- 3. Split into X (features) and y (target) -------
    X, y = split_features_target(df)



    # ------- 4. Train/Validation split -------

    """
    Train = 80%
    Validation = 20%
    stratify=y keeps churn distribution balanced
    This prevents the model from cheating by seeing data too similar to validation
    """

    print("Splitting into training and validation sets ...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )



    # ------- 5. Define the model -------
    # Logistic Regression is simple, fast, and great for churn problems

    """
    Logistic Regression is a classic binary classifier
    max_iter=1000 ensures it converges
    Model learns from the training data here
    """

    print("Training Logistic Regression model ...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)


    # ------- 6. Evaluate the model -------

    """
    y_pred = model predictions
    Compare predictions with real labels
    Show precision, recall, f1-score
    This tells us if our model is good or bad.
    """

    print("\nEvaluating model ...")
    y_pred = model.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)

    print(f"Validation Accuracy: {accuracy:.4f}")
    print(classification_report(y_val, y_pred))



    # ------- 7. Save the model -------
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, model_path)
    print(f"\nModel saved at: {model_path}")

    return model



if __name__ == "__main__":
    # Train using part1 (the first batch)
    train_model("data/telco_part1.csv")
