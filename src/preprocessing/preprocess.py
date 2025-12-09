# Clean dataset
# Converts raw data into numerical formats

import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and transform the Telco churn dataset
    so it is ready for machine learning algorithms.
    """

    # ------- 1. Convert TotalCharges to numeric -------
    # Some rows in TotalCharges are blank, which breaks ML models.

    # Kaggle’s Telco dataset stores some TotalCharges values as empty strings → " ".
    # errors="coerce" turns invalid values into NaN.

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Replace missing values with the median
    # ML models cannot handle NaN.
    # We fill NaN with median (not mean) → more stable with skewed data.
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)



    # ------- 2. Drop customerID -------
    # It does not help the model, and keeping it hurts accuracy.
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])



    # ------- 3. Encode binary columns -------
    binary_cols = ["Partner", "Dependents", "PhoneService",
                   "PaperlessBilling", "Churn"]
    # These all contain Yes/No values. Encoded 1 = Yes, 0 = No

    le = LabelEncoder()

    for col in binary_cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))



    # ------- 4. One-hot encode multi-category columns -------
    multi_cols = [
        "gender", "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod"
    ]

    # Keep only columns that exist
    multi_cols = [c for c in multi_cols if c in df.columns]

    # Convert categories into numeric columns
    df = pd.get_dummies(df, columns=multi_cols, drop_first=True)



    # ------- 5. Return preprocessed dataframe -------
    return df



def split_features_target(df: pd.DataFrame):
    """
    Separate X (features) and y (target label)

    X → all data the model uses to make a prediction
    y → the label (0 = no churn, 1 = churn)
    """

    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    return X, y
