# train.py
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_log_error
import joblib
from preprocess import preprocess_train_data

def compute_rmsle(y_true: np.ndarray, y_pred: np.ndarray, precision: int = 2) -> float:
    """
    Compute Root Mean Squared Log Error (RMSLE) between true and predicted values.

    Parameters
    ----------
    y_true : np.ndarray
        True target values
    y_pred : np.ndarray
        Predicted target values
    precision : int, optional
        Number of decimal places to round to (default=2)

    Returns
    -------
    float
        RMSLE value rounded to the specified precision
    """
    rmsle = np.sqrt(mean_squared_log_error(y_true, y_pred))
    return round(rmsle, precision)

if __name__ == "__main__":
    # Ensure models folder exists
    MODEL_DIR = os.path.join(os.path.dirname(__file__), "../models")
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Load training data
    train_df = pd.read_csv("../data/train.csv")

    # Define features
    cont_features = ["GrLivArea", "LotArea"]
    cat_features = ["Neighborhood", "HouseStyle"]
    target = "SalePrice"

    # Split features and target
    X = train_df[cont_features + cat_features]
    y = train_df[target]
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)

    # Preprocess data
    X_train_processed = preprocess_train_data(X_train, cont_features, cat_features)
    X_valid_processed = preprocess_train_data(X_valid, cont_features, cat_features)

    # Train linear regression model
    model = LinearRegression()
    model.fit(X_train_processed, y_train)

    # Evaluate model
    y_pred = model.predict(X_valid_processed)
    rmsle = compute_rmsle(y_valid, y_pred)
    print("RMSLE on validation set:", rmsle)

    # Save trained model
    joblib.dump(model, os.path.join(MODEL_DIR, "linear_regression_model.joblib"))
    print("✅ Model saved to:", os.path.join(MODEL_DIR, "linear_regression_model.joblib"))
