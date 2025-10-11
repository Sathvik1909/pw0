import pandas as pd
import joblib
from preprocess import preprocess_inference_data

if __name__ == "__main__":
    test_df = pd.read_csv("../data/test.csv")

    cont_features = ["GrLivArea", "LotArea"]
    cat_features = ["Neighborhood", "HouseStyle"]

    X_test_processed = preprocess_inference_data(test_df, cont_features, cat_features)

    model = joblib.load("../models/linear_regression_model.joblib")

    predictions = model.predict(X_test_processed)
    test_df["Predicted_SalePrice"] = predictions

    test_df.to_csv("../data/predictions.csv", index=False)
    print("Predictions saved to ../data/predictions.csv")
