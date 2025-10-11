
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import joblib

def preprocess_train_data(train_df: pd.DataFrame, cont_features, cat_features):
    
    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    
    X_train_cont = scaler.fit_transform(train_df[cont_features])
    X_train_cat = encoder.fit_transform(train_df[cat_features])

    
    joblib.dump(scaler, "../models/scaler.joblib")
    joblib.dump(encoder, "../models/encoder.joblib")

    
    X_processed = np.concatenate([X_train_cont, X_train_cat], axis=1)
    return X_processed


def preprocess_inference_data(test_df: pd.DataFrame, cont_features, cat_features):
    
    scaler = joblib.load("../models/scaler.joblib")
    encoder = joblib.load("../models/encoder.joblib")

    X_test_cont = scaler.transform(test_df[cont_features])
    X_test_cat = encoder.transform(test_df[cat_features])

    X_processed = np.concatenate([X_test_cont, X_test_cat], axis=1)
    return X_processed
