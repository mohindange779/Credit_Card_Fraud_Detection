# ==========================================
# CREDIT CARD FRAUD DETECTION API
# ==========================================

# Step 1: Import required libraries

import joblib
from pathlib import Path
from fastapi import FastAPI

# ==========================================
# Step 2: Define project paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

# ==========================================
# Step 3: Load trained model
# ==========================================

model = joblib.load(
    MODEL_DIR / "xgboost_fraud_model.pkl"
)

# ==========================================
# Step 4: Load preprocessing artifacts
# ==========================================

preprocessing = joblib.load(
    MODEL_DIR / "preprocessing_artifacts.pkl"
)

# ==========================================
# Step 5: Load model features
# ==========================================

feature_columns = joblib.load(
    MODEL_DIR / "model_features.pkl"
)

# ==========================================
# Step 6: Load fraud threshold
# ==========================================

threshold = joblib.load(
    MODEL_DIR / "fraud_threshold.pkl"
)

# ==========================================
# Step 7: Initialize FastAPI
# ==========================================

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="XGBoost-based Credit Card Fraud Detection",
    version="1.0.0"
)

# ==========================================
# Step 8: Display loaded information
# ==========================================

print("MODEL LOADED SUCCESSFULLY")
print("Model:", type(model).__name__)
print("Features:", len(feature_columns))
print("Threshold:", threshold)

print("FastAPI application initialized!")

# ==========================================
# Step 9: Define transaction input schema
# ==========================================

from pydantic import BaseModel
from datetime import datetime, date


class TransactionInput(BaseModel):

    merchant: str
    category: str
    amt: float
    gender: str

    city: str
    state: str
    zip: int

    lat: float
    long: float
    city_pop: int

    job: str

    merch_lat: float
    merch_long: float

    trans_date_trans_time: datetime
    dob: date

    # ==========================================
# Step 10: Transaction preprocessing function
# ==========================================

import pandas as pd


def preprocess_transaction(transaction: TransactionInput):

    # Extract transaction date and time
    trans_datetime = transaction.trans_date_trans_time
    dob = transaction.dob

    # Calculate customer age
    customer_age = (
        trans_datetime.year - dob.year
    )

    birthday_not_occurred = (
        (trans_datetime.month < dob.month)
        or (
            trans_datetime.month == dob.month
            and trans_datetime.day < dob.day
        )
    )

    if birthday_not_occurred:
        customer_age -= 1

    # Frequency encoding
    merchant_value = preprocessing["merchant_frequency"].get(
        transaction.merchant, 0
    )

    city_value = preprocessing["city_frequency"].get(
        transaction.city, 0
    )

    state_value = preprocessing["state_frequency"].get(
        transaction.state, 0
    )

    job_value = preprocessing["job_frequency"].get(
        transaction.job, 0
    )

    # Gender encoding
    gender_value = preprocessing["gender_mapping"].get(
        transaction.gender, 0
    )

    # Initialize all 33 features
    features = {

        "merchant": merchant_value,
        "amt": transaction.amt,
        "gender": gender_value,

        "city": city_value,
        "state": state_value,
        "zip": transaction.zip,

        "lat": transaction.lat,
        "long": transaction.long,
        "city_pop": transaction.city_pop,

        "job": job_value,

        "merch_lat": transaction.merch_lat,
        "merch_long": transaction.merch_long,

        "trans_hour": trans_datetime.hour,
        "trans_day": trans_datetime.day,
        "trans_month": trans_datetime.month,
        "trans_year": trans_datetime.year,

        "trans_day_of_week": trans_datetime.weekday(),

        "is_weekend": int(
            trans_datetime.weekday() in [5, 6]
        ),

        "customer_age": customer_age
    }

    # Category one-hot encoding
    category_column = f"category_{transaction.category}"

    for column in preprocessing["category_columns"]:

        features[column] = int(column == category_column)

    # Create DataFrame in exact model feature order
    input_df = pd.DataFrame(
        [features],
        columns=feature_columns
    )

    return input_df

# ==========================================
# Step 11: Fraud prediction API
# ==========================================

from fastapi import HTTPException


@app.post("/predict")
def predict_fraud(transaction: TransactionInput):

    try:

        # Step 1: Preprocess transaction
        input_data = preprocess_transaction(transaction)

        # Step 2: Predict fraud probability
        fraud_probability = model.predict_proba(
            input_data
        )[0][1]

        # Step 3: Apply decision threshold
        prediction = int(fraud_probability >= threshold)

        # Step 4: Return prediction result
        if prediction == 1:
            status = "Fraudulent Transaction"
        else:
            status = "Legitimate Transaction"

        return {
            "fraud_probability": round(
                float(fraud_probability), 4
            ),
            "prediction": prediction,
            "status": status,
            "threshold": threshold
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
