# Credit Card Fraud Detection Using Machine Learning

## Project Overview

Credit Card Fraud Detection is a Machine Learning project designed to identify potentially fraudulent credit card transactions.

The project uses historical transaction data to train and evaluate multiple machine learning models. XGBoost was selected as the final model based on its fraud detection performance.

A FastAPI application is developed to provide real-time fraud predictions through a REST API.

## Business Problem

Credit card fraud is a major challenge in the financial industry. Fraudulent transactions can cause financial losses for customers and financial institutions.

The main objective of this project is to build a machine learning system that can distinguish between legitimate and fraudulent transactions, especially when fraudulent transactions represent a very small percentage of the overall dataset.

## Project Objectives

- Analyze historical credit card transaction data.
- Perform data cleaning and preprocessing.
- Handle imbalanced transaction data using SMOTE.
- Engineer meaningful transaction features.
- Train and compare multiple machine learning models.
- Evaluate models using precision, recall, F1-score and ROC-AUC.
- Select an appropriate fraud classification threshold.
- Deploy the trained model using FastAPI.
- Generate fraud predictions through a REST API.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Imbalanced-learn (SMOTE)
- Matplotlib
- Seaborn
- FastAPI
- Uvicorn
- Joblib
- Jupyter Notebook

## Dataset Description

The project uses two datasets:

- `fraudTrain.csv` – Training dataset containing historical credit card transactions.
- `fraudTest.csv` – Testing dataset used to evaluate model performance on unseen transactions.

The target variable is `is_fraud`:

- `0` – Legitimate transaction
- `1` – Fraudulent transaction


### Dataset Source and Download

The dataset used in this project is the Credit Card Transactions Fraud Detection Dataset available on Kaggle.

**Dataset Source:** [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection)

**Note:** Dataset CSV files are excluded from this GitHub repository because of their large file sizes. Download them separately before running the notebook.


### Dataset Distribution

**Training Dataset:**
- Legitimate transactions: 1,289,169
- Fraudulent transactions: 7,506

**Testing Dataset:**
- Legitimate transactions: 553,574
- Fraudulent transactions: 2,145

The dataset is highly imbalanced, with fraudulent transactions representing a very small proportion of total transactions.

## Data Preprocessing

The following preprocessing steps were performed:

- Loaded training and testing datasets using Pandas.
- Checked missing values and duplicate records.
- Converted transaction date and time into datetime format.
- Extracted useful date and time features.
- Calculated customer age using date of birth.
- Encoded categorical features.
- Applied frequency encoding to merchant, city, state and job.
- Applied one-hot encoding to transaction categories.
- Ensured consistent feature columns between training and testing datasets.

## Feature Engineering

The following features were created:

- `trans_hour`
- `trans_day`
- `trans_month`
- `trans_year`
- `trans_day_of_week`
- `is_weekend`
- `customer_age`

The final model uses 33 features for fraud prediction.


## Handling Imbalanced Data

The dataset contains significantly fewer fraudulent transactions compared to legitimate transactions.

To address this class imbalance, the Synthetic Minority Over-sampling Technique (SMOTE) was applied to the training dataset.

### SMOTE Configuration

- Sampling Strategy: 0.1
- K-Neighbors: 5
- Random State: 42

SMOTE was applied only to the training dataset to avoid data leakage. The original test dataset was kept unchanged for model evaluation.

After applying SMOTE:

- Original training samples: 1,296,675
- Resampled training samples: 1,418,085
- Number of features: 33

## Machine Learning Model Training

Multiple machine learning algorithms were explored and evaluated for credit card fraud detection.

The final model selected for deployment was XGBoost Classifier.

### XGBoost Configuration

- Number of Estimators: 100
- Maximum Depth: 6
- Learning Rate: 0.1
- Subsample: 0.8
- Column Sample by Tree: 0.8
- Random State: 42

The model was trained using the SMOTE-resampled training dataset and evaluated using the original test dataset.


## Model Evaluation

The final XGBoost model was evaluated using the original test dataset containing 555,719 transactions.

The decision threshold was set to 0.75.

### XGBoost Performance Metrics

| Evaluation Metric | Score |
|-------------------|------:|
| Accuracy          | 99.84%|
| Precision         | 82.50%|
| Recall            | 74.08%|
| F1-Score          | 78.06%|
| ROC-AUC           | 99.62%|
| Average Precision | 84.45%|

### Confusion Matrix

|                       | Predicted Legitimate | Predicted Fraud |
|----------------------:|----------------------|----------------:|
| Actual Legitimate     |        553,237       |       337       |
| Actual Fraud          |        556           |      1,589      |

### Threshold Optimization

Different classification thresholds were evaluated to understand the trade-off between precision and recall.

| Threshold | Precision | Recall | F1-Score |
|-----------|----------:|-------:|---------:|
| 0.60      | 73.95%    | 78.88% | 76.34%   |
| 0.65      | 76.22%    | 77.39% | 76.80%   |
| 0.70      | 79.64%    | 75.85% | 77.70%   |
| 0.75      | 82.50%    | 74.08% | 78.06%   |
| 0.80      | 87.31%    | 71.19% | 78.43%   |
| 0.85      | 91.95%    | 67.13% | 77.61%   |

The threshold of 0.75 was selected for the deployed model to balance fraud detection and false-positive reduction.

**Note:** The reported threshold comparison was performed on the test dataset. A separate validation dataset would be preferable for unbiased threshold selection.


### Model Evaluation Visualizations

#### 1. Confusion Matrix

![XGBoost Confusion Matrix](images/confusion_matrix.png)

#### 2. Precision, Recall and F1-Score vs Threshold

![Threshold Metrics](images/threshold_metrics.png)

#### 3. Overall Model Performance

![Model Performance](images/model_performance.png)

## FastAPI Deployment

The trained XGBoost model was deployed using FastAPI to provide real-time credit card fraud predictions through a REST API.

### Deployment Components

The following artifacts were saved for deployment:

- `xgboost_fraud_model.pkl` – Trained XGBoost model.
- `preprocessing_artifacts.pkl` – Saved preprocessing mappings and category information.
- `model_features.pkl` – Final model feature names.
- `fraud_threshold.pkl` – Classification threshold (0.75).

### API Endpoint

**Endpoint:** `/predict`

**Method:** POST

**Input:** Transaction details in JSON format.

**Output:**
- Fraud probability
- Prediction (0 or 1)
- Transaction status
- Decision threshold

### Running the API

1. Activate the Python virtual environment.

2. Install the required dependencies.

3. Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

4. Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

5. Use the `/predict` endpoint to submit transaction details and receive fraud predictions.

### API Testing Results

Two sample transactions were successfully tested through Swagger UI.

**Test Case 1:**

- Fraud Probability: 0.18%
- Prediction: 0
- Status: Legitimate Transaction
- HTTP Status: 200

**Test Case 2:**

- Fraud Probability: 94.21%
- Prediction: 1
- Status: Fraudulent Transaction
- HTTP Status: 200

Both API requests returned successful HTTP responses.


## Project Structure


```text
📦 Credit_Card_Fraud_Detection
│
├── 📁 app
│   └── 🐍 main.py
│
├── 📁 Dataset                  (download CSV files separately)
│   ├── 📊 fraudTest.csv
│   └── 📊 fraudTrain.csv
│
├── 📁 models
│   ├── 🎯 fraud_threshold.pkl
│   ├── 🧩 model_features.pkl
│   ├── ⚙️ preprocessing_artifacts.pkl
│   └── 🤖 xgboost_fraud_model.pkl
│
├── 📁 notebooks
│   ├── 📓 fraud_detection.ipynb
│   └── 📈 xgboost_cross_validation_results.csv
│
├── 🚫 .gitignore
├── 📘 README.md
└── 📋 requirements.txt
```


## Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-github-repository-url>
cd Credit_Card_Fraud_Detection
```

### 2. Create Virtual Environment

```bash
python -m venv fraud_detection.venv
```

### 3. Activate Virtual Environment

Windows PowerShell:

```powershell
.\fraud_detection.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run FastAPI Application

```bash
uvicorn app.main:app --reload
```

### 6. Access API Documentation

```text
http://127.0.0.1:8000/docs
```

## Future Improvements

- Improve fraud detection recall.
- Perform hyperparameter tuning.
- Evaluate additional machine learning algorithms.
- Implement advanced anomaly detection techniques.
- Add automated model monitoring.
- Deploy the application to a cloud platform.

## Conclusion

This project demonstrates an end-to-end machine learning workflow for credit card fraud detection, covering data preprocessing, feature engineering, handling imbalanced data, model training, evaluation, and API deployment using FastAPI.
```
