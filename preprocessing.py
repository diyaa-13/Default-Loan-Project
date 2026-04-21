"""
preprocessing.py
----------------
Handles all data loading, cleaning, imputation, scaling, and SMOTE balancing.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

TARGET = "SeriousDlqin2yrs"
FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

def load_data(path="cs-training.csv"):
    df = pd.read_csv(path, index_col=0)
    df.columns = df.columns.str.strip()
    return df

def clean_data(df):
    df = df.copy()
    df = df[df["age"] > 0]
    df["DebtRatio"] = df["DebtRatio"].clip(upper=1e4)
    df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=1)
    df["MonthlyIncome"] = df["MonthlyIncome"].clip(upper=50000)
    return df

def impute_features(df):
    df = df.copy()
    for col in ["MonthlyIncome", "NumberOfDependents"]:
        df[col] = df[col].fillna(df[col].median())
    return df

def get_age_group(age_series):
    return pd.cut(age_series, bins=[0,30,55,120], labels=["young","middle","senior"])

def preprocess(df, test_size=0.2, random_state=42, apply_smote=True):
    df = clean_data(df)
    df = impute_features(df)
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    age_test = X_test["age"].reset_index(drop=True)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    if apply_smote:
        sm = SMOTE(random_state=random_state)
        X_train_sc, y_train = sm.fit_resample(X_train_sc, y_train)
    return X_train_sc, X_test_sc, y_train, y_test.reset_index(drop=True), scaler, FEATURES, age_test
