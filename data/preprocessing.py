"""
Data Preprocessing Module
=========================
Handles missing-value imputation, normalization, and feature scaling.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from config import RANDOM_SEED


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values:
    1. Forward-fill (propagate last valid observation)
    2. Backward-fill (for leading NaNs)
    3. Remaining NaNs filled with column median
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].ffill()
    df[numeric_cols] = df[numeric_cols].bfill()
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    return df


def normalize_features(X: np.ndarray) -> tuple:
    """
    Apply StandardScaler (zero mean, unit variance) normalization.

    Returns:
        (X_normalized, scaler)
    """
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X)
    return X_norm, scaler


def scale_to_quantum_range(X: np.ndarray) -> tuple:
    """
    Scale features to [0, π] for quantum circuit encoding.

    Returns:
        (X_scaled, scaler)
    """
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def full_preprocessing_pipeline(X: np.ndarray) -> tuple:
    """
    Complete preprocessing: normalize → scale to [0, π].

    Returns:
        (X_processed, standard_scaler, minmax_scaler)
    """
    X_norm, std_scaler = normalize_features(X)
    X_scaled, mm_scaler = scale_to_quantum_range(X_norm)
    return X_scaled, std_scaler, mm_scaler
