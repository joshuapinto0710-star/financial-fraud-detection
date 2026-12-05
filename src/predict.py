"""Standalone prediction helpers for the saved fraud detection model."""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

Transaction: TypeAlias = dict[str, object] | pd.DataFrame
Prediction: TypeAlias = dict[str, int | str | float]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_fraud_model.joblib"


def _load_bundle() -> tuple[object, object, float, list[str], list[str]]:
    """Load and validate the model bundle required for prediction."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Saved model artifact was not found: {MODEL_PATH}")

    try:
        bundle = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(f"Could not load model artifact: {MODEL_PATH}") from exc

    if not isinstance(bundle, dict):
        raise TypeError("The saved model artifact must contain a dictionary bundle.")

    required_keys = {"model", "scaler", "threshold", "features", "scaled_features"}
    missing_keys = sorted(required_keys.difference(bundle))
    if missing_keys:
        raise ValueError(f"The saved model bundle is missing keys: {missing_keys}")

    model = bundle["model"]
    scaler = bundle["scaler"]
    threshold = bundle["threshold"]
    features = bundle["features"]
    scaled_features = bundle["scaled_features"]

    if not isinstance(features, list) or not all(isinstance(name, str) for name in features):
        raise TypeError("Bundle key 'features' must be a list of feature-name strings.")
    if len(features) != 30:
        raise ValueError(f"Expected 30 model features in the bundle; found {len(features)}.")
    if len(set(features)) != len(features):
        raise ValueError("Bundle key 'features' contains duplicate feature names.")

    if not isinstance(scaled_features, list) or not all(
        isinstance(name, str) for name in scaled_features
    ):
        raise TypeError("Bundle key 'scaled_features' must be a list of feature names.")
    if len(set(scaled_features)) != len(scaled_features):
        raise ValueError("Bundle key 'scaled_features' contains duplicate feature names.")
    if not set(scaled_features).issubset(features):
        raise ValueError("Every scaled feature must also appear in the model feature list.")

    try:
        threshold = float(threshold)
    except (TypeError, ValueError) as exc:
        raise TypeError("Bundle key 'threshold' must be a numeric value.") from exc
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Bundle key 'threshold' must be finite and between 0 and 1.")

    if getattr(model, "n_features_in_", None) != len(features):
        raise ValueError("The model feature count does not match the bundle feature list.")
    if getattr(scaler, "n_features_in_", None) != len(scaled_features):
        raise ValueError("The scaler feature count does not match scaled_features.")

    scaler_feature_names = list(getattr(scaler, "feature_names_in_", []))
    if scaler_feature_names and scaler_feature_names != scaled_features:
        raise ValueError(
            "The scaler's fitted feature order does not match bundle key 'scaled_features'."
        )

    model_classes = list(getattr(model, "classes_", []))
    if 1 not in model_classes:
        raise ValueError("The saved classifier does not expose fraud class 1.")

    return model, scaler, threshold, features, scaled_features


_MODEL, _SCALER, _THRESHOLD, _FEATURES, _SCALED_FEATURES = _load_bundle()


def _as_single_transaction(transaction: Transaction) -> pd.DataFrame:
    """Convert supported input into a validated, ordered one-row DataFrame."""
    if isinstance(transaction, pd.DataFrame):
        if len(transaction.index) != 1:
            raise ValueError(
                "A prediction DataFrame must contain exactly one transaction "
                f"(received {len(transaction.index)} rows)."
            )
        frame = transaction.copy()
    elif isinstance(transaction, dict):
        try:
            frame = pd.DataFrame([transaction])
        except (TypeError, ValueError) as exc:
            raise ValueError("Could not convert the transaction dictionary to a row.") from exc
    else:
        raise TypeError(
            "transaction must be a dictionary or a pandas DataFrame containing one row."
        )

    if frame.columns.duplicated().any():
        duplicates = list(dict.fromkeys(frame.columns[frame.columns.duplicated()].tolist()))
        raise ValueError(f"Input contains duplicate columns: {duplicates}.")

    input_columns = list(frame.columns)
    missing = [name for name in _FEATURES if name not in input_columns]
    unexpected = [name for name in input_columns if name not in _FEATURES]
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing required features: {missing}")
        if unexpected:
            details.append(f"unexpected features: {unexpected}")
        raise ValueError("Invalid transaction columns; " + "; ".join(details) + ".")

    ordered = frame.loc[:, _FEATURES].copy()

    missing_value_features = [
        name for name in _FEATURES if ordered[name].isna().any()
    ]
    if missing_value_features:
        raise ValueError(
            f"Input contains missing or NaN values in features: {missing_value_features}."
        )

    non_numeric = [
        name
        for name in _FEATURES
        if is_bool_dtype(ordered[name].dtype) or not is_numeric_dtype(ordered[name].dtype)
    ]
    if non_numeric:
        raise TypeError(f"Input values must be numeric; invalid features: {non_numeric}.")

    try:
        values = ordered.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise TypeError("Input values must be convertible to finite numeric values.") from exc

    finite_by_column = np.isfinite(values).all(axis=0)
    non_finite_features = [
        name for name, is_finite in zip(_FEATURES, finite_by_column) if not is_finite
    ]
    if non_finite_features:
        raise ValueError(
            f"Input contains infinite or non-finite values in features: {non_finite_features}."
        )

    return ordered


def predict_transaction(transaction: Transaction) -> Prediction:
    """Predict whether one transaction is fraudulent.

    Args:
        transaction: A dictionary or one-row pandas DataFrame containing all
            model features. Values must be finite numeric values in the same
            units and feature definitions used to train the saved model.

    Returns:
        A dictionary with the binary prediction, human-readable label, fraud
        probability, and artifact-stored decision threshold.

    Raises:
        TypeError: If the input type or feature values are not supported.
        ValueError: If the row count, columns, or values are invalid.
        FileNotFoundError: If the saved model artifact is unavailable.
        RuntimeError: If the saved model artifact cannot be loaded.
    """
    ordered = _as_single_transaction(transaction)

    model_input = ordered.copy()
    model_input.loc[:, _SCALED_FEATURES] = _SCALER.transform(
        model_input.loc[:, _SCALED_FEATURES]
    )

    probabilities = _MODEL.predict_proba(model_input)
    classes = list(_MODEL.classes_)
    fraud_class_index = classes.index(1)
    fraud_probability = float(probabilities[0, fraud_class_index])
    prediction = int(fraud_probability >= _THRESHOLD)

    return {
        "prediction": prediction,
        "label": "Fraud" if prediction == 1 else "Legitimate",
        "fraud_probability": fraud_probability,
        "threshold": _THRESHOLD,
    }
