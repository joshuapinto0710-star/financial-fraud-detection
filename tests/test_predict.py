"""Unit and artifact-integration tests for transaction prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import predict


FEATURES = ["Time", *(f"V{index}" for index in range(1, 29)), "Amount"]
SCALED_FEATURES = ["Time", "Amount"]


class IdentityScaler:
    """Recording scaler stub that leaves its inputs unchanged."""

    def __init__(self) -> None:
        self.columns_seen: list[str] | None = None

    def transform(self, values: pd.DataFrame) -> np.ndarray:
        self.columns_seen = list(values.columns)
        return values.to_numpy()


class FixedProbabilityModel:
    """Small deterministic classifier stub for unit tests."""

    classes_ = np.array([0, 1])
    n_features_in_ = len(FEATURES)

    def __init__(self, fraud_probability: float = 0.75) -> None:
        self.fraud_probability = fraud_probability
        self.input_columns: list[str] | None = None

    def predict_proba(self, values: pd.DataFrame) -> np.ndarray:
        self.input_columns = list(values.columns)
        return np.array([[1.0 - self.fraud_probability, self.fraud_probability]])


@pytest.fixture
def unit_predictor(monkeypatch: pytest.MonkeyPatch) -> tuple[IdentityScaler, FixedProbabilityModel]:
    """Replace artifact-loaded objects with deterministic in-memory stubs."""
    scaler = IdentityScaler()
    model = FixedProbabilityModel()
    monkeypatch.setattr(predict, "_FEATURES", FEATURES)
    monkeypatch.setattr(predict, "_SCALED_FEATURES", SCALED_FEATURES)
    monkeypatch.setattr(predict, "_SCALER", scaler)
    monkeypatch.setattr(predict, "_MODEL", model)
    monkeypatch.setattr(predict, "_THRESHOLD", 0.70)
    return scaler, model


@pytest.fixture
def synthetic_transaction() -> dict[str, float]:
    """Return one synthetic row with all model features."""
    return {name: 0.0 for name in FEATURES} | {"Time": 3600.0, "Amount": 12.5}


def test_predict_accepts_valid_dictionary(
    unit_predictor: tuple[IdentityScaler, FixedProbabilityModel],
    synthetic_transaction: dict[str, float],
) -> None:
    scaler, model = unit_predictor

    result = predict.predict_transaction(synthetic_transaction)

    assert result == {
        "prediction": 1,
        "label": "Fraud",
        "fraud_probability": 0.75,
        "threshold": 0.70,
    }
    assert scaler.columns_seen == SCALED_FEATURES
    assert model.input_columns == FEATURES


def test_predict_accepts_valid_one_row_dataframe(
    unit_predictor: tuple[IdentityScaler, FixedProbabilityModel],
    synthetic_transaction: dict[str, float],
) -> None:
    frame = pd.DataFrame([synthetic_transaction])

    result = predict.predict_transaction(frame)

    assert result["prediction"] == 1
    assert result["label"] == "Fraud"


def test_predict_reorders_shuffled_dataframe_columns(
    unit_predictor: tuple[IdentityScaler, FixedProbabilityModel],
    synthetic_transaction: dict[str, float],
) -> None:
    _, model = unit_predictor
    frame = pd.DataFrame([synthetic_transaction]).loc[:, ::-1]

    predict.predict_transaction(frame)

    assert model.input_columns == FEATURES


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda row: row.pop("V1"), "missing required features"),
        (lambda row: row.update(Unexpected=1.0), "unexpected features"),
    ],
)
def test_predict_rejects_missing_or_unexpected_features(
    unit_predictor: tuple[IdentityScaler, FixedProbabilityModel],
    synthetic_transaction: dict[str, float],
    mutate,
    message: str,
) -> None:
    invalid = synthetic_transaction.copy()
    mutate(invalid)

    with pytest.raises(ValueError, match=message):
        predict.predict_transaction(invalid)


def test_predict_rejects_duplicate_dataframe_columns(
    unit_predictor: tuple[IdentityScaler, FixedProbabilityModel],
    synthetic_transaction: dict[str, float],
) -> None:
    frame = pd.DataFrame([synthetic_transaction])
    frame = pd.concat([frame, frame[["V1"]]], axis=1)

    with pytest.raises(ValueError, match="duplicate columns"):
        predict.predict_transaction(frame)


@pytest.mark.parametrize("invalid_value", ["not numeric", True])
def test_predict_rejects_nonnumeric_and_boolean_values(
    unit_predictor: tuple[IdentityScaler, FixedProbabilityModel],
    synthetic_transaction: dict[str, float],
    invalid_value: object,
) -> None:
    invalid = synthetic_transaction.copy()
    invalid["V1"] = invalid_value  # type: ignore[assignment]

    with pytest.raises(TypeError, match="numeric"):
        predict.predict_transaction(invalid)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_predict_rejects_nan_and_infinite_values(
    unit_predictor: tuple[IdentityScaler, FixedProbabilityModel],
    synthetic_transaction: dict[str, float],
    invalid_value: float,
) -> None:
    invalid = synthetic_transaction.copy()
    invalid["V1"] = invalid_value

    with pytest.raises(ValueError, match="missing or NaN|infinite or non-finite"):
        predict.predict_transaction(invalid)


@pytest.mark.parametrize("row_count", [0, 2])
def test_predict_rejects_empty_or_multirow_dataframe(
    unit_predictor: tuple[IdentityScaler, FixedProbabilityModel],
    synthetic_transaction: dict[str, float],
    row_count: int,
) -> None:
    frame = pd.DataFrame([synthetic_transaction] * row_count)

    with pytest.raises(ValueError, match="exactly one transaction"):
        predict.predict_transaction(frame)


def test_predict_result_structure_probability_and_threshold(
    unit_predictor: tuple[IdentityScaler, FixedProbabilityModel],
    synthetic_transaction: dict[str, float],
) -> None:
    result = predict.predict_transaction(synthetic_transaction)

    assert set(result) == {"prediction", "label", "fraud_probability", "threshold"}
    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["threshold"] == 0.70


@pytest.mark.parametrize(
    ("fraud_probability", "threshold", "expected_prediction"),
    [(0.75, 0.70, 1), (0.75, 0.80, 0)],
)
def test_predict_uses_configured_threshold(
    monkeypatch: pytest.MonkeyPatch,
    synthetic_transaction: dict[str, float],
    fraud_probability: float,
    threshold: float,
    expected_prediction: int,
) -> None:
    model = FixedProbabilityModel(fraud_probability)
    monkeypatch.setattr(predict, "_FEATURES", FEATURES)
    monkeypatch.setattr(predict, "_SCALED_FEATURES", SCALED_FEATURES)
    monkeypatch.setattr(predict, "_SCALER", IdentityScaler())
    monkeypatch.setattr(predict, "_MODEL", model)
    monkeypatch.setattr(predict, "_THRESHOLD", threshold)

    result = predict.predict_transaction(synthetic_transaction)

    assert result["threshold"] == threshold
    assert result["prediction"] == expected_prediction


def test_saved_artifact_predicts_synthetic_transaction(
    synthetic_transaction: dict[str, float],
) -> None:
    """Integration check against the existing model bundle, without retraining."""
    result = predict.predict_transaction(synthetic_transaction)

    assert set(result) == {"prediction", "label", "fraud_probability", "threshold"}
    assert result["prediction"] in (0, 1)
    assert result["label"] in {"Legitimate", "Fraud"}
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["threshold"] == predict._THRESHOLD
