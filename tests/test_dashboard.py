"""Streamlit AppTest coverage for the prediction dashboard."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import src.predict as prediction_module


APP_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


@pytest.fixture
def synthetic_transaction() -> dict[str, float]:
    """Return one synthetic transaction with all dashboard features."""
    return {"Time": 3600.0, **{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": 12.5}


def run_app() -> AppTest:
    """Run the dashboard script with Streamlit's in-process harness."""
    return AppTest.from_file(str(APP_PATH), default_timeout=60).run()


def test_dashboard_launches_and_renders_all_feature_inputs() -> None:
    app = run_app()

    assert not app.exception
    assert len(app.number_input) == 30
    assert app.title[0].value == "Credit Card Fraud Detection"


def test_synthetic_submission_displays_prediction_module_result(
    synthetic_transaction: dict[str, float],
) -> None:
    expected = prediction_module.predict_transaction(synthetic_transaction)
    app = run_app()

    app.number_input[0].set_value(synthetic_transaction["Time"])
    for index in range(1, 29):
        app.number_input(key=f"feature_V{index}").set_value(
            synthetic_transaction[f"V{index}"]
        )
    app.number_input[-1].set_value(synthetic_transaction["Amount"])
    app.button[0].click().run()

    assert not app.exception
    assert [metric.value for metric in app.metric] == [
        f"{expected['fraud_probability']:.2%}",
        f"{expected['threshold']:.2%}",
    ]
    displayed_labels = [element.value for element in app.success]
    displayed_labels += [element.value for element in app.error]
    assert any(expected["label"] in str(value) for value in displayed_labels)
    comparison = "at or above" if expected["fraud_probability"] >= expected["threshold"] else "below"
    assert any(comparison in element.value for element in app.markdown)


def test_dashboard_displays_prediction_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
    synthetic_transaction: dict[str, float],
) -> None:
    def reject_transaction(_transaction: dict[str, float]) -> dict[str, int | str | float]:
        raise ValueError("synthetic input validation probe")

    # AppTest executes the script afresh; it imports this patched helper from
    # the existing shared module without editing or importing app.py directly.
    monkeypatch.setattr(prediction_module, "predict_transaction", reject_transaction)
    app = run_app()
    app.number_input[0].set_value(synthetic_transaction["Time"])
    for index in range(1, 29):
        app.number_input(key=f"feature_V{index}").set_value(
            synthetic_transaction[f"V{index}"]
        )
    app.number_input[-1].set_value(synthetic_transaction["Amount"])
    app.button[0].click().run()

    assert not app.exception
    assert any("Prediction could not be completed" in error.value for error in app.error)
    assert any("synthetic input validation probe" in error.value for error in app.error)
