"""Streamlit interface for the saved Credit Card Fraud Detection model."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_root_string = str(PROJECT_ROOT)
if project_root_string not in sys.path:
    sys.path.insert(0, project_root_string)

try:
    from src.predict import predict_transaction

    _PREDICTION_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # Show a useful page message if the artifact cannot load.
    predict_transaction = None
    _PREDICTION_IMPORT_ERROR = exc


def _build_transaction_form() -> dict[str, float] | None:
    """Render the feature inputs and return values only after submission."""
    transaction: dict[str, float] = {}
    with st.form("transaction_input_form"):
        st.subheader("Transaction features")
        st.caption(
            "The initial zero values are synthetic placeholders. Enter values "
            "with the same definitions and units used by the model."
        )
        transaction["Time"] = st.number_input(
            "Time", value=0.0, step=1.0, help="Seconds elapsed between this transaction and the first transaction in the dataset."
        )

        with st.expander("PCA features (V1–V28)", expanded=False):
            st.markdown(
                "V1-V28 are PCA-transformed features from the source dataset. "
                "They are not the original transaction fields."
            )
            feature_columns = st.columns(2)
            for index in range(1, 29):
                feature_name = f"V{index}"
                with feature_columns[(index - 1) % 2]:
                    transaction[feature_name] = st.number_input(
                        feature_name,
                        value=0.0,
                        step=0.1,
                        format="%.6f",
                        key=f"feature_{feature_name}",
                    )

        transaction["Amount"] = st.number_input(
            "Amount", value=0.0, min_value=0.0, step=1.0,
            help="Transaction amount in the source dataset's units.",
        )
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

    return transaction if submitted else None


def main() -> None:
    """Render the dashboard and handle one submitted synthetic or user input row."""
    st.set_page_config(
        page_title="Credit Card Fraud Detection",
        page_icon="💳",
        layout="wide",
    )

    st.title("Credit Card Fraud Detection")
    st.markdown(
        "Enter one transaction's 30 model features to estimate its fraud "
        "probability using the project's saved XGBoost model. This dashboard "
        "does not train or update the model."
    )
    st.info(
        "V1-V28 are PCA-transformed features, not human-readable transaction "
        "attributes. Use values that follow the source dataset's feature "
        "definitions. The form's initial zero values are synthetic placeholders, "
        "not real customer data."
    )

    if _PREDICTION_IMPORT_ERROR is not None:
        st.error(
            "The saved prediction module could not be loaded. Check that the "
            "model artifact and its dependencies are available. "
            f"Details: {_PREDICTION_IMPORT_ERROR}"
        )
        return

    transaction = _build_transaction_form()
    if transaction is None:
        return

    try:
        assert predict_transaction is not None
        result = predict_transaction(transaction)
    except (TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        st.error(f"Prediction could not be completed: {exc}")
        return
    except Exception as exc:
        st.error(f"An unexpected prediction error occurred: {exc}")
        return

    st.subheader("Prediction result")
    if result["prediction"] == 1:
        st.error(f"**{result['label']}**")
    else:
        st.success(f"**{result['label']}**")

    probability = float(result["fraud_probability"])
    threshold = float(result["threshold"])
    probability_column, threshold_column = st.columns(2)
    probability_column.metric("Fraud probability", f"{probability:.2%}")
    threshold_column.metric("Saved classification threshold", f"{threshold:.2%}")

    if probability >= threshold:
        st.write(
            f"The fraud probability is at or above the saved threshold "
            f"({threshold:.2%})."
        )
    else:
        st.write(
            f"The fraud probability is below the saved threshold ({threshold:.2%})."
        )


if __name__ == "__main__":
    main()
