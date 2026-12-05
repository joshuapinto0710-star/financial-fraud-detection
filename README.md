# Credit Card Fraud Detection

An educational machine-learning project for exploring highly imbalanced credit-card transaction data, evaluating an XGBoost fraud classifier with nested stratified cross-validation, and serving predictions through a Python module, FastAPI, and Streamlit.

> **Evaluation caveat:** The dataset has already been explored during this project. The nested cross-validation results below are internal estimates on that explored dataset, not an independent external test result. The dataset represents a short historical period, so performance on future transactions has not been established. This project is not a production-ready fraud detection system.

## 1. Project overview and objectives

The project studies binary classification of transactions using `Class` as the target (`1` = fraud, `0` = legitimate). Its objectives are to:

- Explore the dataset and its severe class imbalance.
- Evaluate a fixed XGBoost workflow using nested stratified cross-validation and validation-only threshold selection.
- Save a deployable model bundle with its scaler, feature order, and classification threshold.
- Demonstrate single-transaction inference through a Python module, an HTTP API, and an interactive dashboard.

## Project Screenshots

### Model Evaluation
![Model Evaluation](screenshots/model-evaluation.png)

### API Documentation
![API Documentation](screenshots/api-docs.png)

### Streamlit Dashboard
![Dashboard](screenshots/dashboard.png)

## 2. Key features

- Notebook-based data exploration and nested cross-validation.
- Fold-specific threshold selection using inner out-of-fold predictions.
- Scaling of `Time` and `Amount` fitted only on each corresponding model-training partition.
- Reusable prediction function in `src/predict.py` with input validation.
- FastAPI endpoints for root information, health status, and prediction.
- Streamlit form for entering all 30 model features.
- Automated tests for the predictor, API, and dashboard.

## 3. Dataset description

The dataset contains **284,807 transactions**, of which **492 are fraud cases**. It has 30 input features and the `Class` target:

- `Time`: elapsed time value from the source dataset.
- `V1`–`V28`: PCA-transformed features; they are not the original human-readable transaction attributes.
- `Amount`: transaction amount in the source dataset's units.
- `Class`: target label, with 1 for fraud and 0 for legitimate transactions.

This is a severely imbalanced dataset covering a short historical period. It is not evidence of performance on current or future transactions.

### Dataset download and setup

The project files do **not** document the dataset's exact source URL, complete provenance, license, or redistribution permissions. Verify those details with the original provider before obtaining, using, or redistributing the data; this README intentionally does not guess a download URL or license.

After obtaining the dataset from a source whose terms you have checked, place it at:

```text
data/raw/creditcard.csv
```

The raw CSV is excluded by `.gitignore` and should not be committed or included in GitHub instructions. The notebook expects this exact filename and location.

## 4. Project structure

```text
financial-fraud-detection/
├── api/
│   ├── __init__.py
│   └── main.py
├── dashboard/
│   └── app.py
├── data/
│   └── raw/
│       └── creditcard.csv            # local data; gitignored
├── models/
│   ├── feature_importance.csv
│   └── xgboost_fraud_model.joblib
├── notebooks/
│   └── 01_data_understanding.ipynb
├── src/
│   ├── __init__.py
│   └── predict.py
├── tests/
│   ├── test_api.py
│   ├── test_dashboard.py
│   └── test_predict.py
├── .gitignore
├── README.md
├── requirements.txt
└── requirements-dev.txt
```

Local virtual environments such as `.venv/` and `.venv_repro_check/` are ignored. Model artifacts are not excluded by `.gitignore`; whether to distribute them should be considered separately from the raw dataset's rights.

## 5. Environment setup (Windows PowerShell)

The project environment used Python **3.14.3**. Open PowerShell in the project root and run:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The runtime requirements are pinned as follows:

| Package | Version |
| --- | ---: |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| scikit-learn | 1.9.1 |
| xgboost | 3.4.1 |
| joblib | 1.6.0 |
| jupyter | 1.1.1 |
| ipykernel | 7.4.0 |
| fastapi | 0.165.1 |
| uvicorn[standard] | 0.55.0 |
| streamlit | 1.68.0 |

To install the test-only development dependency, use:

```powershell
python -m pip install -r requirements-dev.txt
```

That file pins `pytest==9.2.0`.

## 6. Run the notebook

Ensure `data/raw/creditcard.csv` is in place, activate the environment, and launch Jupyter from the project root:

```powershell
jupyter notebook notebooks/01_data_understanding.ipynb
```

The notebook searches the current directory and its parent directories for the project root, so it can also be launched from the `notebooks` folder. Run cells from top to bottom. The nested evaluation and final deployment training fit multiple XGBoost models and can take substantial time. The final cells **overwrite** `models/xgboost_fraud_model.joblib` and `models/feature_importance.csv` when run.

## 7. Model methodology and nested cross-validation

The notebook uses a fixed `XGBClassifier` configuration:

- `n_estimators=300`
- `max_depth=5`
- `learning_rate=0.05`
- `eval_metric="aucpr"`
- `random_state=42`, `n_jobs=-1`
- `scale_pos_weight` calculated separately using only the labels of each individual model-fit partition

Evaluation uses a 5-fold outer `StratifiedKFold` with shuffling and `random_state=42`. Within each outer training fold, a 4-fold stratified inner cross-validation generates out-of-fold fraud probabilities. A threshold is selected from the fixed grid `0.01` through `0.99` in steps of `0.01`, maximizing fraud-class F1; ties select the highest threshold. The scaler is fitted inside each corresponding training fold and only transforms `Time` and `Amount`.

After the threshold is chosen, a fresh scaler and model are fitted on the full outer training fold. The outer test fold is evaluated only after both are fixed. Fold-average metrics and pooled confusion-matrix metrics are reported separately.

This procedure does **not** create an independent external test estimate: the dataset has already been explored. The notebook then performs a separate deployment-model step: it selects a threshold from 5-fold out-of-fold predictions across all available rows (currently `0.95`) and fits the final scaler and XGBoost model on all rows. That full-data fit is not an evaluation result.

## 8. Evaluation results

The following are the saved **outer-fold mean and sample standard deviation** outputs in the notebook, not scores from an untouched external dataset:

| Metric | Mean | Standard deviation |
| --- | ---: | ---: |
| Fraud precision | 0.9274 | 0.0404 |
| Fraud recall | 0.8008 | 0.0263 |
| Fraud F1-score | 0.8595 | 0.0323 |
| ROC-AUC | 0.9795 | 0.0107 |
| Average Precision (AP) | 0.8433 | 0.0278 |

Summing the five outer-fold confusion matrices gives:

| Actual class | Predicted legitimate | Predicted fraud |
| --- | ---: | ---: |
| Legitimate (TN / FP) | 284,284 | 31 |
| Fraud (FN / TP) | 98 | 394 |

From these pooled counts, precision is **0.9271**, recall is **0.8008**, and F1 is **0.8593**. These pooled values differ slightly from the unweighted means across folds. The notebook also contains fold-level metrics, confusion matrices, and pooled outer out-of-fold visualizations.

## 9. FastAPI service

From the project root, with the environment activated:

```powershell
uvicorn api.main:app --reload
```

The local service defaults to `http://127.0.0.1:8000`:

- Welcome endpoint: `http://127.0.0.1:8000/`
- Model availability: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

`POST /predict` accepts a JSON object containing all 30 features (`Time`, `V1`–`V28`, and `Amount`). It returns a prediction label, fraud probability, and the threshold stored in the saved model bundle. The API should be run locally for development; this project does not provide production deployment or security hardening.

## 10. Streamlit dashboard

From the project root, with the environment activated:

```powershell
streamlit run dashboard/app.py
```

The dashboard provides numeric inputs for all 30 features and places `V1`–`V28` in an expandable section. Its initial zero values are **synthetic placeholders, not real transaction data**. The PCA features are not human-readable fields; predictions are meaningful only when supplied values follow the dataset's feature definitions and units. The dashboard is a demonstration interface, not a production decision system.

## 11. Automated tests

Install the development dependency if it is not already installed, then run from the project root:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -ra
```

The tests cover predictor input validation and threshold use, API responses and error handling, and Streamlit form behavior. Unit tests use deterministic in-memory model/scaler stubs; integration checks use synthetic inputs and the existing saved artifact. They do not retrain the model or use real customer data.

## 12. Model artifacts and regeneration

- `models/xgboost_fraud_model.joblib` stores the trained XGBoost model, fitted scaler, deployment threshold, feature order, and scaled feature names.
- `models/feature_importance.csv` stores feature-importance values generated by the notebook.

To regenerate these artifacts, obtain the dataset under verified terms, place it at `data/raw/creditcard.csv`, install the runtime dependencies, and run the notebook from top to bottom. Its final cells fit the deployment model and overwrite both artifact files. No independent external test set is available in this project.

`joblib` uses Python object serialization. Load model bundles only from trusted sources; loading an untrusted artifact can execute arbitrary code.

## 13. Limitations and responsible use

- The dataset contains only 492 fraud examples among 284,807 transactions and covers a short historical period. Future-period generalization is not established.
- The data has already been explored. Nested cross-validation reduces within-procedure leakage but does not turn these results into an independent external test estimate.
- The dataset is highly imbalanced. Threshold choice affects the trade-off between missed fraud and false alerts; the reported threshold is not a universal operating point.
- `V1`–`V28` are PCA-transformed and do not provide interpretable original transaction attributes.
- Dataset provenance, license, and redistribution terms are not documented in the project and must be verified with the data provider.
- This project has no documented production monitoring, security, privacy, fairness, or regulatory validation process. Do not use its outputs as the sole basis for financial, customer, or fraud decisions.

The model and dashboard are educational demonstrations, not financial advice or a production-ready fraud prevention service. The project does not currently document a license for the code or artifacts; clarify licensing before redistribution.
