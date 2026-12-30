# AI-Powered Business Intelligence using Power BI

## Project Overview

This project presents an **AI-powered Business Intelligence system** that integrates Machine Learning with Microsoft Power BI to transform traditional dashboards into intelligent decision-support tools.

The system predicts **buyer propensity** and helps businesses prioritize high-value customers using data-driven insights.

---

## Problem Statement

Organizations struggle to identify which customers are most likely to convert. Traditional dashboards only show past data and do not provide predictive insights.

This project solves that problem by:

* Predicting customer purchase probability
* Segmenting prospects into priority groups (High / Medium / Low)
* Visualizing insights using Power BI dashboards

---

## Key Features

* Machine Learning model comparison (Logistic Regression with `StandardScaler`, Random Forest, Decision Tree, Hist Gradient Boosting)
* Leakage-free feature encoding (training reference categories preserved across test & prospect splits; missing multi-category values mapped to `"Unknown"`)
* Validation of required columns, binary encodings, non-null binary target values, CV/split args, and probability thresholds
* Leakage-free Stratified K-Fold cross-validation (`--cv-folds`, default `5`) for robust model selection
* Automatic persistence of `best_model.joblib` and `run_metadata.json` for reproducible Power BI refreshes, plus standalone `--score-only` inference
* Customer segmentation (`High` ≥ 0.70, `Medium` ≥ 0.40, `Low` < 0.40)
* Feature importance extraction (with permutation importance fallback for models without native importances) and evaluation visualizations (optional `--skip-plots`)
* Reproducible CLI interface (`--train-csv`, `--prospects-csv`, `--output-dir`, `--test-size`, `--cv-folds`, `--random-state`, `--skip-plots`, `--show`, `--score-only`, `--model-bundle`, `--output-csv`)
* Automated unit & end-to-end tests with GitHub Actions CI

---

## Tech Stack

* Python 3.12 (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`)
* Power BI (DAX, Power Query, Python Visuals)
* `pytest` & `ruff` (testing, linting, CI)

---

## Dataset

* **SalesTraining.csv** – 7,819 labeled records (buyer rate: 45.65%)
* **ProspectiveBuyer.csv** – 2,059 unlabeled prospective buyer records

---

## Model Performance

Measured by running `python main.py` with the default 80/20 stratified split and 5-fold Stratified CV (`random_state=42`):

| Model | Accuracy | Precision | Recall | F1 Score | Holdout AUC | 5-Fold CV AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.6311 | 0.6075 | 0.5420 | 0.5729 | 0.6627 | 0.6660 ± 0.0151 |
| Random Forest | 0.7104 | 0.7318 | 0.5770 | 0.6453 | 0.7886 | 0.7717 ± 0.0096 |
| Decision Tree | 0.7372 | 0.7218 | 0.6905 | 0.7058 | 0.7969 | 0.7773 ± 0.0058 |
| **Hist Gradient Boosting** *(selected)* | **0.7717** | **0.7511** | **0.7479** | **0.7495** | **0.8454** | **0.8300 ± 0.0101** |

Prospect scoring summary on the 2,059 records (`outputs/scored_prospects.csv`):

* **High** (≥ 0.70): 339
* **Medium** (0.40–0.69): 794
* **Low** (< 0.40): 926

*(Note: Metrics above reflect the current leakage-free pipeline on `SalesTraining.csv`.)*

---

## Dashboard Preview

<img alt="POWER BI DASH BOARD" src="https://github.com/user-attachments/assets/0f8117cb-dfd2-455e-b964-3be06c1b3264" />

---

## Key Insights

* High-income customers show higher purchase probability
* Certain occupations and education levels have stronger conversion rates
* Automated scoring ranks prospects so sales teams can focus on high-probability leads first

---

## How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the ML pipeline:

```bash
python main.py
```

By default, all generated CSVs, model artifacts, metadata, and charts are saved to `outputs/` without blocking on interactive plot windows:

* `outputs/model_comparison.csv`
* `outputs/feature_importance.csv`
* `outputs/scored_prospects.csv`
* `outputs/best_model.joblib`
* `outputs/run_metadata.json`
* `outputs/eda_analysis.png`
* `outputs/confusion_matrices.png`
* `outputs/roc_curves.png`
* `outputs/feature_importance.png`
* `outputs/probability_distribution.png`

Optional CLI flags:

```bash
python main.py --train-csv SalesTraining.csv --prospects-csv ProspectiveBuyer.csv --output-dir outputs --test-size 0.2 --cv-folds 5 --random-state 42 --skip-plots --show
```

Standalone scoring using a saved model bundle (without retraining):

```bash
python main.py --score-only --model-bundle outputs/best_model.joblib --prospects-csv ProspectiveBuyer.csv --output-csv outputs/scored_prospects.csv
```

3. Load `outputs/scored_prospects.csv` into Power BI and refresh your dashboard visuals.

---

## Running Tests & Lint

```bash
pip install pytest ruff
python -m py_compile main.py tests/test_pipeline.py
ruff check main.py tests/test_pipeline.py
pytest -v
```

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml   # GitHub Actions syntax, lint, and test workflow
├── tests/test_pipeline.py     # Unit and end-to-end smoke tests
├── main.py                    # Modular ML training, evaluation, and scoring CLI
├── SalesTraining.csv          # Labeled training dataset
├── ProspectiveBuyer.csv       # Unlabeled prospects dataset
├── pyproject.toml             # pytest and ruff configuration
├── requirements.txt           # Runtime Python dependencies
├── .gitignore                 # Excludes caches, virtualenvs, secrets, and outputs/
└── README.md
```

---

## Business Impact

* Improves sales targeting
* Increases conversion rates
* Enables data-driven decisions
* Reduces manual effort

---

## Author

**ARJUN**
MCA Student

---

## License

This project is for academic and educational purposes.
