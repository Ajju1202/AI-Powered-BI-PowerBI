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

* Machine Learning model comparison (Logistic Regression with `StandardScaler`, Random Forest, Decision Tree)
* Leakage-free feature encoding (fitted strictly on training splits)
* Validation of required columns, binary encodings, and probability thresholds
* Automatic selection of the highest AUC-ROC model for prospect scoring
* Customer segmentation (`High` ≥ 0.70, `Medium` ≥ 0.40, `Low` < 0.40)
* Feature importance extraction and evaluation visualizations
* Reproducible CLI interface (`--train-csv`, `--prospects-csv`, `--output-dir`, `--test-size`, `--random-state`, `--show`)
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

Measured by running `python main.py` with the default 80/20 stratified split (`random_state=42`):

| Model | Accuracy | Precision | Recall | F1 Score | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.6311 | 0.6075 | 0.5420 | 0.5729 | 0.6627 |
| Random Forest | 0.7155 | 0.7339 | 0.5910 | 0.6548 | 0.7887 |
| **Decision Tree** *(selected)* | **0.7372** | **0.7218** | **0.6905** | **0.7058** | **0.7969** |

Prospect scoring summary on the 2,059 records (`outputs/scored_prospects.csv`):

* **High** (≥ 0.70): 482
* **Medium** (0.40–0.69): 608
* **Low** (< 0.40): 969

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

By default, all generated CSVs and charts are saved to `outputs/` without blocking on interactive plot windows:

* `outputs/model_comparison.csv`
* `outputs/feature_importance.csv`
* `outputs/scored_prospects.csv`
* `outputs/eda_analysis.png`
* `outputs/confusion_matrices.png`
* `outputs/roc_curves.png`
* `outputs/feature_importance.png`
* `outputs/probability_distribution.png`

Optional CLI flags:

```bash
python main.py --train-csv SalesTraining.csv --prospects-csv ProspectiveBuyer.csv --output-dir outputs --test-size 0.2 --random-state 42 --show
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
