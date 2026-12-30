"""AI-Powered Business Intelligence: Buyer Propensity Model.

Trains and compares classification models on labeled sales history,
generates evaluation visuals and feature importance rankings, and scores
prospective buyers into actionable priority tiers for Power BI dashboards.

Author: ARJUN
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

LOGGER = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TRAIN_CSV = BASE_DIR / "SalesTraining.csv"
DEFAULT_PROSPECTS_CSV = BASE_DIR / "ProspectiveBuyer.csv"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"

EDUCATION_MAPPING: dict[str, str] = {
    "Partial Hi": "Partial High School",
    "Partial High School": "Partial High School",
    "High Schoo": "High School",
    "High School": "High School",
    "Graduate D": "Graduate Degree",
    "Graduate Degree": "Graduate Degree",
    "Partial Co": "Partial College",
    "Partial College": "Partial College",
    "Bachelors": "Bachelors",
}

BINARY_MAPPINGS: dict[str, dict[str, int]] = {
    "MaritalStatus": {"M": 1, "S": 0},
    "Gender": {"M": 1, "F": 0},
}

COMMON_FEATURES: list[str] = [
    "Age",
    "MaritalStatus",
    "Gender",
    "YearlyIncome",
    "TotalChildren",
    "NumberChildrenAtHome",
    "Education",
    "Occupation",
    "HouseOwnerFlag",
    "NumberCarsOwned",
    "StateProvinceCode",
    "PostalCode",
]

MULTI_CAT_COLS: list[str] = [
    "Education",
    "Occupation",
    "StateProvinceCode",
    "PostalCode",
]

PROSPECT_OUTPUT_COLUMNS: list[str] = [
    "ProspectiveBuyerKey",
    "ProspectAlternateKey",
    "FirstName",
    "LastName",
    "Age",
    "Gender",
    "MaritalStatus",
    "YearlyIncome",
    "Education",
    "Occupation",
    "HouseOwnerFlag",
    "NumberCarsOwned",
    "City",
    "StateProvinceCode",
    "PostalCode",
]

TARGET_COL = "Buyer"
HIGH_PRIORITY_THRESHOLD = 0.70
MEDIUM_PRIORITY_THRESHOLD = 0.40


def _get_pyplot(no_show: bool):
    """Import and return pyplot, forcing a non-interactive backend when needed."""
    if no_show and matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def validate_required_columns(df: pd.DataFrame, required: list[str], dataset_name: str) -> None:
    """Raise a ValueError if any required column is missing from a DataFrame."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {missing}")


def normalize_education(series: pd.Series) -> pd.Series:
    """Normalize truncated Education labels from prospective buyer exports."""
    return series.map(lambda value: EDUCATION_MAPPING.get(value, value))


def load_datasets(train_path: Path, prospects_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate the labeled sales and unlabeled prospect CSV datasets."""
    if not train_path.is_file():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")
    if not prospects_path.is_file():
        raise FileNotFoundError(f"Prospects dataset not found: {prospects_path}")

    df_sales = pd.read_csv(train_path)
    df_prospects = pd.read_csv(prospects_path)

    validate_required_columns(df_sales, [*COMMON_FEATURES, TARGET_COL], "SalesTraining")
    validate_required_columns(
        df_prospects,
        list(dict.fromkeys([*COMMON_FEATURES, *PROSPECT_OUTPUT_COLUMNS])),
        "ProspectiveBuyer",
    )

    if df_sales.empty:
        raise ValueError("SalesTraining dataset is empty.")
    if df_prospects.empty:
        raise ValueError("ProspectiveBuyer dataset is empty.")

    if df_sales[TARGET_COL].isna().any():
        raise ValueError(f"SalesTraining.{TARGET_COL} contains missing values.")

    target_values = set(df_sales[TARGET_COL].unique().tolist())
    if target_values != {0, 1}:
        raise ValueError(f"Expected binary Buyer target {{0, 1}}, got {sorted(target_values)}")

    df_sales = df_sales.copy()
    df_prospects = df_prospects.copy()
    df_prospects["Education"] = normalize_education(df_prospects["Education"])

    LOGGER.info("Loaded training dataset: %d rows, %d cols", *df_sales.shape)
    LOGGER.info("Loaded prospects dataset: %d rows, %d cols", *df_prospects.shape)
    return df_sales, df_prospects


def _apply_binary_mappings(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Map binary categorical columns to 0/1 integers with validation."""
    encoded = df.copy()
    for col, mapping in BINARY_MAPPINGS.items():
        mapped = encoded[col].map(mapping)
        if mapped.isna().any():
            unexpected = sorted(encoded.loc[mapped.isna(), col].dropna().unique().tolist())
            raise ValueError(
                f"Unexpected or missing values in {dataset_name}.{col}: {unexpected}"
            )
        encoded[col] = mapped.astype(int)
    for col in MULTI_CAT_COLS:
        encoded[col] = encoded[col].fillna("Unknown").astype(str)
    return encoded


def encode_prospects_for_columns(
    X_prospect_raw: pd.DataFrame,
    feature_columns: list[str],
    dataset_name: str = "prospect",
) -> pd.DataFrame:
    """Encode prospect rows to match a fixed training feature-column schema."""
    prospect_bin = _apply_binary_mappings(X_prospect_raw[COMMON_FEATURES], dataset_name)
    return pd.get_dummies(
        prospect_bin, columns=MULTI_CAT_COLS, drop_first=False
    ).reindex(columns=feature_columns, fill_value=0)


def encode_features(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    X_prospect_raw: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Encode features strictly from training reference categories to prevent leakage.

    Uses drop_first=True only on the training split so test/prospect splits keep
    the exact same baseline reference category even when unseen earlier categories
    appear or the training baseline category is absent.
    """
    train_bin = _apply_binary_mappings(X_train_raw[COMMON_FEATURES], "train")
    X_train = pd.get_dummies(train_bin, columns=MULTI_CAT_COLS, drop_first=True)
    feature_columns = X_train.columns.tolist()

    X_test = encode_prospects_for_columns(X_test_raw, feature_columns, dataset_name="test")
    if X_prospect_raw is None:
        X_prospect = pd.DataFrame(columns=feature_columns)
    else:
        X_prospect = encode_prospects_for_columns(
            X_prospect_raw, feature_columns, dataset_name="prospect"
        )

    return X_train, X_test, X_prospect


def assign_priority_tier(probability: float) -> str:
    """Map a purchase probability in [0, 1] to a sales priority tier."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"Probability must be between 0.0 and 1.0, got {probability}")
    if probability >= HIGH_PRIORITY_THRESHOLD:
        return "High"
    if probability >= MEDIUM_PRIORITY_THRESHOLD:
        return "Medium"
    return "Low"


def build_models(random_state: int = 42) -> dict[str, Any]:
    """Create the candidate classification models for comparison."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=random_state, C=1.0),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_split=10,
            random_state=random_state,
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=6,
            random_state=random_state,
        ),
    }


def run_cross_validation(
    X_raw: pd.DataFrame,
    y_all: pd.Series,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict[str, tuple[float, float]]:
    """Compute leakage-free Stratified K-Fold AUC-ROC mean and std for each model."""
    if cv_folds < 2:
        raise ValueError(f"cv_folds must be >= 2, got {cv_folds}")

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    fold_aucs: dict[str, list[float]] = {name: [] for name in build_models(random_state)}

    for train_idx, val_idx in skf.split(X_raw, y_all):
        X_tr_raw = X_raw.iloc[train_idx]
        X_va_raw = X_raw.iloc[val_idx]
        y_tr = y_all.iloc[train_idx]
        y_va = y_all.iloc[val_idx]

        X_tr, X_va, _ = encode_features(X_tr_raw, X_va_raw, None)
        fold_models = build_models(random_state=random_state)
        for name, model in fold_models.items():
            model.fit(X_tr, y_tr)
            y_prob = model.predict_proba(X_va)[:, 1]
            fold_aucs[name].append(float(roc_auc_score(y_va, y_prob)))

    return {
        name: (float(np.mean(scores)), float(np.std(scores)))
        for name, scores in fold_aucs.items()
    }


def train_and_evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]], str]:
    """Train candidate models, compute evaluation metrics, and select the best by AUC-ROC."""
    models = build_models(random_state=random_state)
    results: list[dict[str, Any]] = []
    predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for name, model in models.items():
        LOGGER.info("Training %s...", name)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        predictions[name] = (y_pred, y_prob)

        results.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1_Score": f1_score(y_test, y_pred, zero_division=0),
                "AUC_ROC": roc_auc_score(y_test, y_prob),
            }
        )
        LOGGER.info(
            "\n%s classification report:\n%s",
            name,
            classification_report(
                y_test, y_pred, target_names=["Non-Buyer", "Buyer"], zero_division=0
            ),
        )

    comparison_df = pd.DataFrame(results)
    best_idx = comparison_df["AUC_ROC"].idxmax()
    best_model_name = str(comparison_df.loc[best_idx, "Model"])
    return comparison_df, models, predictions, best_model_name


def extract_feature_importance(
    model: Any,
    feature_names: list[str],
    X_eval: pd.DataFrame | None = None,
    y_eval: pd.Series | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Extract ranked feature importance from tree, linear, or permutation-evaluated models."""
    estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        importances = np.abs(np.asarray(estimator.coef_[0], dtype=float))
    elif X_eval is not None and y_eval is not None:
        perm = permutation_importance(
            model,
            X_eval,
            y_eval,
            scoring="roc_auc",
            n_repeats=5,
            random_state=random_state,
            n_jobs=-1,
        )
        importances = np.maximum(np.asarray(perm.importances_mean, dtype=float), 0.0)
    else:
        raise ValueError(f"Unsupported model type for feature importance: {type(model).__name__}")

    feature_imp_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    feature_imp_df["Rank"] = np.arange(1, len(feature_imp_df) + 1)
    return feature_imp_df


def score_prospects(
    df_prospects: pd.DataFrame,
    X_prospect: pd.DataFrame,
    model: Any,
) -> pd.DataFrame:
    """Score prospective buyers and sort them descending by purchase probability."""
    probabilities = model.predict_proba(X_prospect)[:, 1]
    predictions = model.predict(X_prospect)

    scored = df_prospects[PROSPECT_OUTPUT_COLUMNS].copy()
    scored["BuyProbability"] = probabilities.round(4)
    scored["PredictedBuyer"] = predictions
    scored["PriorityTier"] = [assign_priority_tier(float(p)) for p in probabilities]
    scored["ProbabilityPct"] = (probabilities * 100).round(1)
    return scored.sort_values("BuyProbability", ascending=False).reset_index(drop=True)


def score_from_bundle(
    model_bundle_path: Path,
    prospects_path: Path,
    output_csv: Path,
) -> pd.DataFrame:
    """Score a prospective buyers CSV using a previously saved best_model.joblib bundle."""
    if not model_bundle_path.is_file():
        raise FileNotFoundError(f"Model bundle not found: {model_bundle_path}")
    if not prospects_path.is_file():
        raise FileNotFoundError(f"Prospects dataset not found: {prospects_path}")

    bundle = joblib.load(model_bundle_path)
    required_keys = {"model", "feature_columns"}
    if not required_keys.issubset(bundle):
        raise ValueError(f"Model bundle missing required keys: {sorted(required_keys)}")

    df_prospects = pd.read_csv(prospects_path)
    validate_required_columns(
        df_prospects,
        list(dict.fromkeys([*COMMON_FEATURES, *PROSPECT_OUTPUT_COLUMNS])),
        "ProspectiveBuyer",
    )
    if df_prospects.empty:
        raise ValueError("ProspectiveBuyer dataset is empty.")

    df_prospects = df_prospects.copy()
    df_prospects["Education"] = normalize_education(df_prospects["Education"])
    X_prospect = encode_prospects_for_columns(df_prospects, bundle["feature_columns"])
    scored = score_prospects(df_prospects, X_prospect, bundle["model"])

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_csv, index=False)
    LOGGER.info("Scored %d prospects from %s -> %s", len(scored), model_bundle_path, output_csv)
    return scored


def generate_eda_plots(df_sales: pd.DataFrame, output_dir: Path, no_show: bool) -> Path:
    """Generate and save exploratory data analysis charts."""
    plt = _get_pyplot(no_show)
    overall_rate = float(df_sales[TARGET_COL].mean() * 100)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(
        "Exploratory Data Analysis: Customer Purchase Behavior",
        fontsize=16,
        fontweight="bold",
    )

    buyer_counts = df_sales[TARGET_COL].value_counts().reindex([0, 1], fill_value=0)
    axes[0, 0].bar(
        ["Non-Buyer (0)", "Buyer (1)"],
        buyer_counts.values,
        color=["#e74c3c", "#2ecc71"],
        edgecolor="black",
        linewidth=0.5,
    )
    axes[0, 0].set_title("Buyer Distribution", fontweight="bold")
    axes[0, 0].set_ylabel("Count")
    total = max(len(df_sales), 1)
    for i, val in enumerate(buyer_counts.values):
        axes[0, 0].text(
            i,
            val + max(buyer_counts.max() * 0.01, 0.5),
            f"{val:,}\n({val / total * 100:.1f}%)",
            ha="center",
            fontweight="bold",
        )

    buyers = df_sales[df_sales[TARGET_COL] == 1]
    non_buyers = df_sales[df_sales[TARGET_COL] == 0]

    axes[0, 1].hist(non_buyers["Age"], alpha=0.6, bins=20, color="#e74c3c", label="Non-Buyer", edgecolor="black")
    axes[0, 1].hist(buyers["Age"], alpha=0.6, bins=20, color="#2ecc71", label="Buyer", edgecolor="black")
    axes[0, 1].set_title("Age Distribution by Buyer Status", fontweight="bold")
    axes[0, 1].set_xlabel("Age")
    axes[0, 1].set_ylabel("Count")
    axes[0, 1].legend()

    axes[0, 2].hist(non_buyers["YearlyIncome"] / 1000, alpha=0.6, bins=20, color="#e74c3c", label="Non-Buyer", edgecolor="black")
    axes[0, 2].hist(buyers["YearlyIncome"] / 1000, alpha=0.6, bins=20, color="#2ecc71", label="Buyer", edgecolor="black")
    axes[0, 2].set_title("Income Distribution by Buyer Status", fontweight="bold")
    axes[0, 2].set_xlabel("Yearly Income ($K)")
    axes[0, 2].set_ylabel("Count")
    axes[0, 2].legend()

    edu_rate = df_sales.groupby("Education")[TARGET_COL].mean().sort_values(ascending=True)
    axes[1, 0].barh(
        edu_rate.index,
        edu_rate.values * 100,
        color=["#2ecc71" if x >= 0.5 else "#e74c3c" for x in edu_rate.values],
        edgecolor="black",
    )
    axes[1, 0].set_title("Buyer Rate by Education Level", fontweight="bold")
    axes[1, 0].set_xlabel("Buyer Rate (%)")
    axes[1, 0].axvline(x=overall_rate, color="navy", linestyle="--", label=f"Overall Rate ({overall_rate:.1f}%)")
    axes[1, 0].legend()

    occ_rate = df_sales.groupby("Occupation")[TARGET_COL].mean().sort_values(ascending=True)
    axes[1, 1].barh(
        occ_rate.index,
        occ_rate.values * 100,
        color=["#2ecc71" if x >= 0.5 else "#e74c3c" for x in occ_rate.values],
        edgecolor="black",
    )
    axes[1, 1].set_title("Buyer Rate by Occupation", fontweight="bold")
    axes[1, 1].set_xlabel("Buyer Rate (%)")
    axes[1, 1].axvline(x=overall_rate, color="navy", linestyle="--", label=f"Overall Rate ({overall_rate:.1f}%)")
    axes[1, 1].legend()

    cars_rate = df_sales.groupby("NumberCarsOwned")[TARGET_COL].mean()
    axes[1, 2].bar(cars_rate.index, cars_rate.values * 100, color="#3498db", edgecolor="black")
    axes[1, 2].set_title("Buyer Rate by Number of Cars Owned", fontweight="bold")
    axes[1, 2].set_xlabel("Number of Cars Owned")
    axes[1, 2].set_ylabel("Buyer Rate (%)")
    axes[1, 2].axhline(y=overall_rate, color="red", linestyle="--", label=f"Overall Rate ({overall_rate:.1f}%)")
    axes[1, 2].legend()

    plt.tight_layout()
    out_path = output_dir / "eda_analysis.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if not no_show:
        plt.show()
    plt.close(fig)
    return out_path


def generate_evaluation_plots(
    y_test: pd.Series,
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    output_dir: Path,
    no_show: bool,
) -> tuple[Path, Path]:
    """Generate confusion matrix and ROC curve comparison plots."""
    plt = _get_pyplot(no_show)
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#9b59b6"]

    fig, axes = plt.subplots(1, len(predictions), figsize=(6 * len(predictions), 5))
    axes_list = np.atleast_1d(axes)
    fig.suptitle("Model Evaluation: Confusion Matrices", fontsize=14, fontweight="bold")
    for idx, (name, (y_pred, _)) in enumerate(predictions.items()):
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=axes_list[idx],
            xticklabels=["Non-Buyer", "Buyer"],
            yticklabels=["Non-Buyer", "Buyer"],
        )
        axes_list[idx].set_title(name, fontweight="bold")
        axes_list[idx].set_ylabel("Actual")
        axes_list[idx].set_xlabel("Predicted")

    plt.tight_layout()
    cm_path = output_dir / "confusion_matrices.png"
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    if not no_show:
        plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for idx, (name, (_, y_prob)) in enumerate(predictions.items()):
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, color=colors[idx % len(colors)], linewidth=2, label=f"{name} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_path = output_dir / "roc_curves.png"
    fig.savefig(roc_path, dpi=150, bbox_inches="tight")
    if not no_show:
        plt.show()
    plt.close(fig)
    return cm_path, roc_path


def generate_feature_importance_plot(
    feature_imp_df: pd.DataFrame,
    model_name: str,
    output_dir: Path,
    no_show: bool,
    top_n: int = 15,
) -> Path:
    """Save horizontal bar chart of the top predictive features."""
    plt = _get_pyplot(no_show)
    top_features = feature_imp_df.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = [
        "#2ecc71" if i < 5 else "#3498db" if i < 10 else "#e74c3c"
        for i in range(len(top_features))
    ]
    ax.barh(
        range(len(top_features)),
        top_features["Importance"].values,
        color=colors,
        edgecolor="black",
        linewidth=0.5,
    )
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features["Feature"].values, fontsize=10)
    ax.set_xlabel("Feature Importance Score", fontsize=12)
    ax.set_title(
        f"Top {len(top_features)} Features Predicting Buyer Propensity\n({model_name})",
        fontsize=13,
        fontweight="bold",
    )
    ax.invert_yaxis()

    offset = max(float(top_features["Importance"].max()) * 0.01, 0.0005)
    for i, val in enumerate(top_features["Importance"].values):
        ax.text(val + offset, i, f"{val:.4f}", va="center", fontsize=9)

    plt.tight_layout()
    out_path = output_dir / "feature_importance.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if not no_show:
        plt.show()
    plt.close(fig)
    return out_path


def generate_probability_distribution_plot(
    scored_prospects: pd.DataFrame,
    output_dir: Path,
    no_show: bool,
) -> Path:
    """Save prospect purchase probability distribution grouped by priority tier."""
    plt = _get_pyplot(no_show)
    fig, ax = plt.subplots(figsize=(8, 5))

    for tier, color in [("Low", "#e74c3c"), ("Medium", "#f39c12"), ("High", "#2ecc71")]:
        values = scored_prospects.loc[scored_prospects["PriorityTier"] == tier, "BuyProbability"]
        if not values.empty:
            ax.hist(values, bins=20, alpha=0.7, color=color, label=f"{tier} ({len(values)})", edgecolor="white")

    ax.axvline(
        x=MEDIUM_PRIORITY_THRESHOLD,
        color="orange",
        linestyle="--",
        linewidth=1.5,
        label=f"Low/Medium Threshold ({MEDIUM_PRIORITY_THRESHOLD:.2f})",
    )
    ax.axvline(
        x=HIGH_PRIORITY_THRESHOLD,
        color="green",
        linestyle="--",
        linewidth=1.5,
        label=f"Medium/High Threshold ({HIGH_PRIORITY_THRESHOLD:.2f})",
    )
    ax.set_xlabel("Purchase Probability Score", fontsize=11)
    ax.set_ylabel("Number of Prospects", fontsize=11)
    ax.set_title("Prospect Purchase Probability Distribution\nby Priority Tier", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = output_dir / "probability_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if not no_show:
        plt.show()
    plt.close(fig)
    return out_path


def run_pipeline(
    train_path: Path = DEFAULT_TRAIN_CSV,
    prospects_path: Path = DEFAULT_PROSPECTS_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
    skip_plots: bool = False,
    no_show: bool = True,
) -> dict[str, Any]:
    """Run the full buyer propensity training, evaluation, and scoring pipeline."""
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")
    if cv_folds != 0 and cv_folds < 2:
        raise ValueError(f"cv_folds must be 0 (disabled) or >= 2, got {cv_folds}")

    output_dir.mkdir(parents=True, exist_ok=True)
    df_sales, df_prospects = load_datasets(train_path, prospects_path)

    X_raw = df_sales[COMMON_FEATURES]
    y_all = df_sales[TARGET_COL].astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y_all,
        test_size=test_size,
        random_state=random_state,
        stratify=y_all,
    )
    X_train, X_test, X_prospect = encode_features(X_train_raw, X_test_raw, df_prospects)

    if not skip_plots:
        generate_eda_plots(df_sales, output_dir, no_show=no_show)

    comparison_df, models, predictions, best_model_name = train_and_evaluate_models(
        X_train, X_test, y_train, y_test, random_state=random_state
    )

    selection_metric = "AUC_ROC"
    if cv_folds >= 2:
        cv_scores = run_cross_validation(X_raw, y_all, cv_folds=cv_folds, random_state=random_state)
        comparison_df["CV_AUC_Mean"] = comparison_df["Model"].map(lambda m: cv_scores[m][0])
        comparison_df["CV_AUC_Std"] = comparison_df["Model"].map(lambda m: cv_scores[m][1])
        selection_metric = "CV_AUC_Mean"
        best_model_name = str(comparison_df.loc[comparison_df["CV_AUC_Mean"].idxmax(), "Model"])

    comparison_path = output_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    best_model = models[best_model_name]
    LOGGER.info("Model comparison:\n%s", comparison_df.to_string(index=False, float_format="%.4f"))
    LOGGER.info("Selected best model by %s: %s", selection_metric, best_model_name)

    if not skip_plots:
        generate_evaluation_plots(y_test, predictions, output_dir, no_show=no_show)

    feature_imp_df = extract_feature_importance(
        best_model,
        X_train.columns.tolist(),
        X_eval=X_test,
        y_eval=y_test,
        random_state=random_state,
    )
    feature_imp_path = output_dir / "feature_importance.csv"
    feature_imp_df.to_csv(feature_imp_path, index=False)
    if not skip_plots:
        generate_feature_importance_plot(feature_imp_df, best_model_name, output_dir, no_show=no_show)

    scored_prospects = score_prospects(df_prospects, X_prospect, best_model)
    scored_path = output_dir / "scored_prospects.csv"
    scored_prospects.to_csv(scored_path, index=False)
    if not skip_plots:
        generate_probability_distribution_plot(scored_prospects, output_dir, no_show=no_show)

    tier_counts = {
        tier: int((scored_prospects["PriorityTier"] == tier).sum())
        for tier in ("High", "Medium", "Low")
    }
    LOGGER.info("Scored %d prospects -> %s", len(scored_prospects), tier_counts)

    model_bundle_path = output_dir / "best_model.joblib"
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_model_name,
            "feature_columns": X_train.columns.tolist(),
            "selection_metric": selection_metric,
            "cv_folds": cv_folds,
            "random_state": random_state,
        },
        model_bundle_path,
    )

    best_row = comparison_df.loc[comparison_df["Model"] == best_model_name].iloc[0].to_dict()
    metadata = {
        "best_model_name": best_model_name,
        "selection_metric": selection_metric,
        "best_model_metrics": {
            k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
            for k, v in best_row.items()
        },
        "train_rows": len(df_sales),
        "prospect_rows": len(df_prospects),
        "encoded_features": X_train.shape[1],
        "test_size": test_size,
        "cv_folds": cv_folds,
        "random_state": random_state,
        "priority_tier_counts": tier_counts,
    }
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "best_model_name": best_model_name,
        "selection_metric": selection_metric,
        "comparison": comparison_df,
        "feature_importance": feature_imp_df,
        "scored_prospects": scored_prospects,
        "model_bundle_path": model_bundle_path,
        "metadata_path": metadata_path,
        "output_dir": output_dir,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Train buyer propensity models and score prospects for Power BI."
    )
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV, help="Path to SalesTraining.csv")
    parser.add_argument("--prospects-csv", type=Path, default=DEFAULT_PROSPECTS_CSV, help="Path to ProspectiveBuyer.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for CSV and PNG outputs")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of labeled data held out for testing")
    parser.add_argument("--cv-folds", type=int, default=5, help="Stratified K-Fold count for model selection (0 disables CV)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--score-only", action="store_true", help="Score prospects using a saved best_model.joblib bundle without retraining")
    parser.add_argument("--model-bundle", type=Path, default=DEFAULT_OUTPUT_DIR / "best_model.joblib", help="Saved model bundle path for --score-only")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_DIR / "scored_prospects.csv", help="Output CSV path for --score-only")
    parser.add_argument("--skip-plots", action="store_true", help="Skip generating PNG charts")
    parser.add_argument("--show", action="store_true", help="Display plots interactively in addition to saving them")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_parser().parse_args(argv)
    if args.score_only:
        score_from_bundle(
            model_bundle_path=args.model_bundle,
            prospects_path=args.prospects_csv,
            output_csv=args.output_csv,
        )
        return
    run_pipeline(
        train_path=args.train_csv,
        prospects_path=args.prospects_csv,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        cv_folds=args.cv_folds,
        skip_plots=args.skip_plots,
        no_show=not args.show,
    )


if __name__ == "__main__":
    main()
