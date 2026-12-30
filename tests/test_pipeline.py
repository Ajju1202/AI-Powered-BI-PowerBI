"""Unit and smoke tests for the buyer propensity pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from main import (
    assign_priority_tier,
    encode_features,
    extract_feature_importance,
    normalize_education,
    run_pipeline,
    score_from_bundle,
    score_prospects,
    train_and_evaluate_models,
)


def _make_synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    sales_rows = []
    educations = [
        "Bachelors",
        "High School",
        "Partial College",
        "Partial High School",
        "Graduate Degree",
    ]
    occupations = ["Professional", "Management", "Clerical", "Skilled Manual", "Manual"]
    states = ["CA", "WA", "OR"]
    postals = [94014, 94519, 98001]

    for i in range(60):
        buyer = 1 if i % 2 == 0 else 0
        sales_rows.append(
            {
                "Age": 25 + (i % 40) + buyer * 5,
                "MaritalStatus": "M" if i % 3 == 0 else "S",
                "Gender": "F" if i % 2 == 0 else "M",
                "YearlyIncome": 40000 + buyer * 40000 + (i % 5) * 5000,
                "TotalChildren": i % 4,
                "NumberChildrenAtHome": i % 3,
                "Education": educations[i % len(educations)],
                "Occupation": occupations[i % len(occupations)],
                "HouseOwnerFlag": buyer,
                "NumberCarsOwned": i % 4,
                "StateProvinceCode": states[i % len(states)],
                "PostalCode": postals[i % len(postals)],
                "Buyer": buyer,
            }
        )

    prospect_rows = []
    truncated_edu = ["Partial Hi", "High Schoo", "Graduate D", "Partial Co", "Bachelors"]
    for i in range(10):
        prospect_rows.append(
            {
                "ProspectiveBuyerKey": i + 1,
                "ProspectAlternateKey": 1000 + i,
                "FirstName": f"First{i}",
                "LastName": f"Last{i}",
                "Age": 30 + i * 3,
                "MaritalStatus": "M" if i % 2 == 0 else "S",
                "Gender": "M" if i % 2 == 0 else "F",
                "YearlyIncome": 35000 + i * 8000,
                "TotalChildren": i % 3,
                "NumberChildrenAtHome": i % 2,
                "Education": truncated_edu[i % len(truncated_edu)],
                "Occupation": occupations[i % len(occupations)],
                "HouseOwnerFlag": i % 2,
                "NumberCarsOwned": i % 3,
                "City": "TestCity",
                "StateProvinceCode": states[i % len(states)],
                "PostalCode": 99999 if i == 0 else postals[i % len(postals)],
            }
        )

    return pd.DataFrame(sales_rows), pd.DataFrame(prospect_rows)


def test_normalize_education_maps_truncated_labels() -> None:
    raw = pd.Series(["Partial Hi", "High Schoo", "Graduate D", "Partial Co", "Bachelors", "PhD"])
    normalized = normalize_education(raw)
    assert normalized.tolist() == [
        "Partial High School",
        "High School",
        "Graduate Degree",
        "Partial College",
        "Bachelors",
        "PhD",
    ]


@pytest.mark.parametrize(
    ("prob", "expected"),
    [
        (0.0, "Low"),
        (0.3999, "Low"),
        (0.40, "Medium"),
        (0.6999, "Medium"),
        (0.70, "High"),
        (1.0, "High"),
    ],
)
def test_assign_priority_tier_boundaries(prob: float, expected: str) -> None:
    assert assign_priority_tier(prob) == expected


def test_assign_priority_tier_rejects_out_of_range() -> None:
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        assign_priority_tier(-0.01)
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        assign_priority_tier(1.01)


def test_encode_features_aligns_columns_and_ignores_unseen_categories() -> None:
    df_sales, df_prospects = _make_synthetic_frames()
    df_prospects["Education"] = normalize_education(df_prospects["Education"])

    X_train, X_test, X_prospect = encode_features(
        df_sales.iloc[:45], df_sales.iloc[45:], df_prospects
    )

    assert list(X_train.columns) == list(X_test.columns)
    assert list(X_train.columns) == list(X_prospect.columns)
    assert "PostalCode_99999" not in X_train.columns
    assert not X_train.isna().any().any()
    assert not X_prospect.isna().any().any()


def test_encode_features_rejects_unexpected_binary_value() -> None:
    df_sales, df_prospects = _make_synthetic_frames()
    bad_sales = df_sales.copy()
    bad_sales.loc[0, "Gender"] = "X"
    with pytest.raises(ValueError, match="train.Gender"):
        encode_features(bad_sales.iloc[:45], bad_sales.iloc[45:], df_prospects)


def test_train_evaluate_importance_and_score() -> None:
    df_sales, df_prospects = _make_synthetic_frames()
    df_prospects["Education"] = normalize_education(df_prospects["Education"])

    X_train, X_test, X_prospect = encode_features(
        df_sales.iloc[:45], df_sales.iloc[45:], df_prospects
    )
    y_train = df_sales["Buyer"].iloc[:45]
    y_test = df_sales["Buyer"].iloc[45:]

    comparison_df, models, predictions, best_name = train_and_evaluate_models(
        X_train, X_test, y_train, y_test, random_state=42
    )

    assert set(comparison_df["Model"]) == {
        "Logistic Regression",
        "Random Forest",
        "Decision Tree",
        "Hist Gradient Boosting",
    }
    assert best_name in models
    assert best_name in predictions

    for model_name, model in models.items():
        imp_df = extract_feature_importance(
            model, X_train.columns.tolist(), X_eval=X_test, y_eval=y_test, random_state=42
        )
        assert len(imp_df) == X_train.shape[1], model_name
        assert imp_df["Rank"].iloc[0] == 1

    scored = score_prospects(df_prospects, X_prospect, models[best_name])
    assert len(scored) == len(df_prospects)
    assert scored["BuyProbability"].is_monotonic_decreasing
    assert set(scored["PriorityTier"]).issubset({"High", "Medium", "Low"})


def test_encode_features_preserves_training_reference_category() -> None:
    df_sales, df_prospects = _make_synthetic_frames()
    df_prospects["Education"] = normalize_education(df_prospects["Education"])

    # Training PostalCodes: 94014 (alphabetical baseline dropped), 94519, 98001.
    # Test rows only contain 94519 -> must still encode PostalCode_94519 = 1 (not drop it!).
    test_subset = df_sales.loc[df_sales["PostalCode"] == 94519].head(3).copy()
    # Prospect row contains unseen postal code 10000 (< 94014) plus 94519.
    prospect_subset = df_prospects.head(2).copy()
    prospect_subset.loc[prospect_subset.index[0], "PostalCode"] = 10000
    prospect_subset.loc[prospect_subset.index[1], "PostalCode"] = 94519

    X_train, X_test, X_prospect = encode_features(df_sales, test_subset, prospect_subset)

    assert "PostalCode_94014" not in X_train.columns
    assert "PostalCode_94519" in X_train.columns
    assert (X_test["PostalCode_94519"] == 1).all()
    assert int(X_prospect.iloc[0]["PostalCode_94519"]) == 0
    assert int(X_prospect.iloc[1]["PostalCode_94519"]) == 1


def test_run_pipeline_end_to_end(tmp_path: Path) -> None:
    df_sales, df_prospects = _make_synthetic_frames()
    train_csv = tmp_path / "SalesTraining.csv"
    prospects_csv = tmp_path / "ProspectiveBuyer.csv"
    output_dir = tmp_path / "outputs"
    df_sales.to_csv(train_csv, index=False)
    df_prospects.to_csv(prospects_csv, index=False)

    result = run_pipeline(
        train_path=train_csv,
        prospects_path=prospects_csv,
        output_dir=output_dir,
        test_size=0.25,
        cv_folds=3,
        random_state=42,
        no_show=True,
    )

    assert result["selection_metric"] == "CV_AUC_Mean"
    assert result["best_model_name"] in {
        "Logistic Regression",
        "Random Forest",
        "Decision Tree",
        "Hist Gradient Boosting",
    }
    assert {"CV_AUC_Mean", "CV_AUC_Std"}.issubset(result["comparison"].columns)

    expected_files = [
        "eda_analysis.png",
        "confusion_matrices.png",
        "roc_curves.png",
        "feature_importance.png",
        "probability_distribution.png",
        "model_comparison.csv",
        "feature_importance.csv",
        "scored_prospects.csv",
        "best_model.joblib",
        "run_metadata.json",
    ]
    for filename in expected_files:
        file_path = output_dir / filename
        assert file_path.is_file(), f"Missing output file: {filename}"
        assert file_path.stat().st_size > 0

    bundle = joblib.load(output_dir / "best_model.joblib")
    assert bundle["model_name"] == result["best_model_name"]
    assert len(bundle["feature_columns"]) > 0

    metadata = json.loads((output_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["best_model_name"] == result["best_model_name"]
    assert sum(metadata["priority_tier_counts"].values()) == len(df_prospects)

    # Standalone --score-only inference must match training-time scoring.
    rescored_csv = tmp_path / "rescored.csv"
    rescored = score_from_bundle(output_dir / "best_model.joblib", prospects_csv, rescored_csv)
    assert rescored_csv.is_file()
    assert rescored["BuyProbability"].tolist() == result["scored_prospects"]["BuyProbability"].tolist()
    assert rescored["PriorityTier"].tolist() == result["scored_prospects"]["PriorityTier"].tolist()


def test_run_pipeline_skip_plots_and_validation(tmp_path: Path) -> None:
    df_sales, df_prospects = _make_synthetic_frames()
    train_csv = tmp_path / "SalesTraining.csv"
    prospects_csv = tmp_path / "ProspectiveBuyer.csv"
    output_dir = tmp_path / "outputs_no_plots"
    df_sales.to_csv(train_csv, index=False)
    df_prospects.to_csv(prospects_csv, index=False)

    with pytest.raises(ValueError, match="test_size"):
        run_pipeline(train_csv, prospects_csv, output_dir, test_size=1.2)
    with pytest.raises(ValueError, match="cv_folds"):
        run_pipeline(train_csv, prospects_csv, output_dir, cv_folds=1)

    nan_train = tmp_path / "nan_sales.csv"
    df_nan = df_sales.copy()
    df_nan.loc[0, "Buyer"] = float("nan")
    df_nan.to_csv(nan_train, index=False)
    with pytest.raises(ValueError, match="missing values"):
        run_pipeline(nan_train, prospects_csv, output_dir, cv_folds=0)

    bad_train = tmp_path / "bad_sales.csv"
    df_bad = df_sales.copy()
    df_bad["Buyer"] = 1
    df_bad.to_csv(bad_train, index=False)
    with pytest.raises(ValueError, match="binary Buyer target"):
        run_pipeline(bad_train, prospects_csv, output_dir, cv_folds=0)

    run_pipeline(
        train_path=train_csv,
        prospects_path=prospects_csv,
        output_dir=output_dir,
        cv_folds=0,
        skip_plots=True,
    )
    assert (output_dir / "scored_prospects.csv").is_file()
    assert not (output_dir / "eda_analysis.png").exists()
    assert (output_dir / "best_model.joblib").is_file()

