"""Data preprocessing helpers for the student performance project."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(path):
    """Load the student dataset from CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def clean_data(df):
    """Clean the dataset and create derived features."""
    df = df.copy()
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]
    df = df.drop_duplicates()

    for column in [
        "gender",
        "race_ethnicity",
        "parental_level_of_education",
        "lunch",
        "test_preparation_course",
    ]:
        if column in df.columns:
            df[column] = df[column].astype(str).str.strip()
            df[column] = df[column].replace({"nan": "Unknown", "None": "Unknown", "": "Unknown"})

    for column in ["math_score", "reading_score", "writing_score", "study_hours", "absences"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    numeric_columns = df.select_dtypes(include="number").columns
    for column in numeric_columns:
        df[column] = df[column].fillna(df[column].median())

    object_columns = df.select_dtypes(include="object").columns
    for column in object_columns:
        df[column] = df[column].fillna("Unknown")

    if {"math_score", "reading_score", "writing_score"}.issubset(df.columns):
        df["average_score"] = df[["math_score", "reading_score", "writing_score"]].mean(axis=1)

    if "average_score" in df.columns:
        df["performance_level"] = pd.cut(
            df["average_score"],
            bins=[-1, 59, 69, 79, 100],
            labels=["Low", "Below Average", "Good", "Excellent"],
            right=True,
        )

    if {"study_hours", "absences"}.issubset(df.columns):
        df["study_efficiency"] = df["study_hours"] / (df["absences"] + 1)

    return df


def prepare_features(df, target="average_score"):
    """Create feature matrix and target vector for modeling."""
    feature_frame = df.copy()

    if target not in feature_frame.columns:
        raise KeyError(f"Target column '{target}' not found in the dataset.")

    y = feature_frame[target]
    feature_frame = feature_frame.drop(columns=[target])

    excluded_columns = {"math_score", "reading_score", "writing_score", "performance_level", "average_score"}
    feature_frame = feature_frame.drop(columns=[col for col in excluded_columns if col in feature_frame.columns], errors="ignore")

    X = feature_frame

    categorical_columns = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()

    if not categorical_columns and not numeric_columns:
        raise ValueError("No usable features available for modeling.")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
        ],
        remainder="drop",
    )

    feature_names = preprocessor.fit(X).get_feature_names_out()
    return X, y, preprocessor, feature_names


def split_data(X, y, test_size=0.2):
    """Split the data into training and test sets."""
    return train_test_split(X, y, test_size=test_size, random_state=42)
