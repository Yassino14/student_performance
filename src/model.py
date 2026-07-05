"""Model training utilities for the student performance project."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


def build_model(preprocessor):
    """Create a regression pipeline with preprocessing and a random forest regressor."""
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=250, random_state=42)),
        ]
    )


def train_model(X_train, y_train, preprocessor):
    """Train the regression model."""
    model = build_model(preprocessor)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model with regression metrics."""
    predictions = model.predict(X_test)
    return {
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": np.sqrt(mean_squared_error(y_test, predictions)),
        "r2": r2_score(y_test, predictions),
        "predictions": predictions,
    }


def predict_scores(model, X):
    """Return model predictions for a feature matrix."""
    return model.predict(X)


def get_feature_importance(model, feature_names=None):
    """Extract feature importance values and return them as a sorted Series."""
    regressor = model.named_steps["regressor"]
    if feature_names is None:
        feature_names = model.named_steps["preprocess"].get_feature_names_out()
    importance = pd.Series(regressor.feature_importances_, index=feature_names)
    return importance.sort_values(ascending=False)
