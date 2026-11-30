"""Machine learning food demand prediction module using Scikit-learn Random Forest Regressor."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from database.init_db import VALID_DAYS, VALID_MEAL_TYPES
from services.analytics import MEAL_ORDER

MIN_TOTAL_RECORDS_FOR_ML = 15
MIN_FEATURE_ROWS_FOR_ML = 12

CATEGORICAL_FEATURES = ["day_of_week", "meal_type"]
NUMERIC_FEATURES = [
    "num_students",
    "prev_food_consumption_kg",
    "prev_food_waste_kg",
    "special_event",
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "food_served_kg"


def engineer_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lagged consumption and waste features per meal type without target leakage."""
    if df.empty:
        return pd.DataFrame(columns=ALL_FEATURES + [TARGET_COLUMN, "data_source"])

    work = df.copy()
    work["meal_order"] = work["meal_type"].map(MEAL_ORDER).fillna(99).astype(int)
    work = work.sort_values(["date", "meal_order", "id"], ascending=[True, True, True]).reset_index(
        drop=True
    )

    work["prev_food_consumption_kg"] = work.groupby("meal_type")["food_served_kg"].shift(1)
    work["prev_food_waste_kg"] = work.groupby("meal_type")["food_wasted_kg"].shift(1)

    # Drop the earliest record per meal type where lagged history is unavailable
    clean = work.dropna(subset=["prev_food_consumption_kg", "prev_food_waste_kg"]).copy()
    return clean


def _group_feature_importances(pipeline: Pipeline) -> List[Dict[str, Any]]:
    """Aggregate one-hot encoded and numeric feature importances into human-readable names."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    regressor: RandomForestRegressor = pipeline.named_steps["regressor"]
    importances = regressor.feature_importances_
    encoded_names = preprocessor.get_feature_names_out()

    grouped = {
        "Number of Students": 0.0,
        "Meal Type": 0.0,
        "Previous Consumption (kg)": 0.0,
        "Day of Week": 0.0,
        "Previous Waste (kg)": 0.0,
        "Special Event / Holiday": 0.0,
    }

    for name, imp in zip(encoded_names, importances):
        if "day_of_week" in name:
            grouped["Day of Week"] += float(imp)
        elif "meal_type" in name:
            grouped["Meal Type"] += float(imp)
        elif "num_students" in name:
            grouped["Number of Students"] += float(imp)
        elif "prev_food_consumption_kg" in name:
            grouped["Previous Consumption (kg)"] += float(imp)
        elif "prev_food_waste_kg" in name:
            grouped["Previous Waste (kg)"] += float(imp)
        elif "special_event" in name:
            grouped["Special Event / Holiday"] += float(imp)

    result = [
        {"feature": feat, "importance_pct": round(val * 100.0, 1)}
        for feat, val in sorted(grouped.items(), key=lambda item: item[1], reverse=True)
    ]
    return result


def train_and_evaluate_model(df: pd.DataFrame) -> Dict[str, Any]:
    """Train a RandomForestRegressor on available records and evaluate with an 80/20 split.

    Falls back gracefully with an explicit warning when the dataset is too small.
    """
    total_records = int(len(df))
    simulated_count = int((df["data_source"] == "simulated").sum()) if not df.empty else 0
    staff_count = int((df["data_source"] == "staff").sum()) if not df.empty else 0

    feature_df = engineer_ml_features(df)
    usable_rows = int(len(feature_df))

    if total_records < MIN_TOTAL_RECORDS_FOR_ML or usable_rows < MIN_FEATURE_ROWS_FOR_ML:
        warning_msg = (
            f"Dataset currently has {total_records} total records ({usable_rows} lag-ready rows). "
            f"At least {MIN_TOTAL_RECORDS_FOR_ML} records ({MIN_FEATURE_ROWS_FOR_ML} lag-ready rows) are required "
            "to train and evaluate a reliable Random Forest Regressor. "
            "Using a transparent historical average baseline instead."
        )
        return {
            "is_ml_trained": False,
            "model_name": "Transparent Historical Baseline (Fallback)",
            "warning_message": warning_msg,
            "pipeline": None,
            "total_records": total_records,
            "usable_rows": usable_rows,
            "train_size": 0,
            "test_size": 0,
            "simulated_count": simulated_count,
            "staff_count": staff_count,
            "metrics": None,
            "feature_importances": [],
        }

    X = feature_df[ALL_FEATURES]
    y = feature_df[TARGET_COLUMN].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    categories=[list(VALID_DAYS), list(VALID_MEAL_TYPES)],
                    handle_unknown="ignore",
                ),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=120,
                    max_depth=8,
                    min_samples_leaf=2,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    mae = round(float(mean_absolute_error(y_test, y_pred)), 2)
    rmse = round(float(root_mean_squared_error(y_test, y_pred)), 2)
    r2 = round(float(r2_score(y_test, y_pred)), 3) if len(y_test) >= 2 and y_test.nunique() > 1 else None

    data_note = ""
    if simulated_count > 0 and staff_count == 0:
        data_note = (
            f"Trained and evaluated exclusively on {simulated_count} simulated sample records "
            "(for demonstration purposes)."
        )
    elif simulated_count > 0 and staff_count > 0:
        data_note = (
            f"Trained on {usable_rows} lag-ready records combined from "
            f"{staff_count} staff entries and {simulated_count} simulated sample records."
        )
    else:
        data_note = f"Trained on {staff_count} canteen staff-entered records."

    return {
        "is_ml_trained": True,
        "model_name": "Random Forest Regressor (Scikit-learn)",
        "warning_message": None,
        "pipeline": pipeline,
        "total_records": total_records,
        "usable_rows": usable_rows,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "simulated_count": simulated_count,
        "staff_count": staff_count,
        "data_composition_note": data_note,
        "metrics": {
            "mae_kg": mae,
            "rmse_kg": rmse,
            "r2_score": r2,
        },
        "feature_importances": _group_feature_importances(pipeline),
    }


def get_latest_meal_defaults(df: pd.DataFrame, meal_type: str = "Lunch") -> Dict[str, Any]:
    """Fetch realistic default input values from the latest available record for a meal type."""
    if df.empty:
        return {
            "num_students": 220 if meal_type == "Lunch" else (140 if meal_type == "Breakfast" else 170),
            "prev_food_consumption_kg": 0.0,
            "prev_food_waste_kg": 0.0,
            "has_history": False,
        }

    sub = df[df["meal_type"] == meal_type]
    if sub.empty:
        sub = df

    latest = sub.iloc[-1]
    return {
        "num_students": int(latest["num_students"]),
        "prev_food_consumption_kg": round(float(latest["food_served_kg"]), 2),
        "prev_food_waste_kg": round(float(latest["food_wasted_kg"]), 2),
        "has_history": True,
    }


def predict_food_demand(
    df: pd.DataFrame,
    day_of_week: str,
    meal_type: str,
    num_students: int,
    prev_consumption_kg: float,
    prev_waste_kg: float,
    special_event: int = 0,
    safety_margin_pct: float = 5.0,
    eval_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Predict food demand (kg) and generate a smart food preparation recommendation."""
    if day_of_week not in VALID_DAYS:
        day_of_week = "Monday"
    if meal_type not in VALID_MEAL_TYPES:
        meal_type = "Lunch"

    num_students = max(0, int(num_students))
    prev_consumption_kg = max(0.0, float(prev_consumption_kg))
    prev_waste_kg = max(0.0, float(prev_waste_kg))
    special_event = 1 if int(special_event) == 1 else 0
    safety_margin_pct = float(np.clip(safety_margin_pct, 0.0, 15.0))

    model_info = eval_result if eval_result is not None else train_and_evaluate_model(df)

    if model_info["is_ml_trained"] and model_info["pipeline"] is not None:
        input_row = pd.DataFrame(
            [
                {
                    "day_of_week": day_of_week,
                    "meal_type": meal_type,
                    "num_students": num_students,
                    "prev_food_consumption_kg": prev_consumption_kg,
                    "prev_food_waste_kg": prev_waste_kg,
                    "special_event": special_event,
                }
            ]
        )
        predicted_kg = round(max(0.0, float(model_info["pipeline"].predict(input_row)[0])), 2)
        method_used = "Random Forest Regressor"
    else:
        # Transparent baseline fallback when dataset is too small or empty
        method_used = "Historical Baseline Average"
        if df.empty:
            predicted_kg = 0.0
        else:
            meal_sub = df[df["meal_type"] == meal_type]
            ref = meal_sub if not meal_sub.empty else df
            total_students = float(ref["num_students"].sum())
            total_served = float(ref["food_served_kg"].sum())
            if total_students > 0 and num_students > 0:
                per_student_kg = total_served / total_students
                predicted_kg = round(max(0.0, per_student_kg * num_students), 2)
            else:
                predicted_kg = round(max(0.0, float(ref["food_served_kg"].mean())), 2)

    recommended_prep_kg = round(predicted_kg * (1.0 + safety_margin_pct / 100.0), 2)
    expected_leftover_kg = round(max(0.0, recommended_prep_kg - predicted_kg), 2)

    # Historical average waste for this meal type for context
    hist_avg_waste_kg = 0.0
    if not df.empty:
        meal_sub = df[df["meal_type"] == meal_type]
        ref = meal_sub if not meal_sub.empty else df
        hist_avg_waste_kg = round(float(ref["food_wasted_kg"].mean()), 2)

    if df.empty:
        recommendation_text = (
            "No historical records are stored in the database yet. "
            "Add canteen records or load the simulated sample dataset to generate data-driven demand predictions."
        )
    else:
        event_label = " (Special Event / Holiday)" if special_event == 1 else ""
        recommendation_text = (
            f"Upcoming {day_of_week} {meal_type}{event_label} predicted demand is {predicted_kg:.1f} kg "
            f"for {num_students} students. Recommended preparation quantity: approximately "
            f"{recommended_prep_kg:.1f} kg, including a {safety_margin_pct:.1f}% safety margin "
            f"({expected_leftover_kg:.1f} kg planned buffer)."
        )

    disclaimer = (
        "Predictions are statistical estimates derived from historical records and should be adjusted by "
        "canteen staff according to real-time campus attendance, menu preferences, exam schedules, and weather."
    )

    return {
        "inputs": {
            "day_of_week": day_of_week,
            "meal_type": meal_type,
            "num_students": num_students,
            "prev_food_consumption_kg": prev_consumption_kg,
            "prev_food_waste_kg": prev_waste_kg,
            "special_event": special_event,
            "safety_margin_pct": safety_margin_pct,
        },
        "predicted_demand_kg": predicted_kg,
        "recommended_prep_kg": recommended_prep_kg,
        "expected_leftover_kg": expected_leftover_kg,
        "historical_avg_waste_kg": hist_avg_waste_kg,
        "method_used": method_used,
        "recommendation_text": recommendation_text,
        "disclaimer": disclaimer,
        "model_info": {k: v for k, v in model_info.items() if k != "pipeline"},
    }
