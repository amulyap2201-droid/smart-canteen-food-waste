"""Data validation, Pandas/NumPy analytics, chart preparation, and environmental impact calculations."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from database.init_db import VALID_DAYS, VALID_MEAL_TYPES, get_connection

MEAL_ORDER = {"Breakfast": 0, "Lunch": 1, "Dinner": 2}

# Transparent estimation assumptions for the Environmental Impact module.
# These are illustrative planning assumptions, NOT laboratory measurements.
AVG_MEAL_PORTION_KG = 0.40  # ~400 grams per standard student meal
CO2E_KG_PER_KG_FOOD_WASTE = 2.50  # Approximate landfill/disposal emission factor
WATER_LITERS_PER_KG_FOOD = 1000.0  # Illustrative conservative embedded water footprint


def validate_record_payload(form_data: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Validate and normalize form inputs for creating or updating a canteen food record.

    Enforces:
    - Valid YYYY-MM-DD date and consistent day_of_week
    - Valid meal_type (Breakfast, Lunch, Dinner)
    - Non-negative integer student count
    - Non-negative food_prepared_kg and food_served_kg
    - food_served_kg <= food_prepared_kg
    - Automatic food_wasted_kg = food_prepared_kg - food_served_kg
    """
    errors: List[str] = []

    date_str = str(form_data.get("date", "")).strip()
    if not date_str:
        errors.append("Date is required.")
        day_of_week = ""
    else:
        try:
            parsed_date = datetime.strptime(date_str, "%Y-%m-%d")
            day_of_week = parsed_date.strftime("%A")
        except ValueError:
            errors.append("Date must be in YYYY-MM-DD format.")
            day_of_week = ""

    meal_type = str(form_data.get("meal_type", "")).strip()
    if meal_type not in VALID_MEAL_TYPES:
        errors.append("Meal type must be Breakfast, Lunch, or Dinner.")

    num_students_raw = str(form_data.get("num_students", "")).strip()
    num_students = 0
    if not num_students_raw:
        errors.append("Number of students is required.")
    else:
        try:
            num_students = int(num_students_raw)
            if num_students < 0:
                errors.append("Number of students cannot be negative.")
        except ValueError:
            errors.append("Number of students must be a whole number.")

    prepared_raw = str(form_data.get("food_prepared_kg", "")).strip()
    prepared_kg = 0.0
    if not prepared_raw:
        errors.append("Food prepared (kg) is required.")
    else:
        try:
            prepared_kg = round(float(prepared_raw), 2)
            if not np.isfinite(prepared_kg) or prepared_kg < 0:
                errors.append("Food prepared (kg) cannot be negative.")
        except ValueError:
            errors.append("Food prepared (kg) must be a valid number.")

    served_raw = str(form_data.get("food_served_kg", "")).strip()
    served_kg = 0.0
    if not served_raw:
        errors.append("Food served (kg) is required.")
    else:
        try:
            served_kg = round(float(served_raw), 2)
            if not np.isfinite(served_kg) or served_kg < 0:
                errors.append("Food served (kg) cannot be negative.")
        except ValueError:
            errors.append("Food served (kg) must be a valid number.")

    if not errors and served_kg > prepared_kg:
        errors.append(
            f"Food served ({served_kg:.2f} kg) cannot exceed food prepared ({prepared_kg:.2f} kg)."
        )

    special_raw = str(form_data.get("special_event", "0")).strip().lower()
    special_event = 1 if special_raw in ("1", "true", "on", "yes") else 0
    event_notes = str(form_data.get("event_notes", "")).strip()[:120]

    if errors:
        return None, errors

    wasted_kg = round(max(0.0, prepared_kg - served_kg), 2)
    cleaned = {
        "date": date_str,
        "day_of_week": day_of_week,
        "meal_type": meal_type,
        "num_students": num_students,
        "food_prepared_kg": prepared_kg,
        "food_served_kg": served_kg,
        "food_wasted_kg": wasted_kg,
        "special_event": special_event,
        "event_notes": event_notes,
    }
    return cleaned, []


def load_records_df(
    db_path: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    meal_type: Optional[str] = None,
    data_source: Optional[str] = None,
) -> pd.DataFrame:
    """Load food waste records from SQLite into a chronologically ordered DataFrame."""
    columns = [
        "id",
        "date",
        "day_of_week",
        "meal_type",
        "num_students",
        "food_prepared_kg",
        "food_served_kg",
        "food_wasted_kg",
        "special_event",
        "event_notes",
        "data_source",
        "created_at",
        "updated_at",
    ]
    query = f"SELECT {', '.join(columns)} FROM food_records WHERE 1=1"
    params: List[Any] = []

    if start_date:
        query += " AND date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND date <= ?"
        params.append(end_date)
    if meal_type and meal_type in VALID_MEAL_TYPES:
        query += " AND meal_type = ?"
        params.append(meal_type)
    if data_source and data_source in ("simulated", "staff"):
        query += " AND data_source = ?"
        params.append(data_source)

    conn = get_connection(db_path)
    try:
        rows = conn.execute(query, params).fetchall()
    finally:
        conn.close()

    if not rows:
        df = pd.DataFrame(columns=columns)
        df["waste_percentage"] = pd.Series(dtype="float64")
        df["meal_order"] = pd.Series(dtype="int64")
        return df

    df = pd.DataFrame([dict(r) for r in rows], columns=columns)
    df["num_students"] = df["num_students"].astype(int)
    df["food_prepared_kg"] = df["food_prepared_kg"].astype(float)
    df["food_served_kg"] = df["food_served_kg"].astype(float)
    df["food_wasted_kg"] = (df["food_prepared_kg"] - df["food_served_kg"]).clip(lower=0.0).round(2)
    df["special_event"] = df["special_event"].astype(int)

    df["waste_percentage"] = np.where(
        df["food_prepared_kg"] > 0,
        (df["food_wasted_kg"] / df["food_prepared_kg"]) * 100.0,
        0.0,
    ).round(2)
    df["meal_order"] = df["meal_type"].map(MEAL_ORDER).fillna(99).astype(int)
    df = df.sort_values(["date", "meal_order", "id"], ascending=[True, True, True]).reset_index(drop=True)
    return df


def compute_dashboard_metrics(
    df: pd.DataFrame,
    safety_margin_pct: float = 5.0,
) -> Dict[str, Any]:
    """Compute core KPIs, meal breakdown, and estimated waste reduction potential."""
    if df.empty:
        return {
            "total_records": 0,
            "staff_records": 0,
            "simulated_records": 0,
            "date_range": "No records yet",
            "total_prepared_kg": 0.0,
            "total_served_kg": 0.0,
            "total_wasted_kg": 0.0,
            "waste_percentage": 0.0,
            "avg_students_per_meal": 0.0,
            "avg_daily_waste_kg": 0.0,
            "estimated_reduction_kg": 0.0,
            "estimated_reduction_pct": 0.0,
            "target_buffer_kg": 0.0,
            "safety_margin_pct": safety_margin_pct,
            "meal_summary": [],
        }

    total_prepared = round(float(df["food_prepared_kg"].sum()), 2)
    total_served = round(float(df["food_served_kg"].sum()), 2)
    total_wasted = round(float(df["food_wasted_kg"].sum()), 2)
    waste_pct = round((total_wasted / total_prepared) * 100.0, 2) if total_prepared > 0 else 0.0

    unique_days = max(1, int(df["date"].nunique()))
    avg_daily_waste = round(total_wasted / unique_days, 2)
    avg_students = round(float(df["num_students"].mean()), 1)

    staff_count = int((df["data_source"] == "staff").sum())
    simulated_count = int((df["data_source"] == "simulated").sum())

    # Estimated waste reduction if preparation followed predicted/actual demand + safety margin
    # instead of historical over-preparation: excess waste above target operational buffer.
    target_buffer_kg = round(total_served * (safety_margin_pct / 100.0), 2)
    estimated_reduction_kg = round(max(0.0, total_wasted - target_buffer_kg), 2)
    estimated_reduction_pct = (
        round((estimated_reduction_kg / total_wasted) * 100.0, 1) if total_wasted > 0 else 0.0
    )

    meal_summary = []
    for meal in VALID_MEAL_TYPES:
        sub = df[df["meal_type"] == meal]
        if sub.empty:
            meal_summary.append(
                {
                    "meal_type": meal,
                    "records": 0,
                    "prepared_kg": 0.0,
                    "served_kg": 0.0,
                    "wasted_kg": 0.0,
                    "waste_pct": 0.0,
                    "avg_students": 0.0,
                }
            )
        else:
            prep = round(float(sub["food_prepared_kg"].sum()), 2)
            serv = round(float(sub["food_served_kg"].sum()), 2)
            wast = round(float(sub["food_wasted_kg"].sum()), 2)
            wpct = round((wast / prep) * 100.0, 2) if prep > 0 else 0.0
            meal_summary.append(
                {
                    "meal_type": meal,
                    "records": int(len(sub)),
                    "prepared_kg": prep,
                    "served_kg": serv,
                    "wasted_kg": wast,
                    "waste_pct": wpct,
                    "avg_students": round(float(sub["num_students"].mean()), 1),
                }
            )

    min_date = str(df["date"].min())
    max_date = str(df["date"].max())
    date_range = min_date if min_date == max_date else f"{min_date} to {max_date}"

    return {
        "total_records": int(len(df)),
        "staff_records": staff_count,
        "simulated_records": simulated_count,
        "date_range": date_range,
        "total_prepared_kg": total_prepared,
        "total_served_kg": total_served,
        "total_wasted_kg": total_wasted,
        "waste_percentage": waste_pct,
        "avg_students_per_meal": avg_students,
        "avg_daily_waste_kg": avg_daily_waste,
        "estimated_reduction_kg": estimated_reduction_kg,
        "estimated_reduction_pct": estimated_reduction_pct,
        "target_buffer_kg": target_buffer_kg,
        "safety_margin_pct": safety_margin_pct,
        "meal_summary": meal_summary,
    }


def compute_environmental_impact(
    estimated_reduction_kg: float,
    total_wasted_kg: float,
    safety_margin_pct: float = 5.0,
) -> Dict[str, Any]:
    """Calculate clearly explained environmental benefit estimates from waste reduction."""
    reduced_kg = round(max(0.0, float(estimated_reduction_kg)), 2)
    meals_saved = round(reduced_kg / AVG_MEAL_PORTION_KG, 1)
    organic_disposal_reduced_kg = reduced_kg
    estimated_co2e_avoided_kg = round(reduced_kg * CO2E_KG_PER_KG_FOOD_WASTE, 2)
    estimated_water_saved_liters = round(reduced_kg * WATER_LITERS_PER_KG_FOOD, 0)

    return {
        "food_waste_reduced_kg": reduced_kg,
        "estimated_meals_saved": meals_saved,
        "organic_waste_disposal_reduced_kg": organic_disposal_reduced_kg,
        "estimated_co2e_avoided_kg": estimated_co2e_avoided_kg,
        "estimated_water_saved_liters": estimated_water_saved_liters,
        "historical_total_wasted_kg": round(max(0.0, float(total_wasted_kg)), 2),
        "assumptions": [
            f"Target reduction compares observed food waste against an operational {safety_margin_pct:.1f}% safety buffer over actual served food.",
            f"Estimated meals saved assumes an average student meal portion of {AVG_MEAL_PORTION_KG:.2f} kg (400 g).",
            "Organic waste disposal reduction equals avoided leftover food mass (1:1 diversion from municipal/landfill bins).",
            f"Illustrative greenhouse gas avoidance uses a general ~{CO2E_KG_PER_KG_FOOD_WASTE:.1f} kg CO2e/kg food waste factor; actual emissions vary by menu and disposal method.",
            "All environmental impact figures are planning estimates rather than site-measured scientific results.",
        ],
    }


def compute_chart_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Prepare daily, weekly, monthly, meal-type, and weekday datasets for Chart.js."""
    if df.empty:
        return {
            "daily": {"labels": [], "prepared": [], "served": [], "wasted": [], "waste_pct": []},
            "weekly": {"labels": [], "prepared": [], "served": [], "wasted": [], "waste_pct": []},
            "monthly": {"labels": [], "prepared": [], "served": [], "wasted": [], "waste_pct": []},
            "by_meal": {"labels": list(VALID_MEAL_TYPES), "prepared": [0, 0, 0], "served": [0, 0, 0], "wasted": [0, 0, 0], "waste_pct": [0, 0, 0]},
            "by_weekday": {"labels": list(VALID_DAYS), "avg_served": [0] * 7, "avg_wasted": [0] * 7},
        }

    work = df.copy()
    dt = pd.to_datetime(work["date"])
    iso = dt.dt.isocalendar()
    work["week_label"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    work["month_label"] = dt.dt.strftime("%Y-%m")

    def _agg_period(group_col: str) -> Dict[str, List[Any]]:
        grp = (
            work.groupby(group_col, sort=True)[["food_prepared_kg", "food_served_kg", "food_wasted_kg"]]
            .sum()
            .reset_index()
        )
        grp["waste_pct"] = np.where(
            grp["food_prepared_kg"] > 0,
            (grp["food_wasted_kg"] / grp["food_prepared_kg"]) * 100.0,
            0.0,
        ).round(2)
        return {
            "labels": grp[group_col].astype(str).tolist(),
            "prepared": grp["food_prepared_kg"].round(2).tolist(),
            "served": grp["food_served_kg"].round(2).tolist(),
            "wasted": grp["food_wasted_kg"].round(2).tolist(),
            "waste_pct": grp["waste_pct"].tolist(),
        }

    daily = _agg_period("date")
    weekly = _agg_period("week_label")
    monthly = _agg_period("month_label")

    # By meal type in fixed order
    meal_labels = list(VALID_MEAL_TYPES)
    meal_prep, meal_serv, meal_wast, meal_pct = [], [], [], []
    for meal in meal_labels:
        sub = work[work["meal_type"] == meal]
        p = round(float(sub["food_prepared_kg"].sum()), 2)
        s = round(float(sub["food_served_kg"].sum()), 2)
        w = round(float(sub["food_wasted_kg"].sum()), 2)
        pct = round((w / p) * 100.0, 2) if p > 0 else 0.0
        meal_prep.append(p)
        meal_serv.append(s)
        meal_wast.append(w)
        meal_pct.append(pct)

    # By day of week (averages per meal record)
    day_labels = list(VALID_DAYS)
    day_avg_served, day_avg_wasted = [], []
    for day in day_labels:
        sub = work[work["day_of_week"] == day]
        day_avg_served.append(round(float(sub["food_served_kg"].mean()), 2) if not sub.empty else 0.0)
        day_avg_wasted.append(round(float(sub["food_wasted_kg"].mean()), 2) if not sub.empty else 0.0)

    return {
        "daily": daily,
        "weekly": weekly,
        "monthly": monthly,
        "by_meal": {
            "labels": meal_labels,
            "prepared": meal_prep,
            "served": meal_serv,
            "wasted": meal_wast,
            "waste_pct": meal_pct,
        },
        "by_weekday": {
            "labels": day_labels,
            "avg_served": day_avg_served,
            "avg_wasted": day_avg_wasted,
        },
    }
