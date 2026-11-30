"""Flask web application for the Smart Canteen Food Waste Management System."""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta, timezone
import io
import os
from typing import Any, Dict

from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)

from database.init_db import (
    DEFAULT_DB_PATH,
    VALID_DAYS,
    VALID_MEAL_TYPES,
    get_connection,
    init_database,
    seed_sample_data,
)
from models.food_demand_model import (
    get_latest_meal_defaults,
    predict_food_demand,
    train_and_evaluate_model,
)
from services.analytics import (
    compute_chart_data,
    compute_dashboard_metrics,
    compute_environmental_impact,
    load_records_df,
    validate_record_payload,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")


def create_app(db_path: str | None = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.secret_key = os.environ.get("FLASK_SECRET_KEY", "smart-canteen-evs-bcs508-dev-key")
    app.config["DB_PATH"] = db_path or DEFAULT_DB_PATH

    # Automatically create SQLite schema and seed demo data on first startup
    init_database(db_path=app.config["DB_PATH"], seed_if_new=True)

    def _safe_float(val: Any, default: float, min_val: float = 0.0, max_val: float = 15.0) -> float:
        try:
            parsed = float(val)
            return max(min_val, min(max_val, parsed))
        except (TypeError, ValueError):
            return default

    def _safe_int(val: Any, default: int, min_val: int = 0) -> int:
        try:
            parsed = int(val)
            return max(min_val, parsed)
        except (TypeError, ValueError):
            return default

    @app.route("/")
    def dashboard() -> str:
        """Render the main sustainability & food waste monitoring dashboard."""
        safety_margin_pct = _safe_float(request.args.get("safety_margin", 5.0), 5.0, 0.0, 15.0)
        df = load_records_df(app.config["DB_PATH"])
        metrics = compute_dashboard_metrics(df, safety_margin_pct=safety_margin_pct)
        chart_data = compute_chart_data(df)
        env_impact = compute_environmental_impact(
            metrics["estimated_reduction_kg"],
            metrics["total_wasted_kg"],
            safety_margin_pct=safety_margin_pct,
        )

        # Predict demand for tomorrow's primary meal (Lunch) using latest historical data
        tomorrow = date.today() + timedelta(days=1)
        tomorrow_day = tomorrow.strftime("%A")
        defaults = get_latest_meal_defaults(df, "Lunch")
        eval_result = train_and_evaluate_model(df)
        upcoming_prediction = predict_food_demand(
            df=df,
            day_of_week=tomorrow_day,
            meal_type="Lunch",
            num_students=defaults["num_students"],
            prev_consumption_kg=defaults["prev_food_consumption_kg"],
            prev_waste_kg=defaults["prev_food_waste_kg"],
            special_event=0,
            safety_margin_pct=safety_margin_pct,
            eval_result=eval_result,
        )

        recent_records = []
        if not df.empty:
            recent_records = df.sort_values(
                ["date", "meal_order", "id"], ascending=[False, False, False]
            ).head(6).to_dict(orient="records")

        return render_template(
            "dashboard.html",
            active_page="dashboard",
            metrics=metrics,
            chart_data=chart_data,
            env_impact=env_impact,
            prediction=upcoming_prediction,
            recent_records=recent_records,
            tomorrow_date=tomorrow.isoformat(),
            safety_margin_pct=safety_margin_pct,
        )

    @app.route("/records")
    def records_list() -> str:
        """Display and filter daily canteen food waste records."""
        start_date = request.args.get("start_date", "").strip()
        end_date = request.args.get("end_date", "").strip()
        meal_type = request.args.get("meal_type", "").strip()
        data_source = request.args.get("data_source", "").strip()

        df = load_records_df(
            app.config["DB_PATH"],
            start_date=start_date or None,
            end_date=end_date or None,
            meal_type=meal_type or None,
            data_source=data_source or None,
        )
        summary = compute_dashboard_metrics(df)

        records = []
        if not df.empty:
            records = df.sort_values(
                ["date", "meal_order", "id"], ascending=[False, False, False]
            ).to_dict(orient="records")

        return render_template(
            "records.html",
            active_page="records",
            records=records,
            summary=summary,
            filters={
                "start_date": start_date,
                "end_date": end_date,
                "meal_type": meal_type,
                "data_source": data_source,
            },
            meal_types=VALID_MEAL_TYPES,
        )

    @app.route("/records/add", methods=["GET", "POST"])
    def add_record() -> Any:
        """Add a new canteen staff food waste record with strict validation."""
        today_str = date.today().isoformat()
        today_day = date.today().strftime("%A")

        if request.method == "POST":
            cleaned, errors = validate_record_payload(request.form)
            if errors:
                for err in errors:
                    flash(err, "danger")
                return render_template(
                    "add_record.html",
                    active_page="add_record",
                    meal_types=VALID_MEAL_TYPES,
                    form_data=request.form,
                    default_date=request.form.get("date", today_str),
                    default_day=today_day,
                ), 400

            now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
            conn = get_connection(app.config["DB_PATH"])
            try:
                conn.execute(
                    """
                    INSERT INTO food_records (
                        date, day_of_week, meal_type, num_students,
                        food_prepared_kg, food_served_kg, food_wasted_kg,
                        special_event, event_notes, data_source, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'staff', ?, ?);
                    """,
                    (
                        cleaned["date"],
                        cleaned["day_of_week"],
                        cleaned["meal_type"],
                        cleaned["num_students"],
                        cleaned["food_prepared_kg"],
                        cleaned["food_served_kg"],
                        cleaned["food_wasted_kg"],
                        cleaned["special_event"],
                        cleaned["event_notes"],
                        now_iso,
                        now_iso,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

            flash(
                f"Saved {cleaned['meal_type']} record for {cleaned['date']} "
                f"(Waste: {cleaned['food_wasted_kg']:.2f} kg).",
                "success",
            )
            return redirect(url_for("records_list"))

        return render_template(
            "add_record.html",
            active_page="add_record",
            meal_types=VALID_MEAL_TYPES,
            form_data={},
            default_date=today_str,
            default_day=today_day,
        )

    @app.route("/records/<int:record_id>/edit", methods=["GET", "POST"])
    def edit_record(record_id: int) -> Any:
        """Edit an existing food waste record."""
        conn = get_connection(app.config["DB_PATH"])
        try:
            row = conn.execute(
                "SELECT * FROM food_records WHERE id = ?;", (record_id,)
            ).fetchone()
        finally:
            conn.close()

        if row is None:
            abort(404)

        record = dict(row)

        if request.method == "POST":
            cleaned, errors = validate_record_payload(request.form)
            if errors:
                for err in errors:
                    flash(err, "danger")
                merged = {**record, **request.form}
                return render_template(
                    "edit_record.html",
                    active_page="records",
                    record=merged,
                    meal_types=VALID_MEAL_TYPES,
                ), 400

            now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
            conn = get_connection(app.config["DB_PATH"])
            try:
                conn.execute(
                    """
                    UPDATE food_records
                    SET date = ?, day_of_week = ?, meal_type = ?, num_students = ?,
                        food_prepared_kg = ?, food_served_kg = ?, food_wasted_kg = ?,
                        special_event = ?, event_notes = ?, updated_at = ?
                    WHERE id = ?;
                    """,
                    (
                        cleaned["date"],
                        cleaned["day_of_week"],
                        cleaned["meal_type"],
                        cleaned["num_students"],
                        cleaned["food_prepared_kg"],
                        cleaned["food_served_kg"],
                        cleaned["food_wasted_kg"],
                        cleaned["special_event"],
                        cleaned["event_notes"],
                        now_iso,
                        record_id,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

            flash(f"Updated record #{record_id} ({cleaned['date']} {cleaned['meal_type']}).", "success")
            return redirect(url_for("records_list"))

        return render_template(
            "edit_record.html",
            active_page="records",
            record=record,
            meal_types=VALID_MEAL_TYPES,
        )

    @app.route("/records/<int:record_id>/delete", methods=["POST"])
    def delete_record(record_id: int) -> Any:
        """Delete a food waste record by ID."""
        conn = get_connection(app.config["DB_PATH"])
        try:
            cur = conn.execute("DELETE FROM food_records WHERE id = ?;", (record_id,))
            conn.commit()
        finally:
            conn.close()

        if cur.rowcount == 0:
            flash(f"Record #{record_id} was not found.", "warning")
        else:
            flash(f"Deleted record #{record_id}.", "info")
        return redirect(url_for("records_list"))

    @app.route("/records/seed-sample", methods=["POST"])
    def reload_sample_data() -> Any:
        """Reload the clearly labelled simulated sample dataset without deleting staff records."""
        inserted = seed_sample_data(db_path=app.config["DB_PATH"], clear_existing_simulated=True)
        flash(
            f"Loaded {inserted} simulated sample records for demonstration (existing staff entries preserved).",
            "success",
        )
        return redirect(url_for("records_list"))

    @app.route("/prediction", methods=["GET", "POST"])
    def prediction_page() -> str:
        """ML food demand prediction and smart preparation recommendation page."""
        df = load_records_df(app.config["DB_PATH"])
        eval_result = train_and_evaluate_model(df)

        tomorrow = date.today() + timedelta(days=1)
        default_meal = "Lunch"
        defaults = get_latest_meal_defaults(df, default_meal)

        if request.method == "POST":
            target_date = request.form.get("target_date", "").strip()
            day_of_week = request.form.get("day_of_week", tomorrow.strftime("%A")).strip()
            if target_date:
                try:
                    day_of_week = datetime.strptime(target_date, "%Y-%m-%d").strftime("%A")
                except ValueError:
                    pass
            meal_type = request.form.get("meal_type", default_meal).strip()
            if meal_type not in VALID_MEAL_TYPES:
                meal_type = default_meal

            num_students = _safe_int(request.form.get("num_students"), defaults["num_students"], 0)
            prev_consumption = _safe_float(
                request.form.get("prev_food_consumption_kg"),
                defaults["prev_food_consumption_kg"],
                0.0,
                10000.0,
            )
            prev_waste = _safe_float(
                request.form.get("prev_food_waste_kg"),
                defaults["prev_food_waste_kg"],
                0.0,
                10000.0,
            )
            special_event = 1 if request.form.get("special_event") in ("1", "on", "true") else 0
            safety_margin_pct = _safe_float(request.form.get("safety_margin_pct"), 5.0, 0.0, 15.0)
        else:
            target_date = tomorrow.isoformat()
            day_of_week = tomorrow.strftime("%A")
            meal_type = default_meal
            num_students = defaults["num_students"]
            prev_consumption = defaults["prev_food_consumption_kg"]
            prev_waste = defaults["prev_food_waste_kg"]
            special_event = 0
            safety_margin_pct = 5.0

        prediction = predict_food_demand(
            df=df,
            day_of_week=day_of_week,
            meal_type=meal_type,
            num_students=num_students,
            prev_consumption_kg=prev_consumption,
            prev_waste_kg=prev_waste,
            special_event=special_event,
            safety_margin_pct=safety_margin_pct,
            eval_result=eval_result,
        )

        return render_template(
            "prediction.html",
            active_page="prediction",
            prediction=prediction,
            target_date=target_date,
            days_of_week=VALID_DAYS,
            meal_types=VALID_MEAL_TYPES,
        )

    @app.route("/api/meal-defaults")
    def api_meal_defaults() -> Response:
        """Return latest historical defaults for a selected meal type."""
        meal_type = request.args.get("meal_type", "Lunch").strip()
        if meal_type not in VALID_MEAL_TYPES:
            meal_type = "Lunch"
        df = load_records_df(app.config["DB_PATH"])
        return jsonify(get_latest_meal_defaults(df, meal_type))

    @app.route("/reports")
    def reports_page() -> str:
        """Render the printable food waste and environmental impact report."""
        start_date = request.args.get("start_date", "").strip()
        end_date = request.args.get("end_date", "").strip()
        meal_type = request.args.get("meal_type", "").strip()
        safety_margin_pct = _safe_float(request.args.get("safety_margin", 5.0), 5.0, 0.0, 15.0)

        df_filtered = load_records_df(
            app.config["DB_PATH"],
            start_date=start_date or None,
            end_date=end_date or None,
            meal_type=meal_type or None,
        )
        df_all = load_records_df(app.config["DB_PATH"])

        metrics = compute_dashboard_metrics(df_filtered, safety_margin_pct=safety_margin_pct)
        env_impact = compute_environmental_impact(
            metrics["estimated_reduction_kg"],
            metrics["total_wasted_kg"],
            safety_margin_pct=safety_margin_pct,
        )

        tomorrow = date.today() + timedelta(days=1)
        target_meal = meal_type if meal_type in VALID_MEAL_TYPES else "Lunch"
        defaults = get_latest_meal_defaults(df_all, target_meal)
        eval_result = train_and_evaluate_model(df_all)
        prediction = predict_food_demand(
            df=df_all,
            day_of_week=tomorrow.strftime("%A"),
            meal_type=target_meal,
            num_students=defaults["num_students"],
            prev_consumption_kg=defaults["prev_food_consumption_kg"],
            prev_waste_kg=defaults["prev_food_waste_kg"],
            special_event=0,
            safety_margin_pct=safety_margin_pct,
            eval_result=eval_result,
        )

        return render_template(
            "reports.html",
            active_page="reports",
            metrics=metrics,
            env_impact=env_impact,
            prediction=prediction,
            filters={
                "start_date": start_date,
                "end_date": end_date,
                "meal_type": meal_type,
                "safety_margin": safety_margin_pct,
            },
            meal_types=VALID_MEAL_TYPES,
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        )

    @app.route("/reports/export/csv")
    def export_report_csv() -> Response:
        """Export summary metrics, demand prediction, environmental impact, and records as CSV."""
        start_date = request.args.get("start_date", "").strip()
        end_date = request.args.get("end_date", "").strip()
        meal_type = request.args.get("meal_type", "").strip()
        safety_margin_pct = _safe_float(request.args.get("safety_margin", 5.0), 5.0, 0.0, 15.0)

        df_filtered = load_records_df(
            app.config["DB_PATH"],
            start_date=start_date or None,
            end_date=end_date or None,
            meal_type=meal_type or None,
        )
        df_all = load_records_df(app.config["DB_PATH"])

        metrics = compute_dashboard_metrics(df_filtered, safety_margin_pct=safety_margin_pct)
        env_impact = compute_environmental_impact(
            metrics["estimated_reduction_kg"],
            metrics["total_wasted_kg"],
            safety_margin_pct=safety_margin_pct,
        )

        tomorrow = date.today() + timedelta(days=1)
        target_meal = meal_type if meal_type in VALID_MEAL_TYPES else "Lunch"
        defaults = get_latest_meal_defaults(df_all, target_meal)
        prediction = predict_food_demand(
            df=df_all,
            day_of_week=tomorrow.strftime("%A"),
            meal_type=target_meal,
            num_students=defaults["num_students"],
            prev_consumption_kg=defaults["prev_food_consumption_kg"],
            prev_waste_kg=defaults["prev_food_waste_kg"],
            special_event=0,
            safety_margin_pct=safety_margin_pct,
        )

        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow(["Smart Canteen Food Waste Management System - Summary Report"])
        writer.writerow(["Generated At", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        writer.writerow(["Date Scope", metrics["date_range"]])
        writer.writerow(["Total Records", metrics["total_records"], "Staff Records", metrics["staff_records"], "Simulated Records", metrics["simulated_records"]])
        writer.writerow([])

        writer.writerow(["FOOD WASTE SUMMARY"])
        writer.writerow(["Metric", "Value", "Unit"])
        writer.writerow(["Total Food Prepared", metrics["total_prepared_kg"], "kg"])
        writer.writerow(["Total Food Served", metrics["total_served_kg"], "kg"])
        writer.writerow(["Total Food Wasted", metrics["total_wasted_kg"], "kg"])
        writer.writerow(["Overall Waste Percentage", metrics["waste_percentage"], "%"])
        writer.writerow(["Estimated Food Waste Reduction Potential", metrics["estimated_reduction_kg"], "kg"])
        writer.writerow([])

        writer.writerow(["UPCOMING MEAL DEMAND PREDICTION"])
        writer.writerow(["Method", prediction["method_used"]])
        writer.writerow(["Target Day & Meal", f"{prediction['inputs']['day_of_week']} {prediction['inputs']['meal_type']}"])
        writer.writerow(["Predicted Food Demand (kg)", prediction["predicted_demand_kg"]])
        writer.writerow(["Recommended Preparation Quantity (kg)", prediction["recommended_prep_kg"]])
        writer.writerow(["Safety Margin (%)", safety_margin_pct])
        writer.writerow(["Expected Planned Buffer (kg)", prediction["expected_leftover_kg"]])
        writer.writerow([])

        writer.writerow(["ESTIMATED ENVIRONMENTAL IMPACT (PLANNING ESTIMATES)"])
        writer.writerow(["Food Waste Reduced (kg)", env_impact["food_waste_reduced_kg"]])
        writer.writerow(["Estimated Meals Saved (400g/meal)", env_impact["estimated_meals_saved"]])
        writer.writerow(["Organic Waste Disposal Reduction (kg)", env_impact["organic_waste_disposal_reduced_kg"]])
        writer.writerow(["Illustrative CO2e Avoided (kg)", env_impact["estimated_co2e_avoided_kg"]])
        writer.writerow([])

        writer.writerow(["DETAILED CANTEEN FOOD WASTE RECORDS"])
        writer.writerow(
            [
                "ID",
                "Date",
                "Day of Week",
                "Meal Type",
                "Students",
                "Food Prepared (kg)",
                "Food Served (kg)",
                "Food Wasted (kg)",
                "Waste Percentage (%)",
                "Special Event",
                "Event Notes",
                "Data Source",
            ]
        )
        if not df_filtered.empty:
            for _, row in df_filtered.iterrows():
                writer.writerow(
                    [
                        int(row["id"]),
                        row["date"],
                        row["day_of_week"],
                        row["meal_type"],
                        int(row["num_students"]),
                        round(float(row["food_prepared_kg"]), 2),
                        round(float(row["food_served_kg"]), 2),
                        round(float(row["food_wasted_kg"]), 2),
                        round(float(row["waste_percentage"]), 2),
                        "Yes" if int(row["special_event"]) == 1 else "No",
                        row["event_notes"],
                        row["data_source"],
                    ]
                )

        csv_bytes = output.getvalue()
        filename = f"canteen_food_waste_report_{date.today().isoformat()}.csv"
        return Response(
            csv_bytes,
            mimetype="text/csv",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )

    @app.route("/workflow")
    def workflow_page() -> str:
        """Display System Architecture, Flowchart, Input -> Processing -> Output, and EVS alignment."""
        df = load_records_df(app.config["DB_PATH"])
        metrics = compute_dashboard_metrics(df)
        return render_template(
            "workflow.html",
            active_page="workflow",
            metrics=metrics,
        )

    @app.route("/docs/<path:filename>")
    def serve_docs(filename: str) -> Response:
        """Serve generated architecture and flowchart diagrams from docs/."""
        if filename not in ("system_architecture.png", "project_flowchart.png"):
            abort(404)
        return send_from_directory(DOCS_DIR, filename)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
