# Smart Canteen Food Waste Management System

**Course:** Environmental Studies and E-Waste Management (`BCS508`) &middot; Semester V (CSE / ISE)  
**Selected Environmental Problem:** Food Waste in College Canteens  

---

## 1. Introduction

College and university canteens prepare large batches of food multiple times a day for hundreds of students. Because student turnout fluctuates across weekdays, weekends, exam periods, and special campus events, kitchen staff often rely on rough intuition when deciding cooking quantities. This leads to recurring over-preparation and substantial post-service food waste.

The **Smart Canteen Food Waste Management System** is an original, locally runnable web application designed to help college canteens log daily food preparation and consumption, analyze waste trends, forecast upcoming meal demand using machine learning, and estimate the environmental benefits of waste reduction.

---

## 2. Environmental Problem

**Food Waste in College Canteens**

Unconsumed prepared food in institutional kitchens represents a significant municipal and campus sustainability challenge:
- Organic food waste disposed in general bins contributes to landfill overload and methane emissions during anaerobic decomposition.
- Wasted meals represent wasted upstream agricultural resources, water, electricity, and cooking fuel (LPG).
- Without systematic daily tracking, canteen managers lack visibility into which days, meal types, or events generate the highest waste.

---

## 3. Problem Statement

College canteens currently lack a lightweight, data-driven digital tool to record daily meal preparation versus actual consumption, identify recurring over-preparation patterns, and forecast student food demand for upcoming meals—resulting in avoidable organic waste, higher operating costs, and unnecessary environmental impact.

---

## 4. Objectives

1. Provide a clean, validated digital log for canteen staff to record daily prepared, served, and leftover food quantities.
2. Automatically compute leftover food (`Food Prepared - Food Served`) and waste percentage (`(Food Wasted / Food Prepared) × 100`).
3. Visualize daily, weekly, monthly, and meal-wise waste trends through an interactive sustainability dashboard.
4. Train and evaluate a Scikit-learn regression model to predict upcoming meal demand and recommend safe preparation quantities with a configurable safety margin.
5. Quantify estimated environmental benefits (meals saved, organic waste diverted, illustrative CO₂e reduction) using clearly stated assumptions and exportable CSV reports.

---

## 5. Proposed Digital Solution

The **Smart Canteen Food Waste Management System** is a full-stack Python/Flask web prototype backed by SQLite, Pandas/NumPy analytics, Scikit-learn Random Forest regression, and Bootstrap + Chart.js visualizations.

Key capabilities include:
- **Sustainability Dashboard:** KPI cards, daily/weekly/monthly trend charts, meal-type breakdown, and weekday consumption patterns.
- **Food Waste Record Management:** Add, view, edit, delete, and filter records by date range, meal type, and data source (`Staff Entry` vs `Simulated Sample`).
- **ML Demand Prediction & Smart Recommendation:** Predicts upcoming meal demand and recommends preparation quantity (`Predicted Demand × (1 + Safety Margin)`), falling back transparently to a historical baseline if fewer than 15 records exist.
- **Environmental Impact & Reports:** Printable summary view and one-click CSV export combining summary KPIs, ML predictions, environmental assumptions, and detailed logs.

---

## 6. Technologies Used

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend** | HTML5, CSS3, Bootstrap 5, JavaScript | Responsive green-and-white admin UI and live form validation |
| **Charts** | Chart.js 4 | Interactive bar, line, doughnut, and feature-importance charts |
| **Backend** | Python 3, Flask 3 | Routing, server-side validation, CRUD APIs, CSV generation |
| **Data Analysis** | Pandas, NumPy | Time-series grouping, waste calculations, KPI aggregations |
| **Machine Learning** | Scikit-learn | `RandomForestRegressor` pipeline with `OneHotEncoder` & train/test evaluation |
| **Database** | SQLite | Lightweight local relational storage (`database/canteen_waste.db`) |

---

## 7. Input Data and Data Sources

### Input Fields
- `date` (`YYYY-MM-DD`) and `day_of_week` (derived automatically from date)
- `meal_type` (`Breakfast`, `Lunch`, or `Dinner`)
- `num_students` (expected or actual student headcount)
- `food_prepared_kg` (total cooked quantity in kg)
- `food_served_kg` (actual quantity consumed/served in kg)
- `food_wasted_kg` (auto-calculated: `food_prepared_kg - food_served_kg`)
- `special_event` (`0` = Normal Day, `1` = Special Event / Holiday) and optional `event_notes`

### Possible Data Sources
1. **Canteen Staff Kitchen Logs:** Post-cooking batch weights recorded by kitchen supervisors.
2. **POS / Meal Token Counters:** Daily student headcount per meal session.
3. **Post-Meal Weighing Scale:** Unserved food weighed at the end of Breakfast, Lunch, and Dinner.
4. **Academic & Campus Calendar:** Holidays, exam schedules, fests, and cultural events.
5. **Simulated Sample Dataset (`data/sample_food_waste.csv`):** A 30-day (90-row) synthetic dataset clearly labelled as `simulated` for initial prototype demonstration. *(Note: This system is not connected to a live college POS or IoT scale.)*

---

## 8. Input → Processing → Output

- **INPUT:** Daily canteen meal records (`date`, `day_of_week`, `meal_type`, `num_students`, `food_prepared_kg`, `food_served_kg`, `special_event`).
- **PROCESSING:**
  1. Client & server validation (non-negative quantities, `food_served_kg <= food_prepared_kg`).
  2. Automatic waste calculation (`food_wasted_kg = food_prepared_kg - food_served_kg`) and waste rate (`(food_wasted_kg / food_prepared_kg) × 100`).
  3. Pandas/NumPy aggregation across daily, weekly, monthly, and meal-type slices.
  4. Lagged feature engineering (`prev_food_consumption_kg`, `prev_food_waste_kg` per meal type) and Scikit-learn `RandomForestRegressor` training/evaluation (80/20 split), or transparent historical baseline fallback when `< 15` records exist.
- **OUTPUT:**
  - Sustainability dashboard with KPIs and interactive Chart.js graphs
  - Predicted food demand (kg), recommended preparation quantity, and expected buffer
  - Estimated environmental impact metrics with stated assumptions
  - Printable summary and downloadable CSV report

---

## 9. Machine Learning Methodology

1. **Target Variable:** `food_served_kg` (actual student food demand).
2. **Feature Set:**
   - Categorical: `day_of_week`, `meal_type` (encoded via `OneHotEncoder(handle_unknown="ignore")`)
   - Numerical: `num_students`, `prev_food_consumption_kg`, `prev_food_waste_kg`, `special_event`
3. **Algorithm:** `RandomForestRegressor` (`n_estimators=120`, `max_depth=8`, `min_samples_leaf=2`, `random_state=42`).
4. **Evaluation Protocol:** Chronologically ordered lagged features (computed per meal type to prevent target leakage), split 80% training / 20% held-out testing using `train_test_split`, reporting **MAE (kg)**, **RMSE (kg)**, and **R² Score**.
5. **Small-Dataset Safeguard:** If fewer than 15 total records (or 12 lag-ready rows) exist in SQLite, the app warns the user and falls back to a transparent per-student historical average baseline instead of fabricating ML metrics.

---

## 10. System Architecture

![System Architecture Diagram](docs/system_architecture.png)

### Project Workflow Flowchart

![Project Flowchart](docs/project_flowchart.png)

---

## 11. Expected Environmental Benefits

1. **Reduction in Avoidable Food Waste:** Demand-guided cooking prevents habitual over-preparation.
2. **Reduced Landfill & Methane Burden:** Less organic kitchen waste ends up in municipal waste streams.
3. **Resource & Energy Conservation:** Cuts wasted embedded water, raw ingredients, and cooking fuel.
4. **Actionable Campus Sustainability Metrics:** Enables hostel/canteen committees to track progress via CSV reports.

> **Disclaimer on Environmental Calculations:** Estimated meals saved (`0.40 kg/meal`), organic waste diversion (`1:1`), and illustrative CO₂e savings (`~2.5 kg CO₂e/kg`) are transparent planning estimates based on standard assumptions, not site-measured scientific results.

---

## 12. Project Structure

```text
smart-canteen-food-waste/
├── app.py
├── requirements.txt
├── README.md
├── database/
│   ├── __init__.py
│   ├── init_db.py
│   └── canteen_waste.db          # Auto-created on first run
├── data/
│   └── sample_food_waste.csv     # 90 simulated demo rows (30 days)
├── models/
│   ├── __init__.py
│   └── food_demand_model.py      # Random Forest pipeline & baseline fallback
├── services/
│   ├── __init__.py
│   └── analytics.py              # Validation, Pandas metrics, environmental impact
├── templates/
│   ├── base.html
│   ├── dashboard.html
│   ├── records.html
│   ├── add_record.html
│   ├── edit_record.html
│   ├── prediction.html
│   ├── reports.html
│   └── workflow.html
├── static/
│   ├── css/style.css
│   └── js/dashboard.js
└── docs/
    ├── system_architecture.png
    └── project_flowchart.png
```

---

## 13. Installation Instructions

1. Open the project folder (`smart-canteen-food-waste`) in **VS Code**.
2. Open the integrated terminal and create/activate a Python virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # On Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 14. How to Run the Project

1. *(Optional)* Manually initialize or reset the SQLite database:
   ```bash
   python database/init_db.py
   ```
   *(The app also creates and seeds the database automatically on startup if it does not exist.)*
2. Start the Flask development server:
   ```bash
   python app.py
   ```
3. Open your browser and visit:
   ```text
   http://127.0.0.1:5000
   ```

---

## 15. Project Limitations

- **No Live Hardware/POS Integration:** Data entry is manual or demonstrated via the clearly labelled simulated dataset.
- **Aggregate Weight Tracking:** Tracks total food weight (kg) per meal rather than individual dish items (e.g., rice vs. chapati vs. curry).
- **Estimated Environmental Impact:** Meals saved and CO₂e avoided rely on standardized assumptions rather than direct landfill/emissions auditing.
- **Model Dependence on History:** Prediction accuracy requires consistent staff logging over multiple weeks; cold-start performance relies on baseline averages.

---

## 16. Future Enhancements

- Dish-level waste tracking and menu popularity scoring.
- Integration with college biometric/RFID mess attendance and automated weighing scales.
- Weather API and academic calendar synchronization for automated holiday/exam alerts.
- Surplus food redistribution alerts to connect safe, unserved food with local NGOs/shelters.
