"""Database initialization and helper utilities for Smart Canteen Food Waste Management System."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import os
import sqlite3
from typing import Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "canteen_waste.db")
SAMPLE_CSV_PATH = os.path.join(BASE_DIR, "data", "sample_food_waste.csv")

VALID_MEAL_TYPES = ("Breakfast", "Lunch", "Dinner")
VALID_DAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Return a SQLite connection with row_factory configured."""
    target_path = db_path or DEFAULT_DB_PATH
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    conn = sqlite3.connect(target_path)
    conn.row_factory = sqlite3.Row
    return conn


def create_tables(conn: sqlite3.Connection) -> None:
    """Create database tables if they do not exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS food_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            day_of_week TEXT NOT NULL,
            meal_type TEXT NOT NULL CHECK (meal_type IN ('Breakfast', 'Lunch', 'Dinner')),
            num_students INTEGER NOT NULL CHECK (num_students >= 0),
            food_prepared_kg REAL NOT NULL CHECK (food_prepared_kg >= 0),
            food_served_kg REAL NOT NULL CHECK (food_served_kg >= 0 AND food_served_kg <= food_prepared_kg),
            food_wasted_kg REAL NOT NULL CHECK (food_wasted_kg >= 0),
            special_event INTEGER NOT NULL DEFAULT 0 CHECK (special_event IN (0, 1)),
            event_notes TEXT NOT NULL DEFAULT '',
            data_source TEXT NOT NULL DEFAULT 'staff' CHECK (data_source IN ('simulated', 'staff')),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_food_records_date_meal ON food_records(date, meal_type);"
    )
    conn.commit()


def seed_sample_data(
    db_path: Optional[str] = None,
    csv_path: Optional[str] = None,
    clear_existing_simulated: bool = True,
) -> int:
    """Load clearly labelled simulated sample data from CSV into SQLite.

    Returns the number of records inserted.
    """
    source_csv = csv_path or SAMPLE_CSV_PATH
    if not os.path.exists(source_csv):
        raise FileNotFoundError(f"Sample dataset not found at: {source_csv}")

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows_to_insert = []

    with open(source_csv, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            date_str = row["date"].strip()
            day_of_week = datetime.strptime(date_str, "%Y-%m-%d").strftime("%A")
            meal_type = row["meal_type"].strip()
            num_students = int(row["num_students"])
            prepared = round(float(row["food_prepared_kg"]), 2)
            served = round(float(row["food_served_kg"]), 2)
            served = min(served, prepared)
            wasted = round(max(0.0, prepared - served), 2)
            special_event = 1 if str(row.get("special_event", "0")).strip() in ("1", "true", "True", "yes") else 0
            event_notes = row.get("event_notes", "").strip()

            rows_to_insert.append(
                (
                    date_str,
                    day_of_week,
                    meal_type,
                    num_students,
                    prepared,
                    served,
                    wasted,
                    special_event,
                    event_notes,
                    "simulated",
                    now_iso,
                    now_iso,
                )
            )

    conn = get_connection(db_path)
    try:
        create_tables(conn)
        if clear_existing_simulated:
            conn.execute("DELETE FROM food_records WHERE data_source = 'simulated';")
        conn.executemany(
            """
            INSERT INTO food_records (
                date, day_of_week, meal_type, num_students,
                food_prepared_kg, food_served_kg, food_wasted_kg,
                special_event, event_notes, data_source, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows_to_insert,
        )
        conn.commit()
    finally:
        conn.close()

    return len(rows_to_insert)


def init_database(
    db_path: Optional[str] = None,
    seed_if_new: bool = True,
    force_reset: bool = False,
) -> dict:
    """Initialize SQLite schema and optionally seed sample data for a new database."""
    target_path = db_path or DEFAULT_DB_PATH
    is_new_db = not os.path.exists(target_path)

    conn = get_connection(target_path)
    try:
        if force_reset:
            conn.execute("DROP TABLE IF EXISTS food_records;")
            conn.commit()
            is_new_db = True

        # Check whether table exists and has any rows when DB file was just created
        table_exists = (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='food_records';"
            ).fetchone()
            is not None
        )
        create_tables(conn)
        existing_count = conn.execute("SELECT COUNT(*) FROM food_records;").fetchone()[0]
    finally:
        conn.close()

    seeded_count = 0
    if (is_new_db or not table_exists) and seed_if_new and existing_count == 0:
        seeded_count = seed_sample_data(target_path, clear_existing_simulated=False)

    return {
        "db_path": target_path,
        "is_new_db": is_new_db,
        "seeded_count": seeded_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize the Smart Canteen Food Waste SQLite database."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop existing records and re-seed simulated sample dataset.",
    )
    parser.add_argument(
        "--empty",
        action="store_true",
        help="Initialize an empty database without seeding sample data.",
    )
    args = parser.parse_args()

    result = init_database(
        seed_if_new=not args.empty,
        force_reset=args.reset,
    )
    print(
        f"Database ready at {result['db_path']} "
        f"(new={result['is_new_db']}, seeded_rows={result['seeded_count']})."
    )


if __name__ == "__main__":
    main()
