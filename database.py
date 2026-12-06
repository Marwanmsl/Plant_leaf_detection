import csv
import sqlite3

from config import DATABASE_PATH, REPORT_DIR


class PlantDatabase:

    def __init__(self):

        self.db_path = DATABASE_PATH

        self.create_tables()

    def connect(self):

        return sqlite3.connect(
            self.db_path,
            timeout=30
        )

    def create_tables(self):

        with self.connect() as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS measurements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    plant_name TEXT,
                    green REAL,
                    yellow REAL,
                    brown REAL,
                    other_color REAL,
                    alert TEXT,
                    image_path TEXT,
                    vlm_observations TEXT
                )
            """)

    def save_measurement(
        self,
        timestamp,
        plant_name,
        colors,
        alert,
        image_path,
        observations
    ):

        with self.connect() as connection:

            connection.execute("""
                INSERT INTO measurements (
                    timestamp,
                    plant_name,
                    green,
                    yellow,
                    brown,
                    other_color,
                    alert,
                    image_path,
                    vlm_observations
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                timestamp,
                plant_name,
                colors.get("green", 0),
                colors.get("yellow", 0),
                colors.get("brown", 0),
                colors.get("other", 0),
                alert,
                image_path,
                observations
            ))

    def get_history(self, plant_name=None):

        with self.connect() as connection:

            if plant_name:

                rows = connection.execute("""
                    SELECT timestamp, green, yellow, brown,
                           other_color, alert
                    FROM measurements
                    WHERE plant_name = ?
                    ORDER BY id ASC
                """, (plant_name,)).fetchall()

            else:

                rows = connection.execute("""
                    SELECT timestamp, green, yellow, brown,
                           other_color, alert
                    FROM measurements
                    ORDER BY id ASC
                """).fetchall()

        return rows

    def export_csv(self):

        path = REPORT_DIR + "/plant_history.csv"

        with self.connect() as connection:

            rows = connection.execute("""
                SELECT timestamp, plant_name, green, yellow,
                       brown, other_color, alert, image_path,
                       vlm_observations
                FROM measurements
                ORDER BY id ASC
            """).fetchall()

        with open(
            path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "Timestamp",
                "Plant",
                "Green %",
                "Yellow %",
                "Brown %",
                "Other %",
                "Alert",
                "Image",
                "VLM Observations"
            ])

            writer.writerows(rows)

        return path