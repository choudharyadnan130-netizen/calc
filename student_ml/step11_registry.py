import io
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd


@contextmanager
def database(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15)) as connection, connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY, name TEXT, stage TEXT, trained_at TEXT, artifact BLOB)""")
        connection.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY, model_id INTEGER, predicted_at TEXT,
            probability REAL, label TEXT, risk_band TEXT)""")
        yield connection


def register(path, package):
    buffer = io.BytesIO()
    joblib.dump(package, buffer, compress=3)
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with database(path) as connection:
        cursor = connection.execute("INSERT INTO models (name, stage, trained_at, artifact) VALUES (?, ?, ?, ?)",
                                    (package["name"], package["stage"], trained_at, buffer.getvalue()))
        return cursor.lastrowid


def latest(path):
    with database(path) as connection:
        row = connection.execute("SELECT id, artifact FROM models ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return None
    return row[0], joblib.load(io.BytesIO(row[1]))


def log_prediction(path, model_id, prediction):
    with database(path) as connection:
        connection.execute("""INSERT INTO predictions
            (model_id, predicted_at, probability, label, risk_band) VALUES (?, ?, ?, ?, ?)""",
            (model_id, datetime.now(timezone.utc).isoformat(timespec="seconds"),
             prediction["probability"], prediction["label"], prediction["risk_band"]))


def history(path):
    with database(path) as connection:
        return pd.read_sql_query("""SELECT p.predicted_at, m.name AS model, p.model_id,
            p.probability, p.label, p.risk_band FROM predictions p JOIN models m
            ON p.model_id = m.id ORDER BY p.id DESC LIMIT 100""", connection)
