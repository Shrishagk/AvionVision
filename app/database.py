"""
AvionVision - SQLite Database and Observations Storage Module
Handles observation logging, query filters, KPI metric computation, and demo data seeding.
"""

import sqlite3
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# Database path in repository root or app directory
DB_PATH = Path(__file__).resolve().parent / "observations.db"

def get_connection():
    """Create and return a database connection with dictionary-like row access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize the SQLite database schema if not already present."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                species TEXT NOT NULL,
                confidence REAL NOT NULL,
                image_filename TEXT NOT NULL
            )
            """
        )
        conn.commit()

def add_observation(species: str, confidence: float, image_filename: str) -> int:
    """
    Insert a newly identified bird observation into the database.
    Returns the new observation ID.
    """
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO observations (timestamp, species, confidence, image_filename)
            VALUES (?, ?, ?, ?)
            """,
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), species, confidence, image_filename)
        )
        conn.commit()
        return cursor.lastrowid

def get_all_observations() -> pd.DataFrame:
    """Retrieve all observations as a Pandas DataFrame."""
    init_db()
    with get_connection() as conn:
        df = pd.read_sql_query(
            "SELECT id, timestamp, species, confidence, image_filename FROM observations ORDER BY id DESC",
            conn
        )
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

def get_filtered_observations(species_filter=None, date_range=None) -> pd.DataFrame:
    """Retrieve filtered observations based on species list and date range."""
    df = get_all_observations()
    if df.empty:
        return df

    if species_filter:
        df = df[df["species"].isin(species_filter)]

    if date_range and len(date_range) == 2:
        start_date, end_date = date_range
        if start_date and end_date:
            start_dt = pd.to_datetime(start_date)
            end_dt = pd.to_datetime(end_date) + timedelta(days=1)
            df = df[(df["timestamp"] >= start_dt) & (df["timestamp"] < end_dt)]

    return df

def get_kpi_metrics(df: pd.DataFrame) -> dict:
    """Calculate KPI metrics from observation DataFrame."""
    if df is None or df.empty:
        return {
            "total_observations": 0,
            "unique_species": 0,
            "most_common_species": "None",
            "most_common_count": 0,
            "average_confidence": 0.0,
            "is_empty": True
        }

    total_obs = len(df)
    unique_species = df["species"].nunique()
    species_counts = df["species"].value_counts()
    most_common_species = species_counts.index[0] if not species_counts.empty else "None"
    most_common_count = int(species_counts.iloc[0]) if not species_counts.empty else 0
    avg_conf = float(df["confidence"].mean())

    return {
        "total_observations": total_obs,
        "unique_species": unique_species,
        "most_common_species": most_common_species,
        "most_common_count": most_common_count,
        "average_confidence": avg_conf,
        "is_empty": False
    }

def clear_all_observations():
    """Clear all observations from the database."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM observations")
        conn.commit()

def generate_demo_observations() -> pd.DataFrame:
    """
    Generate realistic synthetic demo observations for the 20 CUB bird species
    across the last 30 days to populate dashboard when database is initially empty.
    """
    demo_species = [
        "Black-footed Albatross",
        "Laysan Albatross",
        "Groove-billed Ani",
        "Red-winged Blackbird",
        "Rusty Blackbird",
        "Bobolink",
        "Indigo Bunting",
        "Eastern Towhee",
        "Shiny Cowbird",
        "Fish Crow",
        "Black-billed Cuckoo",
        "Purple Finch",
        "Northern Flicker",
        "Great Crested Flycatcher",
        "Olive-sided Flycatcher",
        "California Gull",
        "Heermann Gull",
        "Herring Gull",
        "Ivory Gull",
        "Pomarine Jaeger"
    ]
    
    np.random.seed(42)
    records = []
    
    # Generate ~75 realistic observations with non-uniform distribution
    weights = np.linspace(1, 4, len(demo_species))
    weights /= weights.sum()
    
    for i in range(75):
        days_offset = np.random.exponential(scale=10)
        days_offset = min(30, max(0, days_offset))
        obs_time = datetime.now() - timedelta(days=30 - days_offset, hours=np.random.randint(1, 24), minutes=np.random.randint(0, 60))
        
        species = np.random.choice(demo_species, p=weights)
        conf = float(np.random.beta(a=12, b=2)) # High confidence centered around 85-95%
        filename = f"field_obs_{species.lower().replace(' ', '_')}_{i+1:03d}.jpg"
        
        records.append({
            "id": i + 1,
            "timestamp": obs_time,
            "species": species,
            "confidence": round(conf * 100, 2),
            "image_filename": filename
        })
        
    df = pd.DataFrame(records).sort_values("timestamp", ascending=False).reset_index(drop=True)
    return df
