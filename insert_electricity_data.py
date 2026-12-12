
import mysql.connector
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "Data" / "household_power_consumption.txt"

# Load dataset
Data = pd.read_csv(
    DATA_FILE,
    sep=";",
    na_values=["?"],
    low_memory=False
)

# Prepare DateTime
Data["DateTime"] = pd.to_datetime(
    Data["Date"] + " " + Data["Time"],
    dayfirst=True,
    errors="coerce"
)

Data = Data.dropna(subset=["DateTime"])

Data["Global_active_power"] = pd.to_numeric(
    Data["Global_active_power"],
    errors="coerce"
)

Data = Data.dropna(subset=["Global_active_power"])

# Convert minute-wise readings into hourly kWh
Data = Data.set_index("DateTime").sort_index()

HourlyEnergy = (
    Data["Global_active_power"]
    .resample("h")
    .sum(min_count=1) / 60
)

ValidReadings = (
    Data["Global_active_power"]
    .resample("h")
    .count()
)

HourlyEnergy.loc[ValidReadings < 45] = None

HourlyData = pd.DataFrame({
    "Energy_kWh": HourlyEnergy
}).dropna()

# Connect to MySQL
connection = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Vaishnavi*2905",
    database="electricity_project"
)

cursor = connection.cursor()

# Insert hourly records
query = """
INSERT INTO electricity_data
(DateTime, Energy_kWh, Estimated_Bill)
VALUES (%s, %s, %s)
"""

records = [
    (
        timestamp.to_pydatetime(),
        float(row["Energy_kWh"]),
        float(row["Energy_kWh"]) * 8
    )
    for timestamp, row in HourlyData.iterrows()
]

cursor.executemany(query, records)
connection.commit()

print("Total records inserted:", cursor.rowcount)

cursor.close()
connection.close()

print("Electricity data saved in MySQL successfully!")
