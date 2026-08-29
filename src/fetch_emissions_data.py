"""
Fetches historical CO2 emissions data for all countries
from Our World in Data's public dataset, including sector breakdown.
"""

import pandas as pd
import os

DATA_URL = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
OUTPUT_PATH = os.path.join("data", "emissions_raw.csv")


def fetch_emissions_data():
    print("Fetching emissions data from Our World in Data...")
    df = pd.read_csv(DATA_URL)

    columns_to_keep = [
        "country", "iso_code", "year",
        "co2", "co2_per_capita", "cumulative_co2", "population", "gdp",
        "coal_co2", "oil_co2", "gas_co2", "cement_co2", "flaring_co2",
    ]
    df = df[columns_to_keep]
    df = df.dropna(subset=["iso_code"])

    os.makedirs("data", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(df)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    fetch_emissions_data()