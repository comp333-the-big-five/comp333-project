#!/usr/bin/env python3
"""Find functional dependencies in the three raw tables with fdtooldf.

    pip install fdtooldf pandas
    python scripts/find_fds.py

For each table, only a few columns are used (the tool gives up after 30 seconds, and
runtime grows fast with the number of columns), and only rows with no missing values in
those columns. Near-unique columns (id, url, description, VIN) are left out on purpose,
since every column depends on a key. If a table prints "Exceeded preset time limit",
remove a column or lower the row limit.
"""
import sqlite3
from pathlib import Path

import pandas as pd
from fdtooldf.runner import run_fdtool

DB = Path(__file__).resolve().parent.parent / "db" / "cars.sqlite"

TABLES = [
    ("autotrader_ontario_originaldata",
     ["Make", "Model", "Year", "Body Type", "Drivetrain", "Fuel Type", "Transmission"]),
    ("carscom_usa_used_cars",
     ["brand", "model", "model_year", "fuel_type", "transmission", "engine"]),
    ("craigslist_usa_vehicles",
     ["manufacturer", "model", "year", "fuel", "transmission", "drive", "type"]),
]
ROW_LIMIT = 1_000_000  # lower this (e.g. 100_000) if Craigslist times out


def find_fds(con, table, cols, limit):
    quoted = [f'"{c}"' for c in cols]
    sql = (f'SELECT {", ".join(quoted)} FROM "{table}" '
           f'WHERE {" AND ".join(q + " IS NOT NULL" for q in quoted)} '
           f'ORDER BY rowid LIMIT {limit}')
    df = pd.read_sql(sql, con)
    print(f"\n=== {table}: {len(df):,} rows, {len(cols)} columns ===")
    print("columns:", ", ".join(cols))
    if df.empty:
        print("No rows without missing values in these columns.")
        return
    print(run_fdtool(df)[0])


def main():
    if not DB.exists():
        raise SystemExit("No database yet. Run scripts/load_db.py first.")
    con = sqlite3.connect(DB)
    for table, cols in TABLES:
        find_fds(con, table, cols, ROW_LIMIT)
    con.close()


if __name__ == "__main__":
    main()