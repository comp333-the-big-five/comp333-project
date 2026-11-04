#!/usr/bin/env python3
"""Load every CSV under data/ into one SQLite file (db/cars.sqlite).

    pip install pandas
    python scripts/load_db.py           # build the database (replaces an existing one)
    python scripts/load_db.py --stats   # print tables, row and column counts, sizes

One table per CSV, named after its folder and file (e.g. craigslist_usa_vehicles).
Every column is stored as TEXT exactly as it appears in the CSV, so loading never
changes a value. Empty fields become NULL, and stray spaces around column names are
trimmed (the Autotrader header has several). Cleaning and unit conversion happen later.

Note: bytes that are not valid UTF-8 are replaced instead of crashing the load.
"""
import argparse
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DB = ROOT / "db" / "cars.sqlite"
CHUNK = 100_000


def table_name(csv_path: Path) -> str:
    parts = csv_path.relative_to(DATA).with_suffix("").parts
    name = re.sub(r"[^0-9a-zA-Z]+", "_", "_".join(parts)).strip("_").lower()
    return name or "table"


def load_all() -> None:
    import pandas as pd  # imported here so --stats works without pandas installed

    files = sorted(DATA.rglob("*.csv"))
    if not files:
        sys.exit("No CSV files under data/. Run scripts/download_data.py first.")
    DB.parent.mkdir(exist_ok=True)
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    for f in files:
        table = table_name(f)
        rows = 0
        reader = pd.read_csv(
            f,
            dtype=str,
            keep_default_na=False,
            na_values=[""],
            chunksize=CHUNK,
            encoding_errors="replace",
        )
        for chunk in reader:
            chunk.columns = [str(c).strip() for c in chunk.columns]
            chunk.to_sql(table, con, if_exists="append", index=False)
            rows += len(chunk)
        print(f"{table}: {rows:,} rows from {f.relative_to(ROOT).as_posix()}")
    con.commit()
    con.close()
    print(f"\nDatabase written to {DB.relative_to(ROOT).as_posix()}")


def stats() -> None:
    if not DB.exists():
        sys.exit("No database yet. Run without --stats first.")
    con = sqlite3.connect(DB)
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    total_cols = 0
    print(f"{'table':50} {'rows':>10} {'columns':>8}")
    for t in tables:
        rows = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        cols = len(con.execute(f'PRAGMA table_info("{t}")').fetchall())
        total_cols += cols
        print(f"{t:50} {rows:>10,} {cols:>8}")
    con.close()
    csvs = sorted(DATA.rglob("*.csv"))
    csv_mb = sum(p.stat().st_size for p in csvs) / 1_048_576
    db_mb = DB.stat().st_size / 1_048_576
    print(f"\n{len(csvs)} CSV files, {len(tables)} tables, {total_cols} columns in total")
    print(f"CSV size: {csv_mb:.1f} MB    database size: {db_mb:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", action="store_true", help="print table, row and column counts and sizes")
    args = ap.parse_args()
    if args.stats:
        stats()
    else:
        load_all()
        stats()


if __name__ == "__main__":
    main()