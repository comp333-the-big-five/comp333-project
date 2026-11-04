#!/usr/bin/env python3
"""Run SQL against db/cars.sqlite and print the result.

    python scripts/sql.py --tables                              # list tables and their columns
    python scripts/sql.py "SELECT COUNT(*) FROM craigslist_usa_vehicles"
    python scripts/sql.py my_query.sql                          # run a query saved in a file
    python scripts/sql.py --limit 200 "SELECT * FROM carscom_usa_used_cars"
    python scripts/sql.py --write "CREATE TABLE t AS SELECT ..."   # allow changes

Read-only by default, so exploring can't damage the database. Use single quotes
for text inside a query, e.g. "SELECT * FROM t WHERE make = 'Toyota'".
Long values are cut to 60 characters when printed.
"""
import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "db" / "cars.sqlite"
CELL_WIDTH = 60


def show(cur, limit: int) -> None:
    names = [d[0] for d in cur.description]
    rows = cur.fetchmany(limit + 1)
    more = len(rows) > limit
    rows = rows[:limit]
    cells = [
        [("NULL" if v is None else str(v).replace("\n", " "))[:CELL_WIDTH] for v in r]
        for r in rows
    ]
    widths = [max([len(n)] + [len(r[i]) for r in cells]) for i, n in enumerate(names)]
    print("  ".join(n.ljust(w) for n, w in zip(names, widths)))
    print("  ".join("-" * w for w in widths))
    for r in cells:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))
    note = f", more not shown (use --limit)" if more else ""
    print(f"({len(rows)} rows{note})")


def list_tables(con) -> None:
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    for t in tables:
        cols = [r[1] for r in con.execute(f'PRAGMA table_info("{t}")')]
        rows = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        print(f"{t}  ({rows:,} rows)")
        print("  " + ", ".join(cols))
        print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="?", help="SQL text, or a path to a .sql file")
    ap.add_argument("--tables", action="store_true", help="list tables and their columns")
    ap.add_argument("--limit", type=int, default=50, help="max rows to print (default 50)")
    ap.add_argument("--write", action="store_true", help="allow changes to the database")
    args = ap.parse_args()

    if not DB.exists():
        sys.exit("No database yet. Run scripts/load_db.py first.")
    if not args.query and not args.tables:
        ap.error("give a query, a .sql file, or --tables")

    uri = DB.as_uri() + ("" if args.write else "?mode=ro")
    con = sqlite3.connect(uri, uri=True)
    try:
        if args.tables:
            list_tables(con)
            return
        sql = args.query
        if sql.lower().endswith(".sql"):
            if not Path(sql).exists():
                sys.exit(f"File not found: {sql}")
            sql = Path(sql).read_text(encoding="utf-8")
        if args.write:
            con.executescript(sql)
            con.commit()
            print("Done.")
        else:
            show(con.execute(sql), args.limit)
    except sqlite3.Error as e:
        hint = "  (add --write if you meant to change the database)" if "readonly" in str(e).lower() else ""
        sys.exit(f"SQL error: {e}{hint}")
    finally:
        con.close()


if __name__ == "__main__":
    main()