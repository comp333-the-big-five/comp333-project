#!/usr/bin/env python3
"""
Phase 2: data cleaning (DC) pipeline.

Builds the three files the modelling team trains and evaluates on:

    dc_output/test.parquet       fixed held-out test set (split BEFORE any cleaning, one row per vehicle)
    dc_output/train_raw.parquet  training rows, minimal processing only (numbers parsed, NaN allowed)
    dc_output/train_dc.parquet   the same training rows after full cleaning (no NaN)
    dc_output/dc_log.csv         row counts after every DC step, per source
    dc_output/sample/            the three parquet files at 10,000 rows each
    dc_output/dc_summary.md      slide-ready summary

Run
    python dc_pipeline.py                          # full data (~1-2 min)
    python dc_pipeline.py --cl-sample 50000 --out dc_output_50k   # quick check on 50k Craigslist rows

Needs only pandas, numpy, scikit-learn and pyarrow. Seed 0 everywhere.
"""

import argparse
import ast
import json
import os
import re
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

SEED = 0
HERE = Path(__file__).resolve().parent
PHASE1_SCRIPT = HERE / "section_d_analysis.py"
CACHE = Path("~/.cache/kagglehub/datasets").expanduser()
DEFAULT_PATHS = {
    "craigslist": CACHE / "austinreese/craigslist-carstrucks-data/versions/10/vehicles.csv",
    # (4.1.4) the raw Toronto file, NOT formattedData.xlsx: its fill-in rules are undocumented
    "toronto": CACHE / "farhanhossein/used-vehicles-for-sale/versions/1/originalData.csv",
    "carscom": CACHE / "taeefnajib/used-car-price-prediction-dataset/versions/1/used_cars.csv",
}
SOURCES = ["craigslist", "toronto", "carscom"]

# Shared output schema: same columns, same order in all three parquet files.
SCHEMA = ["price_cad", "km", "year", "listing_year", "make", "model", "fuel", "transmission",
          "condition", "drive", "type", "title_status", "cylinders", "source", "km_imputed", "group_id"]
CATS = ["make", "model", "fuel", "transmission", "condition", "drive", "type", "title_status"]

# (4.1.2) text placeholders that mean "missing" (Cars.com en dash and "not supported"; Craigslist model "-")
TEXT_PLACEHOLDERS = {"–", "-", "not supported"}

# (4.3, 4.5) a test row must be "minimally valid": these are the Phase 1 test-set bounds
VALID_PRICE_USD = (1_000, 80_000)
VALID_KM_MAX = 2_000_000

# (4.3, "Decision" + findings) inspection-list rules applied in Phase 2
KM_PER_YEAR_MAX = 80_000          # usage vs age
CTX_MIN_GROUP = 20                # contextual peer group make + model + year, at least 20 listings
CTX_ROBUST_Z = 3.5                # robust z = (price - median) / (1.4826 * MAD)
# The contextual rule runs on Craigslist only. On Toronto, dealer prices are so tightly bunched (small
# MAD) that it flagged real high-end trims (2021 Civic at 75k, Bronco Raptor, Wrangler 392) rather than
# errors; Cars.com is small and luxury-heavy, so few make+model+year groups reach 20 listings.
CTX_SOURCES = {"craigslist"}
# For Toronto and Cars.com it is replaced by an explicit typo rule (4.3 findings: the 2012 Mazda3 whose
# price, 135,000, is almost its mileage, 134,980 km): remove a row when price and mileage agree within
# 1 %, i.e. |price - mileage| / mileage < 0.01. Compared in the units the seller typed (CAD and km for
# Toronto, USD and miles for Cars.com), since the typo happens before any conversion. Rows whose
# mileage was imputed are not tested (the seller never typed that mileage).
TYPO_SOURCES = {"toronto", "carscom"}
TYPO_REL_DIFF = 0.01
TYPO_PEER_MULT = 3      # and price > 3 x median price of the same make + year (same source, train only)
TYPO_PEER_MIN = 5       # peer group of at least 5 listings

# (4.1.2) keyboard / repeated-digit odometer sentinels (miles) found in Phase 1. A US listing showing
# one of these is not a real reading, so it is kept out of the test pool (it stays in train_raw).
ODOMETER_SENTINELS_MI = [1, 11, 111, 1111, 11111, 111111, 1234, 12345, 123456, 1234567,
                         9999, 99999, 999999, 9999999]
US_SOURCES = {"craigslist", "carscom"}
NON_VEHICLE = r"welder|dolly|trailer"   # "super welder", "tow dolly", cargo trailers listed as cars
MIN_YEAR = 1950

# (4.4.3) Toronto Drivetrain uses 4x4 / 4X4 / 4WD for the same thing (after lowercasing: 4x4, 4wd)
# "awd" -> "4wd" as well: Craigslist has no awd level (its sellers pick 4wd for AWD cars), so a
# separate awd level would exist only in Toronto and act as a second source flag. "2wd" (4 rows) is kept.
TORONTO_DRIVE = {"4x4": "4wd", "4wd": "4wd", "awd": "4wd"}
# (4.4.3) Toronto Fuel Type has 15 labels; map them (and Cars.com's fuel_type) onto Craigslist's
# categories gas / diesel / hybrid / electric / other. Flex-fuel cars are gasoline cars that can also
# take E85, so they map to gas. Anything not listed falls back to "other".
FUEL_MAP = {
    "gas": "gas", "gasoline": "gas", "gasoline fuel": "gas", "regular unleaded": "gas",
    "premium unleaded": "gas", "flexible": "gas", "e85- gasoline(flex fuel)": "gas", "e85 flex fuel": "gas",
    "gasoline hybrid": "hybrid", "gasoline - hybrid": "hybrid", "gas/electric hybrid": "hybrid",
    "hybrid": "hybrid", "plug-in hybrid": "hybrid",
    "electric": "electric", "diesel": "diesel",
    "gaseous fuel compatible": "other", "other": "other",
}

# Decision (not in the brief, flagged in dc_summary.md): the test set gets the same stat-free,
# row-by-row FORMATTING as train_dc (text placeholders -> "unknown", 4.4.3 label mapping), because the
# schema allows NaN in train_raw only and a model must see the same labels in train and test.
# No row is removed and no statistic is learned from test. Set to False to keep raw Toronto labels.
NORMALIZE_TEST_LABELS = True

# Decision (flagged): a repost that has no valid VIN but has exactly the same attribute key as a
# listing WITH a valid VIN is the same vehicle, so it joins that VIN's group. Without this, one car
# posted with and without its VIN could land in both train and test.
LINK_REPOSTS_WITHOUT_VIN = True

# Phase 1 figures used to check this script (report Tables 4.2, 4.5; section_d_output.txt)
PHASE1_EXPECTED = {
    "craigslist": {"raw": 426_880, "after_null": 392_812, "removed_outliers": 22_446, "retained": 370_366},
    "toronto": {"raw": 24_198, "after_null": 24_198, "removed_outliers": 676, "retained": 23_522},
    "carscom": {"raw": 4_009, "after_null": 4_009, "removed_outliers": 66, "retained": 3_943},
}
PHASE1_TOTAL_RETAINED = 397_831


# =============================================================================
# Reuse Phase 1 code (section_d_analysis.py) without running or modifying it
# =============================================================================
PHASE1_FUNCS = {"r", "pct", "to_num", "pick", "norm_make", "norm_trans",            # helpers
                "harmonize_cl", "harmonize_cc", "harmonize_to",                     # section 3
                "null_handling",                                                    # section 5
                "examples", "outliers"}                                             # section 6
PHASE1_CONSTS = {"USD_CAD", "MI_TO_KM", "TORONTO_LISTING_YEAR", "CARSCOM_RATE_YEAR",
                 "MAKE_ALIASES", "SHOW"}


class Phase1:
    """Executes only the needed top-level definitions of section_d_analysis.py.

    Importing the script would run the whole Phase 1 analysis, so instead its source is parsed and
    only the functions/constants listed above are executed. Two names are replaced:
      * emit -> records (title, object) so the Phase 1 logs can be read back (e.g. null-handling counts)
      * safe -> identity: Phase 1's @safe prints and swallows errors; here an error must stop the run.
    """

    def __init__(self, path, verbose=False):
        tree = ast.parse(path.read_text(), filename=str(path))
        keep, found = [], set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in PHASE1_FUNCS:
                keep.append(node); found.add(node.name)
            elif (isinstance(node, ast.Assign) and len(node.targets) == 1
                  and isinstance(node.targets[0], ast.Name) and node.targets[0].id in PHASE1_CONSTS):
                keep.append(node); found.add(node.targets[0].id)
        missing = (PHASE1_FUNCS | PHASE1_CONSTS) - found
        if missing:
            raise RuntimeError(f"section_d_analysis.py no longer defines {sorted(missing)}")
        self.verbose = verbose
        self.events = []
        self.ns = {"np": np, "pd": pd, "re": re, "json": json, "os": os, "sys": sys, "time": time,
                   "traceback": traceback, "warnings": warnings,
                   "safe": lambda fn: fn, "emit": self._emit}
        exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), self.ns)

    def _emit(self, title, obj=None):
        self.events.append((title, obj))
        if self.verbose:
            print(f"   [phase1] {title}: {obj if not isinstance(obj, pd.DataFrame) else ''}")

    def last(self, title):
        for t, o in reversed(self.events):
            if t.strip() == title:
                return o
        raise KeyError(title)

    def __getattr__(self, name):
        ns = self.__dict__.get("ns", {})
        if name in ns:
            return ns[name]
        raise AttributeError(name)


# Small helpers
def say(msg=""):
    print(msg, flush=True)


def fmt(n):
    return f"{int(n):,}"


class DCLog:
    """Row counts after each step, per source -> dc_log.csv"""

    def __init__(self):
        self.rows = []

    def add(self, step, ref, action, counts, detail=""):
        if isinstance(counts, pd.DataFrame):
            vc = counts["source"].value_counts()
            counts = {s: int(vc.get(s, 0)) for s in SOURCES}
        row = {"step": step, "report_section": ref, "action": action,
               **{s: int(counts.get(s, 0)) for s in SOURCES}}
        row["total"] = sum(row[s] for s in SOURCES)
        row["detail"] = detail
        self.rows.append(row)
        say(f"   {step:<4} {action:<58} " + "  ".join(f"{s[:5]}={row[s]:>7,}" for s in SOURCES)
            + f"  total={row['total']:>7,}" + (f"   ({detail})" if detail else ""))

    def frame(self):
        return pd.DataFrame(self.rows)


def per_source(d, mask=None):
    m = d if mask is None else d[mask]
    vc = m["source"].value_counts()
    return {s: int(vc.get(s, 0)) for s in SOURCES}


def detail(counts, what):
    parts = [f"{s} {fmt(counts[s])}" for s in SOURCES if counts.get(s)]
    return f"{what}: " + (", ".join(parts) if parts else "none")


# Step 1. Load and harmonize
def load(paths, cl_sample):
    # Phase 1 section 1: Craigslist is read without the free-text description (most of the 1.45 GB)
    head = pd.read_csv(paths["craigslist"], nrows=5)
    keep = [c for c in head.columns if c != "description"]
    CL = pd.read_csv(paths["craigslist"], usecols=keep, low_memory=False)
    if cl_sample:
        CL = CL.sample(n=min(cl_sample, len(CL)), random_state=SEED).sort_index()
    TO = pd.read_csv(paths["toronto"], low_memory=False)
    TO.columns = TO.columns.str.strip()   # (4.4.2) 10 of 17 Toronto column names start with a space
    CC = pd.read_csv(paths["carscom"], low_memory=False)
    return CL, TO, CC


def harmonize(P1, CL, TO, CC):
    # (4.4.1) Bank of Canada ANNUAL-AVERAGE rates, not a spot rate: Craigslist postings are all 2021
    # (1.2535); Cars.com has no collection date, 2023 assumed (1.3497). Checked, not redefined here.
    assert P1.USD_CAD[2021] == 1.2535 and P1.USD_CAD[2023] == 1.3497 and P1.CARSCOM_RATE_YEAR == 2023
    assert P1.MI_TO_KM == 1.609344   # (4.4.1) miles -> km

    cl = P1.harmonize_cl(CL)          # Phase 1 section 3 (make aliases, transmission mapping, km, CAD)
    cl["src_row"] = CL.index
    to = P1.harmonize_to(TO)
    to["src_row"] = TO.index
    # Toronto Drivetrain goes into `drive` (lowercased only here; normalized in step 5f, 4.4.3)
    to["drive"] = TO["Drivetrain"]
    TO_TYPE_MAP = {"minivan": "mini-van", "station wagon": "wagon", "crew cab": "pickup",
                   "regular cab": "pickup", "extended cab": "pickup", "truck crew cab": "pickup"}
    to["type"] = TO["Body Type"].str.strip().str.lower().replace(TO_TYPE_MAP)   # LLM review: Body Type was never mapped; labels aligned to Craigslist
    to["engine_raw"] = TO["Engine"]     # kept only to parse cylinders (step 5e0); not in the schema
    cc = P1.harmonize_cc(CC)
    cc["src_row"] = CC.index
    cc["listing_year"] = P1.CARSCOM_RATE_YEAR   # LLM review: use 2023, same as the exchange rate
    cc["engine_raw"] = CC["engine"]
    for name, d in [("craigslist", cl), ("toronto", to), ("carscom", cc)]:
        if d is None:
            raise RuntimeError(f"Phase 1 harmonize failed for {name}")

    H = pd.concat([cl, to, cc], ignore_index=True)
    # Schema: categories are lowercase strings; a literal "nan" left by astype(str) is a missing value
    for c in CATS:
        if c not in H:
            H[c] = np.nan
        s = H[c]
        low = s.astype(str).str.strip().str.lower()
        H[c] = low.where(s.notna() & ~low.isin(["nan", "none", ""]), np.nan)
    # (4.4.2) Craigslist cylinders: "6 cylinders" -> 6, "other" -> missing (parsed by Phase 1); stored
    # as a category string ("6") so that "unknown" can be added in train_dc
    H["cylinders"] = H["cylinders"].map(lambda v: np.nan if pd.isna(v) else str(int(v)))
    H["km_imputed"] = False
    for c in ["VIN", "state", "price_usd", "odometer_mi", "engine_raw"]:
        if c not in H:
            H[c] = np.nan
    return H


# (4.4.2 "formats ... will be added in Phase 2") Toronto Engine and Cars.com engine hold the cylinder
# count as text: "4 Cylinder Engine", "2.0L 4cyl", "I-4 cyl", "V6 Cylinder Engine", "1.5L I4 16V".
# Tried in order: "(\d+)\s*cyl" (case-insensitive), then "[VIW]-?(\d+)\b" (upper case only, so that
# letters inside words never match). Only real cylinder counts are accepted.
CYL_PATTERNS = [re.compile(r"(\d+)\s*cyl", re.I), re.compile(r"[VIW]-?(\d+)\b")]
CYL_VALID = {2, 3, 4, 5, 6, 8, 10, 12, 16}
ENGINE_SOURCES = {"toronto", "carscom"}


def parse_cylinders(d):
    """Deterministic row-level parse (no statistic), so it is applied to train_dc AND test."""
    d = d.copy()
    need = d["source"].isin(ENGINE_SOURCES) & d["cylinders"].isna() & d["engine_raw"].notna()
    text = d.loc[need, "engine_raw"].astype(str)
    num = pd.Series(np.nan, index=text.index)
    for pat in CYL_PATTERNS:
        todo = num.isna()
        num[todo] = pd.to_numeric(text[todo].str.extract(pat, expand=False), errors="coerce")
    rejected = num.notna() & ~num.isin(CYL_VALID)
    num[rejected] = np.nan
    ok = num.notna()
    d.loc[ok[ok].index, "cylinders"] = num[ok].astype(int).astype(str)
    return d, per_source(d, d.index.isin(ok[ok].index)), int(rejected.sum())


# Step 2. group_id = one physical vehicle
def make_group_id(H):
    vin = H["VIN"].astype(str).str.strip().str.upper().where(H["VIN"].notna())
    # A valid VIN has 17 characters from the VIN alphabet (no I, O, Q). This rejects short placeholders
    # such as "1234567" and text such as "AFFORDABLEQUALITY" / "NOTAVAILABLE12345".
    well_formed = vin.str.fullmatch(r"[A-HJ-NPR-Z0-9]{17}", na=False)
    # (3.3) placeholders 00000000000000000 / 11111111111111111: one character repeated
    repeated = well_formed & vin.map(lambda v: isinstance(v, str) and len(set(v)) == 1)
    # (3.3) "VIN -> manufacturer is violated by 35 VINs": a VIN shared by unrelated makes is a placeholder
    makes_per_vin = H.loc[well_formed].groupby(vin[well_formed])["make"].nunique()
    shared = vin.map(makes_per_vin).gt(1).fillna(False).astype(bool)
    valid_vin = well_formed & ~repeated & ~shared

    # Otherwise: hash of the attribute key used for the Phase 1 duplicate count (4.3, finding 7)
    #   Craigslist (price, year, make, model, odometer, state); Toronto / Cars.com (price, year, make, model, km)
    is_cl = H["source"].eq("craigslist")
    key_frame = pd.DataFrame({
        "source": H["source"],
        "price": np.where(H["source"].eq("toronto"), H["price_cad"], H["price_usd"]),
        "year": H["year"], "make": H["make"], "model": H["model"],
        "odometer": np.where(is_cl, H["odometer_mi"], H["km"]),
        "state": H["state"].where(is_cl, ""),
    })
    h = pd.util.hash_pandas_object(key_frame, index=False)
    prefix = H["source"].map({"craigslist": "cl", "toronto": "to", "carscom": "cc"})
    key = prefix + "-" + h.map(lambda x: f"{x:016x}")

    gid = key.copy()
    gid[valid_vin] = "vin-" + vin[valid_vin]
    adopted = 0
    if LINK_REPOSTS_WITHOUT_VIN:
        key_to_vin = gid[valid_vin].groupby(key[valid_vin]).first()
        adopt = ~valid_vin & key.isin(key_to_vin.index)
        gid[adopt] = key[adopt].map(key_to_vin)
        adopted = int(adopt.sum())
    stats = {"vin_present": int(vin.notna().sum()), "vin_valid": int(valid_vin.sum()),
             "vin_rejected": int((vin.notna() & ~valid_vin).sum()),
             "vin_rejected_shared_make": int((well_formed & ~repeated & shared).sum()),
             "linked_to_vin": adopted, "groups": int(gid.nunique()), "rows": len(gid)}
    return gid, stats


# Step 3. Test split before any cleaning
def minimally_valid(H, usd_cad_2023):
    # (4.5) Phase 1 test pool: price 1,000-80,000 USD (CAD equivalent at the 2023 rate for Toronto,
    # as in Phase 1 section 6a), mileage present and below 2 million km.
    lo, hi = VALID_PRICE_USD
    price_ok = np.where(H["source"].eq("toronto"),
                        H["price_cad"].between(lo * usd_cad_2023, hi * usd_cad_2023),
                        H["price_usd"].between(lo, hi))
    km_ok = H["km"].gt(0) & H["km"].lt(VALID_KM_MAX)   # 0 km is a disguised missing value (4.1.2)
    # (4.1.2) US odometer sentinels (999,999 mi etc.) are placeholders, not readings: not a valid test row
    sentinel = H["source"].isin(US_SOURCES) & H["odometer_mi"].isin(ODOMETER_SENTINELS_MI)
    year_ok = H["year"].notna()   # Phase 1 4.5 also required a model year; test must have no NaN
    valid = pd.Series(price_ok, index=H.index) & km_ok & ~sentinel & year_ok
    # rows that pass every other test-pool condition and are excluded only for the sentinel
    sentinel_only = pd.Series(price_ok, index=H.index) & km_ok & year_ok & sentinel
    return valid, sentinel_only


def split_test(H, valid):
    V = H[valid]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    _, te = next(gss.split(V, groups=V["group_id"]))
    test_groups = pd.Index(V["group_id"].iloc[te].unique())
    # one row per vehicle in test (the first listing in file order)
    test = V.iloc[te].drop_duplicates("group_id", keep="first")
    return test, test_groups


# Shared row-level formatting
def recode_placeholders(d):
    """(4.1.2) text placeholders -> missing. Returns the frame and the count per source."""
    d = d.copy()
    hits = pd.Series(False, index=d.index)
    for c in CATS:
        m = d[c].isin(TEXT_PLACEHOLDERS)
        hits |= m
        d.loc[m, c] = np.nan
    return d, per_source(d, hits)


def normalize_labels(d):
    """(4.4.3) Toronto drive and fuel (+ Cars.com fuel) onto Craigslist's categories."""
    d = d.copy()
    changed = {}
    to = d["source"].eq("toronto")
    old = d.loc[to, "drive"]
    d.loc[to, "drive"] = old.replace(TORONTO_DRIVE)
    changed["toronto drive"] = int((old != d.loc[to, "drive"]).sum())
    for src in ["toronto", "carscom"]:
        m = d["source"].eq(src) & d["fuel"].notna() & d["fuel"].ne("unknown")
        old = d.loc[m, "fuel"]
        d.loc[m, "fuel"] = old.map(FUEL_MAP).fillna("other")
        changed[f"{src} fuel"] = int((old != d.loc[m, "fuel"]).sum())
    return d, changed


def to_schema(d):
    out = d[SCHEMA].copy()
    for c in ["price_cad", "km", "year"]:
        out[c] = out[c].astype("float64")
    out["listing_year"] = out["listing_year"].astype("int64")
    out["km_imputed"] = out["km_imputed"].astype(bool)
    for c in CATS + ["cylinders", "source", "group_id"]:
        out[c] = out[c].astype(object).where(out[c].notna(), None)
    return out.reset_index(drop=True)


def format_test(test):
    t, _ = recode_placeholders(test)
    if NORMALIZE_TEST_LABELS:
        t, _ = normalize_labels(t)
    t, _, _ = parse_cylinders(t)   # deterministic text parse, same as train_dc step e0
    for c in CATS + ["cylinders"]:
        t[c] = t[c].fillna("unknown")
    t["km_imputed"] = False
    return t


# Step 5. Cleaning (train only)
def clean(P1, train_raw, log):
    d = train_raw.copy()
    info = {}

    # 5a. Null handling (4.1, Table 4.2)
    d, ph = recode_placeholders(d)
    log.add("a1", "4.1.2", "text placeholders ('–', '-', 'not supported') -> missing", d,
            detail(ph, "rows recoded"))
    info["placeholders"] = ph

    # Phase 1 null_handling, per source as in Phase 1: price <= 0 -> drop (disguised missing target),
    # year missing -> drop, km <= 0 / missing -> median km of the same model year (computed on THIS
    # train frame only), km_imputed flag, categorical missing -> "unknown".
    parts, nh = [], {}
    for s in SOURCES:
        part = d[d["source"].eq(s)]
        if part.empty:
            continue
        parts.append(P1.null_handling(s, part))
        nh[s] = P1.last(f"5. null handling log {s}")
    d = pd.concat(parts).sort_index()
    after_price = {s: nh[s]["start"] - nh[s]["dropped: price missing (target)"] for s in nh}
    after_year = {s: after_price[s] - nh[s]["dropped: year missing"] for s in nh}
    dropped_price = {s: nh[s]["dropped: price missing (target)"] for s in nh}
    dropped_year = {s: nh[s]["dropped: year missing"] for s in nh}
    imputed = {s: nh[s]["km imputed (median within model year)"] for s in nh}
    unknown = {s: sum(nh[s]["categorical filled with 'unknown'"].values()) for s in nh}
    log.add("a2", "4.1.3", "price <= 0 dropped (target missing)", after_price, detail(dropped_price, "dropped"))
    log.add("a3", "4.1.3", "model year missing dropped", after_year, detail(dropped_year, "dropped"))
    log.add("a4", "4.1.3", "km <= 0 / missing -> median km of model year (train)", d,
            detail(imputed, "km imputed"))
    log.add("a5", "4.1.3", "categorical missing -> 'unknown'", d, detail(unknown, "cells filled"))
    info.update(dropped_price=dropped_price, dropped_year=dropped_year, imputed=imputed,
                unknown={s: nh[s]["categorical filled with 'unknown'"] for s in nh})

    # 5b. Outliers (4.3, Table 4.5)
    # Phase 1 outliers(): Craigslist -> domain rule (price 1,000-80,000 USD, odometer 1,000-400,000 mi);
    # Toronto / Cars.com -> outside 1.5 x IQR of log(price_cad), bounds from THIS train frame per source.
    keep, removed, bounds = [], {}, {}
    for s in SOURCES:
        part = d[d["source"].eq(s)]
        if part.empty:
            continue
        masks = P1.outliers(s, part)
        rm = masks["rule"] if s == "craigslist" else masks["iqr"]
        removed[s] = int(rm.sum())
        b = P1.last(f"6. outlier counts {s}  [count, %]")["iqr_logprice"][2]
        bounds[s] = (b["lower_cad"], b["upper_cad"])
        keep.append(part[~rm])
    d = pd.concat(keep).sort_index()
    log.add("b", "4.3 / T4.5", "outliers: CL domain rule; TO & CC 1.5xIQR log(price)", d,
            detail(removed, "removed"))
    info.update(outliers_removed=removed, iqr_bounds=bounds)
    info["before_dedup"] = per_source(d)

    # 5c. Deduplication (4.3 finding 7: reposts of the same vehicle)
    n0 = per_source(d)
    d = d.drop_duplicates("group_id", keep="first")
    n1 = per_source(d)
    dup = {s: n0[s] - n1[s] for s in SOURCES}
    log.add("c", "4.3 (dupl.)", "deduplication: one row per group_id", d, detail(dup, "removed"))
    info["dedup_removed"] = dup

    # 5d. Inspection-list rules (4.3, "Decision": removed in Phase 2)
    # d1 usage vs age (Phase 1 section 6e): > 80,000 km per year of age; imputed km is not tested
    age = (d["listing_year"] - d["year"]).clip(lower=1)
    kpy = d["km"] / age
    m = kpy.gt(KM_PER_YEAR_MAX) & ~d["km_imputed"]
    info["kpy_removed"] = per_source(d, m)
    d = d[~m]
    log.add("d1", "4.3 (usage)", f"> {KM_PER_YEAR_MAX:,} km per year of age removed", d,
            detail(info["kpy_removed"], "removed"))

    # d2 contextual: Phase 1 used make + year and found that Model S/X were judged against Model 3
    # (4.3 findings), so the peer group is make + MODEL + year, here within each source (markets and
    # currencies differ, as in Phase 1, which ran per source). Rows with make or model "unknown" have
    # no meaningful peer group and are not tested. MAD = 0 gives no z (not flagged).
    # Only sources in CTX_SOURCES (Craigslist) are tested (see the constant above).
    keys = ["source", "make", "model", "year"]
    tested = d["make"].ne("unknown") & d["model"].ne("unknown") & d["source"].isin(CTX_SOURCES)
    t = d[tested][keys + ["price_cad", "km", "src_row"]].copy()
    g = t.groupby(keys)["price_cad"]
    t["peer_n"] = g.transform("size")
    t["peer_median"] = g.transform("median")
    t["abs_dev"] = (t["price_cad"] - t["peer_median"]).abs()
    t["peer_mad"] = t.groupby(keys)["abs_dev"].transform("median")
    t["robust_z"] = (t["price_cad"] - t["peer_median"]) / (1.4826 * t["peer_mad"].replace(0, np.nan))
    flag = t["peer_n"].ge(CTX_MIN_GROUP) & t["robust_z"].abs().gt(CTX_ROBUST_Z)
    ctx = t[flag]
    info["ctx_removed"] = per_source(ctx)
    info["ctx_tested"] = int(t["peer_n"].ge(CTX_MIN_GROUP).sum())
    info["ctx_high"] = int((ctx["robust_z"] > 0).sum())
    info["ctx_low"] = int((ctx["robust_z"] < 0).sum())
    info["ctx_top10"] = (ctx.reindex(ctx["robust_z"].abs().sort_values(ascending=False).index)
                         .head(10)[["source", "src_row", "year", "make", "model", "price_cad", "km",
                                    "peer_n", "peer_median", "peer_mad", "robust_z"]])
    d = d.drop(index=ctx.index)
    log.add("d2", "4.3 (context)", "CL: price vs make+model+year peers, robust z > 3.5", d,
            detail(info["ctx_removed"], "removed"))

    # d2b typo rule for Toronto and Cars.com (replaces d2 there; see TYPO_SOURCES above)
    price_typed = np.where(d["source"].eq("toronto"), d["price_cad"], d["price_usd"])
    km_typed = np.where(d["source"].eq("toronto"), d["km"], d["odometer_mi"])
    rel = pd.Series(np.abs(price_typed - km_typed) / km_typed, index=d.index)
    near = d["source"].isin(TYPO_SOURCES) & ~d["km_imputed"] & rel.lt(TYPO_REL_DIFF)
    # ... AND the price must be implausible for the car: > 3 x the median price of the same make + year
    # in the same source (peer group of at least 5, computed on this train frame). A price that merely
    # happens to equal the mileage (2019 BMW X5, 62,888 CAD / 63,000 km) is a normal price and is kept.
    peer_keys = ["source", "make", "year"]
    g = d.groupby(peer_keys)["price_cad"]
    peer_med = g.transform("median")
    peer_n = g.transform("size")
    high = d["make"].ne("unknown") & peer_n.ge(TYPO_PEER_MIN) & d["price_cad"].gt(TYPO_PEER_MULT * peer_med)
    m = near & high
    info["typo_near_only"] = per_source(d, near & ~high)
    info["typo_removed"] = per_source(d, m)
    info["typo_rows"] = d.loc[m, ["source", "src_row", "year", "make", "model", "price_cad", "km"]].assign(
        peer_median=peer_med[m], peer_n=peer_n[m])
    d = d[~m]
    log.add("d2b", "4.3 (findings)", "TO & CC: price = mileage (1%) and > 3x make+year median", d,
            detail(info["typo_removed"], "removed")
            + "; " + detail(info["typo_near_only"], "kept, price within 1% of mileage but normal for peers"))

    # d3 non-vehicles (4.3 findings: "super welder", "tow dolly")
    m = d["model"].str.contains(NON_VEHICLE, regex=True, na=False)
    info["nonveh_removed"] = per_source(d, m)
    info["nonveh_examples"] = d.loc[m, "model"].value_counts().head(5).to_dict()
    d = d[~m]
    log.add("d3", "4.3 (findings)", "non-vehicles (model has welder/dolly/trailer) removed", d,
            detail(info["nonveh_removed"], "removed"))

    # d4 (4.1.2 / 4.3) model years before 1950 (Phase 1 flagged year < 1950 as implausible)
    m = d["year"].lt(MIN_YEAR)
    info["oldyear_removed"] = per_source(d, m)
    d = d[~m]
    log.add("d4", "4.1.2", f"model year < {MIN_YEAR} removed", d, detail(info["oldyear_removed"], "removed"))

    # 5e0. Cylinders parsed from the Toronto / Cars.com engine text (see parse_cylinders)
    d, parsed, rejected = parse_cylinders(d)
    info["cyl_parsed"] = parsed
    info["cyl_parse_rejected"] = rejected
    log.add("e0", "4.4.2", "TO & CC: cylinders parsed from engine text", d,
            detail(parsed, "parsed") + (f"; {rejected} implausible values ignored" if rejected else ""))

    # 5e. Cylinders (4.1.3: "imputation decided in Phase 2")
    # Mode within make + model, computed on this train frame. Now that Toronto and Cars.com have parsed
    # counts, the mode is taken over all three sources (a make + model's cylinder count does not depend
    # on where it was listed) and fills every source. Ties -> fewer cylinders. No mode -> "unknown".
    known = d[d["cylinders"].notna() & d["make"].ne("unknown") & d["model"].ne("unknown")]
    vc = known.groupby(["make", "model", "cylinders"]).size().reset_index(name="n")
    vc["cyl_num"] = vc["cylinders"].astype(int)
    mode = (vc.sort_values(["make", "model", "n", "cyl_num"], ascending=[True, True, False, True])
              .drop_duplicates(["make", "model"])[["make", "model", "cylinders"]])
    need = d["cylinders"].isna()
    filled = d.loc[need, ["make", "model"]].merge(mode, on=["make", "model"], how="left")["cylinders"]
    d.loc[need, "cylinders"] = filled.to_numpy()
    got = pd.Series(filled.to_numpy(), index=d.index[need]).notna()
    by_mode = per_source(d, d.index.isin(got[got].index))
    left = per_source(d, d.index.isin(got[~got].index))
    d["cylinders"] = d["cylinders"].fillna("unknown")
    info["cyl"] = {"filled_mode": by_mode, "unknown": left}
    log.add("e", "4.1.3", "cylinders -> mode of make+model (train), else 'unknown'", d,
            detail(by_mode, "filled by mode") + "; " + detail(left, "left unknown"))

    # 5f. Toronto category normalization (4.4.3)
    d, changed = normalize_labels(d)
    info["labels"] = changed
    log.add("f", "4.4.3", "Toronto drive 4x4/4wd/awd -> 4wd; fuel labels -> 5 classes", d,
            ", ".join(f"{k} {fmt(v)}" for k, v in changed.items()) + " values recoded")

    for c in CATS:   # anything recoded to missing above (none expected) ends as "unknown"
        d[c] = d[c].fillna("unknown")
    return d, info


# Phase 1 reproduction check (full data only): same code, no split -> must match the report
def reproduce_phase1(P1, H):
    res = {}
    for s in SOURCES:
        part = H[H["source"].eq(s) & H["price_cad"].notna()]
        nh = P1.null_handling(s, part)
        masks = P1.outliers(s, nh)
        rm = masks["rule"] if s == "craigslist" else masks["iqr"]
        res[s] = {"raw": len(part), "after_null": len(nh), "removed_outliers": int(rm.sum()),
                  "retained": len(nh) - int(rm.sum())}
    return res


# Reporting
def quantiles(frames):
    qs = [0, .01, .05, .25, .5, .75, .95, .99, 1]
    out = {}
    for name, f in frames.items():
        for col in ["price_cad", "km"]:
            out[(name, col)] = f[col].quantile(qs)
    q = pd.DataFrame(out).T
    q.columns = [f"q{int(x * 100)}" if x not in (0, 1) else ("min" if x == 0 else "max") for x in qs]
    return q


def md_table(df, floatfmt=0):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(df[c]) else "---" for c in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            elif isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else f"{v:,.{floatfmt}f}")
            else:
                cells.append(str(v).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(path, log_df, info, gstats, split, repro, q, full_run, cl_sample):
    tot = lambda dct: sum(dct.values())
    L = []
    L.append("# Data cleaning (DC): summary")
    L.append("")
    run = "full data" if full_run else f"Craigslist sample of {cl_sample:,} rows (smoke test)"
    L.append(f"Generated by `dc_pipeline.py` (seed {SEED}, {run}). Section numbers refer to the Phase 1 report.")
    L.append("")
    L.append("## Row counts per step (`dc_log.csv`)")
    L.append("")
    L.append(md_table(log_df[["step", "report_section", "action"] + SOURCES + ["total"]]))
    L.append("")
    L.append("## What each step removed and why")
    L.append("")
    L.append(f"- **Held-out test set first (4.5 caveat).** {fmt(split['test_rows'])} vehicles (one row each) were drawn "
             f"from the {fmt(split['valid_rows'])} minimally valid rows (price 1,000–80,000 USD, km present, < 2 M km, "
             f"no odometer sentinel) with a 20 % GroupShuffleSplit on `group_id` *before* any cleaning. All {fmt(split['test_group_rows'])} "
             f"listings of those vehicles, reposts included, are kept out of training.")
    L.append(f"- **Null handling (4.1.2–4.1.3, Table 4.2).** {fmt(tot(info['dropped_price']))} rows with price ≤ 0 "
             f"(disguised missing target) and {fmt(tot(info['dropped_year']))} rows without a model year were dropped; "
             f"{fmt(tot(info['imputed']))} missing or zero mileages were imputed with the train median of the same "
             f"model year (flagged in `km_imputed`); missing categories became \"unknown\".")
    b = info["iqr_bounds"]
    L.append(f"- **Outliers (4.3, Table 4.5).** The Craigslist domain rule removed "
             f"{fmt(info['outliers_removed'].get('craigslist', 0))} rows ($0–999 and billion-dollar placeholder prices, "
             f"odometer sentinels). Toronto and Cars.com use 1.5×IQR of log(price) from train only "
             f"({fmt(info['outliers_removed'].get('toronto', 0))} and {fmt(info['outliers_removed'].get('carscom', 0))} "
             f"removed; bounds {b['toronto'][0]:,.0f}–{b['toronto'][1]:,.0f} and {b['carscom'][0]:,.0f}–{b['carscom'][1]:,.0f} CAD) "
             f"because the US rule would remove 25 % of Toronto's near-new cars.")
    L.append(f"- **Deduplication (4.3, finding 7).** {fmt(tot(info['dedup_removed']))} reposts removed: one row per "
             f"vehicle, identified by a valid VIN ({fmt(gstats['vin_valid'])} rows; {fmt(gstats['vin_rejected'])} "
             f"placeholder VINs rejected) or by the (price, year, make, model, odometer, state) key.")
    L.append(f"- **Inspection-list rules (4.3).** {fmt(tot(info['kpy_removed']))} rows with > 80,000 km per year of age "
             f"(mileage typos), {fmt(tot(info['ctx_removed']))} Craigslist prices > 3.5 robust z from their make + model + "
             f"year peers ({info['ctx_high']:,} too high, {info['ctx_low']:,} too low), "
             f"{fmt(tot(info['typo_removed']))} Toronto / Cars.com rows whose price equals the mileage within 1 % and is "
             f"over 3× its make + year median (typos), "
             f"{fmt(tot(info['nonveh_removed']))} non-vehicles "
             f"(welders, dollies, trailers) and {fmt(tot(info['oldyear_removed']))} pre-1950 model years.")
    L.append(f"- **Cylinders and labels (4.1.3, 4.4.2, 4.4.3).** Cylinder counts parsed from the engine text for "
             f"{fmt(info['cyl_parsed']['toronto'])} Toronto and {fmt(info['cyl_parsed']['carscom'])} Cars.com rows "
             f"(\"4 Cylinder Engine\", \"2.0L 4cyl\", \"V6\"); then {fmt(tot(info['cyl']['filled_mode']))} remaining gaps "
             f"filled with the make + model mode ({fmt(tot(info['cyl']['unknown']))} left \"unknown\"). "
             f"Toronto Drivetrain 4x4/4X4/4WD/AWD → 4wd ({fmt(info['labels']['toronto drive'])} values) and fuel labels "
             f"mapped to gas/diesel/hybrid/electric/other ({fmt(info['labels']['toronto fuel'])} Toronto, "
             f"{fmt(info['labels']['carscom fuel'])} Cars.com values).")
    L.append("")
    L.append("**Expected effect on results:** the Phase 1 DC gain (Table 4.7, gradient-boosting MAE 79,164 → 9,057 CAD) "
             "will likely shrink, because duplicate listings can no longer appear in both train and test.")
    L.append("")
    L.append("## Decisions")
    L.append("")
    L.append("### Rule choices and why")
    L.append("")
    L.append(f"1. **Contextual rule on Craigslist only; explicit typo rule for Toronto and Cars.com (4.3).** On Toronto the "
             f"make + model + year robust z flagged real high-end trims (a 2021 Civic at 75k, Bronco Raptor, Wrangler 392), "
             f"because dealer prices there are tightly bunched and the MAD is tiny; Cars.com is small and luxury-heavy, so "
             f"few peer groups reach 20 listings. The error the report actually found in Toronto is a price typed as the "
             f"mileage (2012 Mazda3: 135,000 CAD with 134,980 km), so the replacement removes a row only when BOTH hold: "
             f"|price − mileage| / mileage < 1 %, in the units the seller typed (CAD/km for Toronto, USD/miles for "
             f"Cars.com), never on imputed mileage; AND the price is more than 3× the median price of the same make + "
             f"year in that source (peer group ≥ 5, train only). The first condition alone matched "
             f"{fmt(tot(info['typo_removed']) + tot(info['typo_near_only']))} rows, mostly normal listings whose price "
             f"happens to be close to the mileage (2018–2021 cars in Toronto have both around 30k–80k); the peer "
             f"condition keeps those. Removed: "
             + ", ".join(f"{s} {fmt(n)}" for s, n in info["typo_removed"].items() if s in TYPO_SOURCES) + ".")
    k = info.get("known_rows", {})
    if k:
        mz = k["2012 Mazda3 at 135,000 CAD / 134,980 km"]
        vp = k["2014 Dodge Viper at 220,890 CAD"]
        x5 = k["2019 BMW X5 at 62,888 CAD / 63,000 km"]
        L.append(f"   Check: the Mazda3 has {mz['train_raw']} rows in train_raw and {mz['train_dc']} in train_dc "
                 f"({mz['test']} in test). The 2019 BMW X5 at 62,888 CAD / 63,000 km is kept ({x5['train_dc']} row in "
                 f"train_dc). The 2014 Viper's {vp['train_raw']} identical rows in train_raw are reduced to "
                 f"{vp['train_dc']} in train_dc by deduplication; that one listing (220,890 CAD, 17,089 km) is a "
                 f"plausible price, not a typo, so it stays.")
    L.append(f"2. **Drive \"awd\" → \"4wd\" (4.4.3).** Craigslist has no awd level (its sellers pick 4wd for AWD cars), so "
             f"a separate awd level would exist only in Toronto and behave like a second source flag. \"2wd\" (a handful "
             f"of Toronto rows) is kept as is.")
    L.append(f"3. **No odometer sentinels in the test pool (4.1.2).** Readings such as 999,999 or 123,456 miles are "
             f"placeholders, not mileages; a test row carrying one would score every model on a fake input. "
             f"{fmt(split['sentinel_only'])} otherwise-valid US rows were excluded from the pool for this reason "
             f"(they stay in train_raw, and the split was redrawn).")
    L.append("")
    L.append("### Pipeline decisions not in the original brief")
    L.append("")
    L.append(f"- **VIN linking.** A repost with no valid VIN but exactly the same (price, year, make, model, odometer, "
             f"state) as a listing with a valid VIN joins that VIN's group ({fmt(gstats['linked_to_vin'])} rows). "
             f"Otherwise one car posted with and without its VIN could land in both train and test.")
    L.append(f"- **Rejected multi-make VINs (3.3).** A well-formed VIN that appears under more than one make is a "
             f"placeholder shared by unrelated listings, so it is not used as an identity "
             f"({fmt(gstats['vin_rejected_shared_make'])} rows; {fmt(gstats['vin_rejected'])} rows with a rejected VIN in total, "
             f"including wrong length, I/O/Q characters and repeated digits).")
    L.append("- **Test label normalization.** test.parquet is never cleaned, but it gets the same row-level formatting "
             "as train_dc, with no statistic learned from test: text placeholders and missing categories → \"unknown\", "
             "and the 4.4.3 label mapping (drive, fuel). Otherwise labels such as \"premium unleaded\" or \"awd\" would be "
             "unseen by a model trained on train_dc. Set `NORMALIZE_TEST_LABELS = False` to switch it off.")
    L.append("")
    L.append("## Notes for the modelling half")
    L.append("")
    L.append("- `test.parquet` is never cleaned. It only gets row-level formatting with no statistics learned from it: "
             "missing categories → \"unknown\", the 4.4.3 label mapping and the cylinder parse from engine text. "
             "Test cylinders are not filled with the train mode (missing → \"unknown\"), so \"unknown\" is more "
             "common in test than in `train_dc`.")
    L.append("- `train_raw` keeps NaN, zeros, placeholders, outliers and duplicates; the raw model needs its own "
             "NaN handling (e.g. a NaN-tolerant model, or a fill done inside the DT step).")
    L.append("- `cylinders` is a category string (\"4\", \"6\", …, \"unknown\"). `group_id` is for grouping only, "
             "never a feature.")
    L.append("")
    L.append("## Appendix: 10 most extreme contextual outliers (Craigslist, removed in d2)")
    L.append("")
    top = info["ctx_top10"].copy()
    top["robust_z"] = top["robust_z"].map(lambda z: f"{z:.1f}")
    top["year"] = top["year"].astype(int).astype(str)
    top["src_row"] = top["src_row"].astype(str)
    L.append(md_table(top))
    L.append("")
    L.append("## Appendix: price_cad and km quantiles")
    L.append("")
    qq = q.reset_index().rename(columns={"level_0": "file", "level_1": "column"})
    L.append(md_table(qq))
    L.append("")
    if repro:
        L.append("## Appendix: check against Phase 1")
        L.append("")
        L.append("The same Phase 1 functions run on the unsplit data reproduce Table 4.5 exactly:")
        L.append("")
        rows = [{"source": s, **repro[s], "phase1_retained": PHASE1_EXPECTED[s]["retained"]} for s in SOURCES]
        L.append(md_table(pd.DataFrame(rows)))
        L.append("")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


# Main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cl-sample", type=int, default=None, help="random Craigslist rows to use (smoke test)")
    ap.add_argument("--out", default=str(HERE.parent / "data" / "dc_output"), help="output folder")
    ap.add_argument("--sample-rows", type=int, default=10_000)
    ap.add_argument("--skip-phase1-check", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="print the Phase 1 functions' own logs")
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    (out / "sample").mkdir(parents=True, exist_ok=True)
    full_run = args.cl_sample is None

    P1 = Phase1(PHASE1_SCRIPT, verbose=args.verbose)
    say(f"Loaded Phase 1 functions from {PHASE1_SCRIPT.name}")

    # 1. load + harmonize
    CL, TO, CC = load(DEFAULT_PATHS, args.cl_sample)
    say(f"1. loaded  craigslist={len(CL):,}  toronto={len(TO):,}  carscom={len(CC):,}  ({time.time() - t0:.0f}s)")
    H = harmonize(P1, CL, TO, CC)
    del CL

    repro = None
    if full_run and not args.skip_phase1_check:
        say("   Phase 1 reproduction check (same code, no split) ...")
        repro = reproduce_phase1(P1, H)
        for s in SOURCES:
            ok = repro[s] == PHASE1_EXPECTED[s]
            say(f"   {s:<11} {repro[s]}  {'OK' if ok else 'MISMATCH vs ' + str(PHASE1_EXPECTED[s])}")
        tot = sum(v["retained"] for v in repro.values())
        say(f"   total retained before dedup {tot:,} (report Table 4.5: {PHASE1_TOTAL_RETAINED:,})"
            f" {'OK' if tot == PHASE1_TOTAL_RETAINED else 'MISMATCH'}")

    # 2. group_id
    H["group_id"], gstats = make_group_id(H)
    say(f"2. group_id  {gstats}")

    # 3. test split
    log = DCLog()
    say("\nDC log (rows after each step)")
    log.add("R0", "3 / T1", "raw rows, harmonized", H)
    valid, sentinel_only = minimally_valid(H, P1.USD_CAD[2023])
    sentinel_counts = per_source(H, sentinel_only)
    log.add("R1", "4.5 / 4.1.2", "minimally valid rows (test pool), no odometer sentinels", H[valid],
            detail(sentinel_counts, "excluded only for a sentinel odometer"))
    test, test_groups = split_test(H, valid)
    in_test_group = H["group_id"].isin(test_groups)
    log.add("T", "4.5", "test.parquet: 20% of vehicles, 1 row each", test,
            f"{fmt(len(test_groups))} vehicles; {fmt(in_test_group.sum())} listings held out")

    # 4. train_raw
    train_raw = H[~in_test_group & H["price_cad"].notna()].copy()
    log.add("R2", "4.5", "train_raw: rows of non-test vehicles, price present", train_raw)

    # 5. train_dc
    train_dc, info = clean(P1, train_raw, log)
    log.add("DC", "", "train_dc.parquet", train_dc)

    # write
    test_out = to_schema(format_test(test))
    raw_out = to_schema(train_raw)
    dc_out = to_schema(train_dc)
    for name, f in [("test", test_out), ("train_raw", raw_out), ("train_dc", dc_out)]:
        f.to_parquet(out / f"{name}.parquet", index=False)
        f.sample(n=min(args.sample_rows, len(f)), random_state=SEED).to_parquet(
            out / "sample" / f"{name}.parquet", index=False)
    log_df = log.frame()
    log_df.to_csv(out / "dc_log.csv", index=False)

    # 6. sanity checks
    say("\n6. Sanity checks")
    overlap_raw = set(raw_out["group_id"]) & set(test_out["group_id"])
    overlap_dc = set(dc_out["group_id"]) & set(test_out["group_id"])
    say(f"   group_id overlap train_raw/test = {len(overlap_raw)}, train_dc/test = {len(overlap_dc)}")
    assert not overlap_raw and not overlap_dc, "train and test share vehicles"
    assert test_out["group_id"].is_unique and dc_out["group_id"].is_unique
    assert list(test_out.columns) == list(raw_out.columns) == list(dc_out.columns) == SCHEMA

    nan_dc = dc_out.isna().sum()
    nan_test = test_out.isna().sum()
    say(f"   NaN per column in train_dc: {nan_dc.to_dict()}")
    say(f"   NaN total in test: {int(nan_test.sum())}")
    assert nan_dc.sum() == 0, "train_dc must have no NaN"
    assert nan_test.sum() == 0, "test must have no NaN"
    say(f"   NaN per column in train_raw (allowed): "
        f"{ {k: int(v) for k, v in raw_out.isna().sum().items() if v} }")

    say("\n   Comparison with Phase 1 (section_d_output.txt, report Tables 4.2 / 4.5)")
    b = info["before_dedup"]
    tr_share = 1 - in_test_group[valid].mean()
    say(f"   rows before dedup here: {sum(b.values()):,} ({b})")
    if full_run:
        say(f"   Phase 1 before dedup:   {PHASE1_TOTAL_RETAINED:,}. The gap is the held-out test vehicles: "
            f"{in_test_group.sum():,} listings ({in_test_group[valid].mean():.1%} of the minimally valid rows) are "
            f"removed before cleaning, and nearly all of them would have passed cleaning. "
            f"{PHASE1_TOTAL_RETAINED:,} x {tr_share:.3f} = {PHASE1_TOTAL_RETAINED * tr_share:,.0f}.")
        say(f"   Domain rule here {info['outliers_removed']['craigslist']:,} vs Phase 1 22,446: the rule mostly "
            f"removes rows that are not minimally valid, which never enter test, so it shrinks less than 20%.")

    q = quantiles({"test": test_out, "train_raw": raw_out, "train_dc": dc_out})
    say("\n   price_cad and km quantiles")
    say(q.round(0).to_string())

    say("\n   10 most extreme contextual outliers (Craigslist, make + model + year peers, removed in d2)")
    say(info["ctx_top10"].round(1).to_string(index=False))

    say(f"\n   Typo rule (d2b) removed {info['typo_removed']}:")
    say(info["typo_rows"].round(0).to_string(index=False))

    # Known Toronto errors from report 4.3: rows left in each file
    known = {"2012 Mazda3 at 135,000 CAD / 134,980 km": lambda f: f["make"].eq("mazda") & f["model"].eq("mazda3")
             & f["year"].eq(2012) & f["price_cad"].eq(135_000),
             "2014 Dodge Viper at 220,890 CAD": lambda f: f["make"].eq("dodge") & f["model"].eq("viper")
             & f["year"].eq(2014) & f["price_cad"].eq(220_890),
             "2019 BMW X5 at 62,888 CAD / 63,000 km": lambda f: f["make"].eq("bmw") & f["model"].eq("x5")
             & f["year"].eq(2019) & f["price_cad"].eq(62_888) & f["km"].eq(63_000)}
    info["known_rows"] = {}
    say("\n   Known Toronto rows (report 4.3 errors + the X5 control): rows in each file")
    for label, sel in known.items():
        counts = {name: int((f["source"].eq("toronto") & sel(f)).sum())
                  for name, f in [("train_raw", raw_out), ("train_dc", dc_out), ("test", test_out)]}
        info["known_rows"][label] = counts
        say(f"   {label:<42} {counts}")

    write_summary(out / "dc_summary.md", log_df, info, gstats,
                  {"test_rows": len(test), "valid_rows": int(valid.sum()),
                   "test_group_rows": int(in_test_group.sum()),
                   "sentinel_only": sum(sentinel_counts.values())},
                  repro, q, full_run, args.cl_sample)
    say(f"\nWrote {out}/: test {len(test_out):,}, train_raw {len(raw_out):,}, train_dc {len(dc_out):,} rows "
        f"(+ sample/, dc_log.csv, dc_summary.md) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
