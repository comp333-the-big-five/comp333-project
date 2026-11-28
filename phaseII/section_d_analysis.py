"""
COMP 333 Project Phase 1 - Section D (Data Preparation) analysis.

Reads the four project files, computes every figure Section D reports
(null handling, outlier detection, transformation), and prints one compact
summary. Paste the full printed output back to Claude.

HOW TO RUN
  Google Colab (easiest): new notebook -> paste this whole file into a cell -> run.
     It downloads the three Kaggle datasets itself (USE_KAGGLEHUB = True).
     If kagglehub asks you to log in, run `import kagglehub; kagglehub.login()` first.
  Laptop: set USE_KAGGLEHUB = False and point DATA_DIRS at the folder(s)
     holding vehicles.csv, originalData.csv, formattedData.xlsx, used_cars.csv.
     Needs: pip install pandas numpy scikit-learn openpyxl

Runtime: ~2-4 min, dominated by reading the 1.45 GB Craigslist file.
Nothing is written to disk; the script only prints.
"""

import os
USE_KAGGLEHUB = False
DATA_DIRS = [os.path.expanduser("~/.cache/kagglehub/datasets")]  # local kagglehub cache

# Bank of Canada annual average USD->CAD (1 USD in CAD)
# https://www.bankofcanada.ca/rates/exchange/annual-average-exchange-rates/
USD_CAD = {2021: 1.2535, 2022: 1.3013, 2023: 1.3497, 2024: 1.3698}
MI_TO_KM = 1.609344
TORONTO_LISTING_YEAR = 2023     # stated in the dataset description
CARSCOM_RATE_YEAR = 2023        # cars.com collection date is not published; 2023 assumed (same as Toronto)

# ---------------------------------------------------------------------------
import json, os, re, sys, time, traceback, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 40)
T0 = time.time()
OUT = []


def emit(title, obj=None):
    """Print a section; dicts/lists as compact JSON, frames as text."""
    line = f"\n### {title}"
    print(line)
    if obj is None:
        return
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        print(obj.to_string())
    elif isinstance(obj, (dict, list)):
        print(json.dumps(obj, default=_js, separators=(",", ":")))
    else:
        print(obj)


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return str(o)


def safe(fn):
    """Run one analysis block; on error print it and keep going."""
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:
            print(f"\n!!! {fn.__name__} failed: {type(e).__name__}: {e}")
            traceback.print_exc(limit=1, file=sys.stdout)
            return None
    return wrapper


def r(x, n=4):
    try:
        return round(float(x), n)
    except Exception:
        return None


def pct(n, d):
    return round(100.0 * n / d, 2) if d else None


def to_num(s):
    """'$10,300' -> 10300.0 ; '51,000 mi.' -> 51000.0 ; '–' -> NaN."""
    if s.dtype.kind in "if":
        return s.astype(float)
    cleaned = s.astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    cleaned = cleaned.replace({"": np.nan, "-": np.nan, ".": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def pick(df, *cands):
    """First column whose lowercase name matches a candidate."""
    low = {c.lower().strip(): c for c in df.columns}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    return None


# ---------------------------------------------------------------------------
# 0. Locate files
# ---------------------------------------------------------------------------
NEEDED = ["vehicles.csv", "originalData.csv", "formattedData.xlsx", "used_cars.csv"]


def locate():
    roots = list(DATA_DIRS)
    if USE_KAGGLEHUB:
        import kagglehub
        for ds in ["austinreese/craigslist-carstrucks-data",
                   "farhanhossein/used-vehicles-for-sale",
                   "taeefnajib/used-car-price-prediction-dataset"]:
            p = kagglehub.dataset_download(ds)
            print(f"downloaded {ds} -> {p}")
            roots.append(p)
    found = {}
    for root in roots:
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if fn in NEEDED and fn not in found:
                    found[fn] = os.path.join(dp, fn)
    return found


PATHS = locate()
emit("0. files", {k: {"path": v, "MB": r(os.path.getsize(v) / 1e6, 3)} for k, v in PATHS.items()})
missing = [f for f in NEEDED if f not in PATHS]
if missing:
    emit("0. MISSING FILES", missing)

# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
CL = TO = TF = CC = None

if "vehicles.csv" in PATHS:
    # read without the free-text description (most of the 1.45 GB); profile it separately
    head = pd.read_csv(PATHS["vehicles.csv"], nrows=5)
    keep = [c for c in head.columns if c != "description"]
    CL = pd.read_csv(PATHS["vehicles.csv"], usecols=keep, low_memory=False)
    desc_null = 0
    desc_rows = 0
    for ch in pd.read_csv(PATHS["vehicles.csv"], usecols=["description"], chunksize=100_000):
        desc_null += ch["description"].isna().sum()
        desc_rows += len(ch)
if "originalData.csv" in PATHS:
    TO = pd.read_csv(PATHS["originalData.csv"], low_memory=False)
if "formattedData.xlsx" in PATHS:
    TF = pd.read_excel(PATHS["formattedData.xlsx"])
if "used_cars.csv" in PATHS:
    CC = pd.read_csv(PATHS["used_cars.csv"], low_memory=False)

SOURCES = {"craigslist": CL, "toronto_original": TO, "toronto_formatted": TF, "carscom": CC}
emit("1. shapes", {k: (None if v is None else list(v.shape)) for k, v in SOURCES.items()})
if CL is not None:
    emit("1. note", f"craigslist loaded without 'description' for memory; full file has {CL.shape[1] + 1} columns, description profiled separately")
for k, v in SOURCES.items():
    if v is not None:
        emit(f"1. columns/dtypes {k}", {c: str(t) for c, t in v.dtypes.items()})


# ---------------------------------------------------------------------------
# 2. NULL PROFILE (explicit nulls) + DISGUISED MISSING
# ---------------------------------------------------------------------------
@safe
def null_profile(name, df, extra=None):
    n = len(df)
    nulls = df.isna().sum()
    prof = {c: [int(nulls[c]), pct(nulls[c], n)] for c in df.columns}
    if extra:
        prof.update(extra)
    prof = dict(sorted(prof.items(), key=lambda kv: -kv[1][0]))
    emit(f"2. explicit nulls {name}  [count, %]  (n={n})", prof)
    # rows by number of missing fields
    per_row = df.isna().sum(axis=1)
    emit(f"2. rows with k missing fields {name}",
         {"0": int((per_row == 0).sum()), "1-2": int(per_row.between(1, 2).sum()),
          "3-5": int(per_row.between(3, 5).sum()), "6+": int((per_row >= 6).sum())})


PLACEHOLDER_STR = {"–", "-", "—", "", "na", "n/a", "none", "null", "unknown", "not supported", "nan", "?",
                   "call", "call for price", "please call", "contact dealer", "contact us"}


@safe
def placeholder_text(name, df):
    """Text values that mean 'missing' but are not NaN."""
    hits = {}
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c]):
            s = df[c].dropna().astype(str).str.strip().str.lower()
            m = s.isin(PLACEHOLDER_STR)
            if m.any():
                hits[c] = {"count": int(m.sum()), "values": s[m].value_counts().head(5).to_dict()}
    emit(f"2. placeholder text (non-NaN missing) {name}", hits)


if CL is not None:
    null_profile("craigslist", CL, extra={"description": [int(desc_null), pct(desc_null, desc_rows)]})
    placeholder_text("craigslist", CL)
if TO is not None:
    null_profile("toronto_original", TO)
    placeholder_text("toronto_original", TO)
if TF is not None:
    null_profile("toronto_formatted", TF)
if CC is not None:
    null_profile("carscom", CC)
    placeholder_text("carscom", CC)


@safe
def disguised_numeric_cl(df):
    n = len(df)
    p, o, y = df["price"], df["odometer"], df["year"]
    out = {
        "price==0": int((p == 0).sum()),
        "price 1..99": int(p.between(1, 99).sum()),
        "price 100..999": int(p.between(100, 999).sum()),
        "price>=1e6": int((p >= 1e6).sum()),
        "price max": r(p.max(), 0),
        "odometer==0": int((o == 0).sum()),
        "odometer 1..99": int(o.between(1, 99).sum()),
        "odometer>=1e6": int((o >= 1e6).sum()),
        "odometer max": r(o.max(), 0),
        "year<1950": int((y < 1950).sum()),
        "year min": r(y.min(), 0), "year max": r(y.max(), 0),
    }
    emit(f"2. disguised/sentinel numeric craigslist (n={n})", out)
    emit("2. craigslist top-15 most frequent prices", p.value_counts().head(15).to_dict())
    emit("2. craigslist top-10 most frequent odometer", o.value_counts().head(10).to_dict())
    # repeated-digit / keyboard sentinels
    sent = [1, 11, 111, 1111, 11111, 111111, 1234, 12345, 123456, 1234567, 9999, 99999, 999999, 9999999]
    emit("2. craigslist sentinel prices present", {s: int((p == s).sum()) for s in sent if (p == s).any()})
    emit("2. craigslist sentinel odometers present", {s: int((o == s).sum()) for s in sent if (o == s).any()})


if CL is not None:
    disguised_numeric_cl(CL)


@safe
def carscom_categoricals(df):
    out = {}
    for c in ["fuel_type", "accident", "clean_title", "transmission", "ext_col", "int_col"]:
        if c in df.columns:
            vc = df[c].fillna("<NaN>").astype(str).value_counts()
            out[c] = {"n_unique": int(df[c].nunique()), "top": vc.head(8).to_dict()}
    emit("2. carscom categorical value counts", out)
    for c in ["price", "milage", "engine"]:
        if c in df.columns:
            emit(f"2. carscom raw examples {c}", df[c].head(5).tolist())


if CC is not None:
    carscom_categoricals(CC)


@safe
def toronto_profile(df):
    out = {}
    for c in df.columns:
        s = df[c]
        out[c] = {"n_unique": int(s.nunique()), "examples": s.dropna().astype(str).head(3).tolist()}
    emit("2. toronto_original per-column examples", out)


if TO is not None:
    toronto_profile(TO)


@safe
def toronto_vs_formatted(to, tf):
    common = [c for c in tf.columns if c in to.columns]
    emit("2. toronto original vs formatted", {
        "rows_original": len(to), "rows_formatted": len(tf), "rows_dropped": len(to) - len(tf),
        "common_cols": common,
        "orig_rows_with_any_null_in_common_cols": int(to[common].isna().any(axis=1).sum()),
        "formatted_total_nulls": int(tf.isna().sum().sum()),
    })


if TO is not None and TF is not None:
    toronto_vs_formatted(TO, TF)


# ---------------------------------------------------------------------------
# 3. HARMONIZE -> one comparable frame per source (price_cad, km, year, make...)
# ---------------------------------------------------------------------------
MAKE_ALIASES = {
    "chevy": "chevrolet", "vw": "volkswagen", "mercedes": "mercedes-benz",
    "mercedes benz": "mercedes-benz", "land rover": "land rover", "landrover": "land rover",
    "alfa-romeo": "alfa romeo", "rover": "land rover", "mini cooper": "mini",
}


def norm_make(s):
    s = s.astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    s = s.replace({"nan": np.nan})
    return s.replace(MAKE_ALIASES)


def norm_trans(s):
    t = s.astype(str).str.lower()
    out = pd.Series("other", index=s.index)
    out[t.str.contains(r"manual|m/t|\bmt\b|stick", regex=True)] = "manual"
    out[t.str.contains(r"auto|a/t|\bat\b|cvt|dct|dual clutch|dual shift|tiptronic|steptronic|powershift", regex=True)] = "automatic"
    out[s.isna() | t.isin(["nan", "", "–", "-"])] = np.nan
    return out


H = {}


@safe
def harmonize_cl(df):
    d = pd.DataFrame(index=df.index)
    d["source"] = "craigslist"
    d["listing_year"] = pd.to_datetime(df["posting_date"], errors="coerce", utc=True).dt.year
    emit("3. craigslist posting_date missing", int(d["listing_year"].isna().sum()))
    d["listing_year"] = d["listing_year"].fillna(2021)
    d["price_usd"] = df["price"].astype(float)
    rate = d["listing_year"].map(USD_CAD).fillna(USD_CAD[2021])
    d["price_cad"] = d["price_usd"] * rate
    d["odometer_mi"] = df["odometer"].astype(float)
    d["km"] = d["odometer_mi"] * MI_TO_KM
    d["year"] = df["year"]
    d["make_raw"] = df["manufacturer"]
    d["make"] = norm_make(df["manufacturer"])
    d["model"] = df["model"].astype(str).str.strip().str.lower().replace({"nan": np.nan})
    d["fuel"] = df["fuel"].str.lower()
    d["trans_raw"] = df["transmission"]
    d["transmission"] = norm_trans(df["transmission"])
    d["cylinders_raw"] = df["cylinders"]
    d["cylinders"] = pd.to_numeric(df["cylinders"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    for c in ["condition", "drive", "type", "paint_color", "title_status", "state", "VIN"]:
        if c in df.columns:
            d[c] = df[c]
    emit("3. craigslist listing_year distribution (posting_date)", d["listing_year"].value_counts(dropna=False).to_dict())
    emit("3. craigslist n distinct states", int(df["state"].nunique()) if "state" in df else None)
    return d


@safe
def harmonize_cc(df):
    d = pd.DataFrame(index=df.index)
    d["source"] = "carscom"
    ref_year = int(pd.to_numeric(df["model_year"], errors="coerce").max())
    d["listing_year"] = ref_year      # collection date not published; newest model year used as reference
    d["price_usd"] = to_num(df["price"])
    d["price_cad"] = d["price_usd"] * USD_CAD[CARSCOM_RATE_YEAR]
    mil = pick(df, "milage", "mileage")
    d["odometer_mi"] = to_num(df[mil])
    d["km"] = d["odometer_mi"] * MI_TO_KM
    d["year"] = pd.to_numeric(df["model_year"], errors="coerce")
    d["make_raw"] = df["brand"]
    d["make"] = norm_make(df["brand"])
    d["model"] = df["model"].astype(str).str.strip().str.lower()
    d["fuel"] = df["fuel_type"].astype(str).str.lower().replace({"–": np.nan, "not supported": np.nan, "nan": np.nan})
    d["trans_raw"] = df["transmission"]
    d["transmission"] = norm_trans(df["transmission"])
    eng = df["engine"].astype(str)
    d["engine_hp"] = pd.to_numeric(eng.str.extract(r"(\d+(?:\.\d+)?)\s*HP", flags=re.I)[0], errors="coerce")
    d["engine_l"] = pd.to_numeric(eng.str.extract(r"(\d+(?:\.\d+)?)\s*L\b", flags=re.I)[0], errors="coerce")
    d["accident"] = df.get("accident")
    d["clean_title"] = df.get("clean_title")
    emit("3. carscom reference year (max model_year)", ref_year)
    emit("3. carscom parse results", {
        "price parsed": int(d["price_usd"].notna().sum()), "price unparsed": int(d["price_usd"].isna().sum()),
        "milage parsed": int(d["odometer_mi"].notna().sum()), "milage unparsed": int(d["odometer_mi"].isna().sum()),
        "engine_hp parsed": int(d["engine_hp"].notna().sum()), "engine_l parsed": int(d["engine_l"].notna().sum()),
        "n": len(d)})
    ex = pd.DataFrame({"price_raw": df["price"], "price_usd": d["price_usd"], "price_cad": d["price_cad"].round(0),
                       "milage_raw": df[mil], "km": d["km"].round(0),
                       "engine_raw": df["engine"], "hp": d["engine_hp"], "litres": d["engine_l"]}).head(5)
    emit("3. carscom parse/convert examples", ex)
    return d


@safe
def harmonize_to(df):
    d = pd.DataFrame(index=df.index)
    d["source"] = "toronto"
    d["listing_year"] = TORONTO_LISTING_YEAR
    pc = pick(df, "price", "Price")
    kc = pick(df, "kilometres", "kilometers", "mileage", "odometer", "km")
    yc = pick(df, "year", "model_year", "Year")
    mc = pick(df, "make", "brand", "manufacturer")
    mo = pick(df, "model")
    tc = pick(df, "transmission")
    fc = pick(df, "fuel type", "fuel_type", "fuel")
    emit("3. toronto detected columns", {"price": pc, "km": kc, "year": yc, "make": mc, "model": mo, "trans": tc, "fuel": fc})
    d["price_usd"] = np.nan
    d["price_cad"] = to_num(df[pc]) if pc else np.nan
    d["km"] = to_num(df[kc]) if kc else np.nan
    d["year"] = to_num(df[yc]) if yc else np.nan
    d["make_raw"] = df[mc] if mc else np.nan
    d["make"] = norm_make(df[mc]) if mc else np.nan
    d["model"] = df[mo].astype(str).str.strip().str.lower() if mo else np.nan
    d["fuel"] = df[fc].astype(str).str.lower() if fc else np.nan
    d["trans_raw"] = df[tc] if tc else np.nan
    d["transmission"] = norm_trans(df[tc]) if tc else np.nan
    if pc:
        ex = pd.DataFrame({"price_raw": df[pc], "price_cad": d["price_cad"],
                           "km_raw": df[kc] if kc else None, "km": d["km"]}).head(5)
        emit("3. toronto parse examples", ex)
        emit("3. toronto parse results", {"price unparsed": int(d["price_cad"].isna().sum()),
                                          "km unparsed": int(d["km"].isna().sum()) if kc else None, "n": len(d)})
    for extra in ["City", "Highway", "Engine", "Drivetrain", "Body Type", "Passengers", "Doors"]:
        c = pick(df, extra)
        if c:
            emit(f"3. toronto raw examples {c}", df[c].dropna().astype(str).value_counts().head(6).to_dict())
    return d


if CL is not None:
    H["craigslist"] = harmonize_cl(CL)
if CC is not None:
    H["carscom"] = harmonize_cc(CC)
if TO is not None:
    H["toronto"] = harmonize_to(TO)
H = {k: v for k, v in H.items() if v is not None}


# ---------------------------------------------------------------------------
# 4. UNITS SANITY: is Craigslist odometer in miles? (distance per year of age)
# ---------------------------------------------------------------------------
@safe
def per_year_usage():
    out = {}
    for k, d in H.items():
        age = (d["listing_year"] - d["year"]).clip(lower=1)
        ok = d["km"].between(1000, 1_000_000) & age.between(1, 30)
        km_per_yr = (d.loc[ok, "km"] / age[ok])
        raw_per_yr = (d.loc[ok, "odometer_mi"] / age[ok]) if "odometer_mi" in d else None
        out[k] = {"median_km_per_year_after_conversion": r(km_per_yr.median(), 0),
                  "median_raw_odometer_per_year": r(raw_per_yr.median(), 0) if raw_per_yr is not None else None,
                  "n": int(ok.sum())}
    emit("4. median distance per year of age (unit sanity check)", out)


per_year_usage()


# ---------------------------------------------------------------------------
# 5. NULL HANDLING applied to the harmonized frames
# ---------------------------------------------------------------------------
CLEAN = {}


@safe
def null_handling(name, d):
    n0 = len(d)
    log = {"start": n0}
    d = d.copy()
    # (a) disguised missing -> NaN
    zp = int((d["price_cad"] <= 0).sum()); d.loc[d["price_cad"] <= 0, "price_cad"] = np.nan
    zk = int((d["km"] <= 0).sum()); d.loc[d["km"] <= 0, "km"] = np.nan
    log["price<=0 -> NaN"] = zp
    log["km<=0 -> NaN"] = zk
    # (b) target missing -> ignore tuple
    miss_t = int(d["price_cad"].isna().sum())
    d = d[d["price_cad"].notna()]
    log["dropped: price missing (target)"] = miss_t
    # (c) year missing -> drop (age cannot be built, few rows)
    miss_y = int(d["year"].isna().sum())
    d = d[d["year"].notna()]
    log["dropped: year missing"] = miss_y
    # (d) km missing -> class-conditional median by model year (fallback: overall)
    miss_k = int(d["km"].isna().sum())
    grp_med = d.groupby("year")["km"].transform("median")
    d["km_imputed"] = d["km"].isna()
    d["km"] = d["km"].fillna(grp_med).fillna(d["km"].median())
    log["km imputed (median within model year)"] = miss_k
    # (e) categorical -> global constant 'unknown'
    cat_cols = [c for c in ["make", "model", "fuel", "transmission", "condition", "drive", "type",
                            "paint_color", "title_status"] if c in d.columns]
    filled = {}
    for c in cat_cols:
        m = int(d[c].isna().sum())
        if m:
            filled[c] = m
            d[c] = d[c].fillna("unknown")
    log["categorical filled with 'unknown'"] = filled
    log["end"] = len(d)
    emit(f"5. null handling log {name}", log)
    # example of the km imputation
    ex = d[d["km_imputed"]].head(3)[["year", "make", "model", "km"]]
    if len(ex):
        emit(f"5. km imputation examples {name} (km = median of that model year)", ex.round(0))
    return d


for k, d in H.items():
    CLEAN[k] = null_handling(k, d)
CLEAN = {k: v for k, v in CLEAN.items() if v is not None}


@safe
def mean_vs_conditional_demo(d):
    """Why class-conditional > global mean for km: compare imputation error on known values."""
    known = d[~d["km_imputed"]].copy()
    rng = np.random.default_rng(0)
    idx = rng.choice(known.index, size=min(20000, len(known)), replace=False)
    t = known.loc[idx]
    rest = known.drop(idx)
    glob = rest["km"].mean()
    med_by_year = rest.groupby("year")["km"].median()
    cond = t["year"].map(med_by_year).fillna(rest["km"].median())
    emit("5. imputation check craigslist (held-out known km)", {
        "MAE global mean": r((t["km"] - glob).abs().mean(), 0),
        "MAE median within model year": r((t["km"] - cond).abs().mean(), 0),
        "n_test": len(t)})


if "craigslist" in CLEAN:
    mean_vs_conditional_demo(CLEAN["craigslist"])


# ---------------------------------------------------------------------------
# 6. OUTLIER DETECTION
# ---------------------------------------------------------------------------
SHOW = ["year", "make", "model", "price_cad", "km"]


def examples(d, mask, n=5, sort=None, asc=False):
    x = d.loc[mask, [c for c in SHOW if c in d.columns] + [c for c in ["condition", "title_status", "state"] if c in d.columns]]
    if sort:
        x = x.sort_values(sort, ascending=asc)
    return x.head(n).round(0)


@safe
def outliers(name, d):
    n = len(d)
    lp = np.log(d["price_cad"])
    res = {"n": n}

    # 6a. domain rule: price 1,000-80,000 USD and odometer 1,000-400,000 miles
    #     (US thresholds; Toronto thresholds converted to CAD / km)
    km_ok = d["km"].between(1000 * MI_TO_KM, 400000 * MI_TO_KM)
    if d["price_usd"].notna().any():
        p_ok = d["price_usd"].between(1000, 80000)
    else:
        p_ok = d["price_cad"].between(1000 * USD_CAD[2023], 80000 * USD_CAD[2023])
    rule = ~(p_ok & km_ok)
    res["domain_rule"] = [int(rule.sum()), pct(rule.sum(), n),
                          {"price_fail": int((~p_ok).sum()), "km_fail": int((~km_ok).sum())}]

    # 6b. IQR on log price (non-parametric)
    q1, q3 = lp.quantile([.25, .75]); iqr = q3 - q1
    lo, hi = np.exp(q1 - 1.5 * iqr), np.exp(q3 + 1.5 * iqr)
    m_iqr = ~lp.between(np.log(lo), np.log(hi))
    res["iqr_logprice"] = [int(m_iqr.sum()), pct(m_iqr.sum(), n), {"lower_cad": r(lo, 0), "upper_cad": r(hi, 0)}]

    # 6c. z-score on log price (parametric, normal assumption)
    z = (lp - lp.mean()) / lp.std()
    m_z = z.abs() > 3
    res["zscore_logprice_gt3"] = [int(m_z.sum()), pct(m_z.sum(), n)]
    res["skew price raw -> log"] = [r(d["price_cad"].skew(), 2), r(lp.skew(), 2)]

    # 6d. contextual: price vs (make, year) peers, robust z with MAD, groups n>=20
    g = d.groupby(["make", "year"])["price_cad"]
    med = g.transform("median")
    mad = g.transform(lambda s: (s - s.median()).abs().median())
    cnt = g.transform("size")
    rz = (d["price_cad"] - med) / (1.4826 * mad.replace(0, np.nan))
    m_ctx = (cnt >= 20) & (rz.abs() > 3.5)
    res["contextual_make_year_MADz>3.5"] = [int(m_ctx.sum()), pct(m_ctx.sum(), n)]
    m_ctx_not_global = m_ctx & ~m_iqr
    res["contextual_but_NOT_global"] = int(m_ctx_not_global.sum())

    # 6e. contextual usage: implausible distance per year
    age = (d["listing_year"] - d["year"]).clip(lower=1)
    kpy = d["km"] / age
    m_use = (kpy > 80000) & (~d["km_imputed"])
    res["km_per_year>80k"] = [int(m_use.sum()), pct(m_use.sum(), n)]

    # 6f. model-based: residuals of log(price) ~ age + age^2 + log1p(km)
    X = np.column_stack([np.ones(n), age, age ** 2, np.log1p(d["km"])])
    beta, *_ = np.linalg.lstsq(X, lp.values, rcond=None)
    resid = lp.values - X @ beta
    sd = resid.std()
    m_mod = pd.Series(np.abs(resid) > 3 * sd, index=d.index)
    r2 = 1 - (resid ** 2).sum() / ((lp - lp.mean()) ** 2).sum()
    res["model_resid>3sd"] = [int(m_mod.sum()), pct(m_mod.sum(), n), {"R2": r(r2, 3), "beta": [r(b, 4) for b in beta]}]

    # 6g. density-based: LOF on a sample (age, log km, log price), standardized
    try:
        from sklearn.neighbors import LocalOutlierFactor
        samp = d.sample(min(40000, n), random_state=0)
        F = np.column_stack([(samp["listing_year"] - samp["year"]).clip(lower=0),
                             np.log1p(samp["km"]), np.log(samp["price_cad"])])
        F = (F - F.mean(0)) / F.std(0)
        lof = LocalOutlierFactor(n_neighbors=35, contamination="auto")
        lab = lof.fit_predict(F)
        res["LOF_sample"] = [int((lab == -1).sum()), pct((lab == -1).sum(), len(samp)), {"sample_n": len(samp)}]
        scores = pd.Series(-lof.negative_outlier_factor_, index=samp.index)
        top = samp.loc[scores.sort_values(ascending=False).index[:5]]
        LOF_EX = top[[c for c in SHOW if c in top.columns]].round(0).assign(LOF=scores.sort_values(ascending=False).values[:5].round(2))
    except Exception as e:
        res["LOF_sample"] = f"skipped: {e}"
        LOF_EX = None

    # overlap between methods
    res["flagged_by_iqr_AND_model"] = int((m_iqr & m_mod).sum())
    res["flagged_by_any_of_iqr_ctx_model_use"] = int((m_iqr | m_ctx | m_mod | m_use).sum())
    emit(f"6. outlier counts {name}  [count, %]", res)

    emit(f"6. examples {name}: IQR low side", examples(d, m_iqr & (lp < np.log(lo)), sort="price_cad", asc=True))
    emit(f"6. examples {name}: IQR high side", examples(d, m_iqr & (lp > np.log(hi)), sort="price_cad", asc=False))
    if m_ctx_not_global.any():
        x = d.loc[m_ctx_not_global, [c for c in SHOW if c in d.columns]].copy()
        x["peer_median"] = med[m_ctx_not_global]
        x["robust_z"] = rz[m_ctx_not_global]
        emit(f"6. examples {name}: contextual only (normal globally, abnormal vs make+year peers)",
             x.reindex(x["robust_z"].abs().sort_values(ascending=False).index).head(6).round(1))
    if m_use.any():
        x = d.loc[m_use, [c for c in SHOW if c in d.columns]].copy()
        x["km_per_year"] = kpy[m_use]
        emit(f"6. examples {name}: implausible km per year", x.sort_values("km_per_year", ascending=False).head(5).round(0))
    if m_mod.any():
        x = d.loc[m_mod, [c for c in SHOW if c in d.columns]].copy()
        x["resid"] = resid[m_mod.values]
        emit(f"6. examples {name}: model residual outliers", x.reindex(x["resid"].abs().sort_values(ascending=False).index).head(5).round(2))
    if LOF_EX is not None:
        emit(f"6. examples {name}: top LOF scores", LOF_EX)
    return {"iqr": m_iqr, "ctx": m_ctx, "model": m_mod, "use": m_use, "rule": rule}


MASKS = {}
for k, d in CLEAN.items():
    MASKS[k] = outliers(k, d)


@safe
def duplicates_cl(raw, d):
    out = {}
    if "VIN" in raw.columns:
        v = raw["VIN"].dropna()
        vc = v.value_counts()
        out["VIN non-null"] = int(len(v))
        out["VINs appearing >1 times"] = int((vc > 1).sum())
        out["rows sharing a repeated VIN"] = int(vc[vc > 1].sum())
        out["max listings for one VIN"] = int(vc.max())
    key = ["price", "year", "manufacturer", "model", "odometer", "state"]
    key = [k for k in key if k in raw.columns]
    dup = raw.duplicated(subset=key, keep="first")
    out[f"exact duplicates on {key}"] = int(dup.sum())
    emit("6. craigslist duplicates / reposts (collective pattern)", out)
    if "VIN" in raw.columns and (raw["VIN"].value_counts() > 1).any():
        top_vin = raw["VIN"].value_counts().index[0]
        cols = [c for c in ["region", "price", "year", "manufacturer", "model", "odometer", "posting_date"] if c in raw.columns]
        emit("6. craigslist example: most-reposted VIN (VIN masked)", raw.loc[raw["VIN"] == top_vin, cols].head(6))


if CL is not None:
    duplicates_cl(CL, CLEAN.get("craigslist"))


# ---------------------------------------------------------------------------
# 7. TRANSFORMATION
# ---------------------------------------------------------------------------
@safe
def transform_report():
    # make standardization across sources
    raw_counts, norm_counts, sets = {}, {}, {}
    for k, d in CLEAN.items():
        raw_counts[k] = int(d["make_raw"].astype(str).nunique())
        norm_counts[k] = int(d["make"].nunique())
        sets[k] = set(d["make"].dropna().unique()) - {"unknown"}
    inter = set.intersection(*sets.values()) if len(sets) > 1 else set()
    emit("7. make standardization", {"distinct raw": raw_counts, "distinct normalized": norm_counts,
                                     "makes common to all sources": len(inter)})
    for k, d in CLEAN.items():
        changed = d[d["make_raw"].astype(str).str.strip() != d["make"].astype(str)]
        pairs = changed.groupby(["make_raw", "make"]).size().sort_values(ascending=False).head(6)
        emit(f"7. make mapping examples {k}", {f"{a} -> {b}": int(c) for (a, b), c in pairs.items()})

    # transmission harmonization
    for k, d in CLEAN.items():
        t = d.groupby([d["trans_raw"].astype(str), d["transmission"]]).size().sort_values(ascending=False).head(8)
        emit(f"7. transmission mapping {k} (raw -> unified)", {f"{a} -> {b}": int(c) for (a, b), c in t.items()})

    # cylinders parsing (craigslist)
    if "craigslist" in CLEAN and "cylinders_raw" in CLEAN["craigslist"]:
        d = CLEAN["craigslist"]
        t = d.groupby([d["cylinders_raw"].astype(str), d["cylinders"].astype(str)]).size().sort_values(ascending=False).head(8)
        emit("7. cylinders parsing craigslist", {f"{a} -> {b}": int(c) for (a, b), c in t.items()})

    # feature construction + normalization examples
    for k, d in CLEAN.items():
        age = (d["listing_year"] - d["year"]).clip(lower=0)
        km = d["km"]
        ex = pd.DataFrame({
            "year": d["year"], "listing_year": d["listing_year"], "age": age,
            "km": km.round(0),
            "km_minmax": ((km - km.min()) / (km.max() - km.min())).round(4),
            "km_z": ((km - km.mean()) / km.std()).round(3),
            "km_decimal": (km / 10 ** int(np.ceil(np.log10(km.abs().max() + 1)))).round(4),
            "price_cad": d["price_cad"].round(0), "log_price": np.log(d["price_cad"]).round(3),
        }).head(4)
        emit(f"7. feature construction + normalization examples {k}", ex)
        emit(f"7. km stats {k} (for normalization formulas)",
             {"min": r(km.min(), 0), "max": r(km.max(), 0), "mean": r(km.mean(), 0), "std": r(km.std(), 0),
              "decimal_j": int(np.ceil(np.log10(km.abs().max() + 1)))})

    # one-hot dimensionality
    for k, d in CLEAN.items():
        dims = {c: int(d[c].nunique()) for c in ["fuel", "transmission", "drive", "type", "condition",
                                                  "title_status", "make", "model"] if c in d.columns}
        emit(f"7. categorical cardinality {k} (one-hot width)", dims)


transform_report()


@safe
def pooled_summary():
    rows = {}
    for k, d in CLEAN.items():
        keep = ~MASKS[k]["iqr"] & ~MASKS[k]["rule"] if MASKS.get(k) else slice(None)
        x = d[keep]
        rows[k] = {"rows_after_cleaning": int(len(x)), "median_price_cad": r(x["price_cad"].median(), 0),
                   "median_km": r(x["km"].median(), 0), "median_year": r(x["year"].median(), 0)}
    emit("8. per-source summary after null handling + rule/IQR removal", rows)


pooled_summary()


# ---------------------------------------------------------------------------
# 9. DC/DT effect preview: simple model with vs without cleaning/transformation
# ---------------------------------------------------------------------------
@safe
def dcdt_preview():
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, r2_score
    if CL is None or "craigslist" not in CLEAN:
        return
    raw = H["craigslist"].copy()
    raw = raw[raw["price_cad"].notna() & raw["year"].notna()]
    # fixed test set: minimally valid rows only (price 1k-80k USD equiv, km present)
    valid = raw["price_usd"].between(1000, 80000) & raw["km"].between(1, 2e6)
    idx_train, idx_test = train_test_split(raw.index[valid], test_size=0.2, random_state=0)
    idx_train_raw = raw.index.difference(idx_test)     # raw train keeps all the dirt
    test = raw.loc[idx_test]

    def feats(d, transformed):
        age = (d["listing_year"] - d["year"]).clip(lower=0)
        km = d["km"].fillna(0)
        if transformed:
            return np.column_stack([age, age ** 2, np.log1p(km)])
        return np.column_stack([d["year"], km])

    out = {}
    clean_train = CLEAN["craigslist"].loc[CLEAN["craigslist"].index.intersection(idx_train)]
    m = MASKS["craigslist"]
    clean_train = clean_train[~(m["rule"] | m["iqr"]).reindex(clean_train.index, fill_value=False)]
    variants = {
        "raw": (raw.loc[idx_train_raw], False),
        "DC": (clean_train, False),
        "DT": (raw.loc[idx_train_raw], True),
        "DC+DT": (clean_train, True),
    }
    for name, (tr, tf) in variants.items():
        y = np.log(tr["price_cad"].clip(lower=1)) if tf else tr["price_cad"]
        Xtr, Xte = feats(tr, tf), feats(test, tf)
        for mname, model in [("linear", LinearRegression()), ("hgb", HistGradientBoostingRegressor(random_state=0))]:
            model.fit(Xtr, y)
            p = model.predict(Xte)
            if tf:
                p = np.exp(p)
            out[f"{name}/{mname}"] = {"MAE_cad": r(mean_absolute_error(test["price_cad"], p), 0),
                                      "R2": r(r2_score(test["price_cad"], p), 3), "n_train": len(tr)}
    emit("9. DC/DT preview craigslist (same fixed test set; features: year/age + km only)", out)


dcdt_preview()

emit("done", f"{time.time() - T0:.0f}s")
