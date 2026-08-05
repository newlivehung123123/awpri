"""
AWPRI — source availability check.

Reports what can actually be retrieved from this machine right now. Retrieves
nothing into the pipeline and writes no dataset; it only establishes which
collection route the rebuild should take.

Three questions:
  1. Is the FAOSTAT API reachable, and do the QCL and FBS queries return rows?
  2. Does the local FBS bulk file cover all 25 countries, or is Japan still absent?
  3. Is the V-Dem v15 file present and does it cover 2010-2022 for all 25?

Run:  python3 src/check_sources.py
"""

import os
import sys
import json
import socket
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import FAO_CODES, FAO_NAMES, ISO2_LIST, ISO3_LIST, NAMES, VDEM_PATH

import requests
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAOSTAT_BASE = "https://fenixservices.fao.org/faostat/api/v1/en/data"
YEARS = list(range(2010, 2023))

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__).info

verdict = {}


def rule(title):
    log("")
    log("=" * 72)
    log(title)
    log("=" * 72)


# --- 1. FAOSTAT ------------------------------------------------------------
rule("1. FAOSTAT API")

try:
    ip = socket.gethostbyname("fenixservices.fao.org")
    log(f"  DNS resolves to {ip}")
    dns_ok = True
except Exception as exc:
    log(f"  DNS FAILED: {exc}")
    log("  (this is the failure that silently triggered the old fallbacks)")
    dns_ok = False

verdict["faostat_api"] = False
if dns_ok:
    probes = [
        ("QCL", {"item": "1746", "element": "5321"}, "slaughtered animals"),
        ("FBS", {"item": "2943", "element": "645"}, "meat supply"),
        ("FBS", {"item": "2901", "element": "684"}, "protein supply"),
    ]
    ok = 0
    for dataset, params, label in probes:
        params.update({
            "area": ",".join(str(FAO_CODES[c]) for c in ISO2_LIST),
            "year": ",".join(str(y) for y in YEARS),
            "output_type": "json",
        })
        try:
            r = requests.get(f"{FAOSTAT_BASE}/{dataset}", params=params, timeout=45)
            r.raise_for_status()
            rows = r.json().get("data", [])
            areas = {row.get("Area") for row in rows}
            log(f"  {dataset:4s} {label:22s} {len(rows):>6d} rows | {len(areas)} areas")
            if rows:
                ok += 1
        except Exception as exc:
            log(f"  {dataset:4s} {label:22s} FAILED: {exc}")
    verdict["faostat_api"] = ok == len(probes)


# --- 2. local FBS bulk file ------------------------------------------------
rule("2. Local FAOSTAT FBS bulk file")

csv_path = os.path.join(BASE_DIR, "data", "raw", "faostat_protein.csv")
verdict["fbs_csv_complete"] = False
if not os.path.exists(csv_path):
    log(f"  MISSING: {csv_path}")
else:
    size = os.path.getsize(csv_path) / 1e6
    df = pd.read_csv(csv_path, encoding="latin-1", low_memory=False)
    df.columns = df.columns.str.strip()
    log(f"  {csv_path}")
    log(f"  {size:.0f} MB | {len(df):,} rows | {df['Area'].nunique()} areas")

    ycols = sorted(c for c in df.columns if c.startswith("Y") and c[1:].isdigit())
    log(f"  year columns: {ycols[0]} to {ycols[-1]}")

    present = dict(zip(df["Area Code"], df["Area"]))
    absent, mismatched = [], []
    for iso2, code in sorted(FAO_CODES.items()):
        seen = present.get(code)
        if seen is None:
            absent.append(f"{iso2} ({NAMES[iso2]}, code {code})")
        elif seen.strip() != FAO_NAMES[code]:
            mismatched.append(f"{iso2}: expected {FAO_NAMES[code]!r}, file has {seen!r}")

    if absent:
        log(f"  ABSENT from file ({len(absent)}): " + "; ".join(absent))
    if mismatched:
        log(f"  NAME MISMATCH ({len(mismatched)}): " + "; ".join(mismatched))
    if not absent and not mismatched:
        log("  all 25 countries present and correctly identified")

    # per-country year coverage for the protein ratio
    p = df[df["Element"] == "Protein supply quantity (g/capita/day)"]
    veg = p[p["Item"] == "Vegetal Products"].set_index("Area Code")
    ani = p[p["Item"] == "Animal Products"].set_index("Area Code")
    gaps = {}
    for iso2, code in FAO_CODES.items():
        if code not in veg.index or code not in ani.index:
            gaps[iso2] = "all"
            continue
        miss = [y for y in YEARS
                if pd.isna(veg.loc[code].get(f"Y{y}")) or pd.isna(ani.loc[code].get(f"Y{y}"))]
        if miss:
            gaps[iso2] = f"{min(miss)}-{max(miss)} ({len(miss)} yrs)"
    if gaps:
        log(f"  gaps within {YEARS[0]}-{YEARS[-1]}: " +
            "; ".join(f"{k}: {v}" for k, v in sorted(gaps.items())))
    else:
        log(f"  complete for {YEARS[0]}-{YEARS[-1]}")
    verdict["fbs_csv_complete"] = not absent and not mismatched and not gaps


# --- 3. V-Dem --------------------------------------------------------------
rule("3. V-Dem v15")

vdem_path = os.path.join(BASE_DIR, VDEM_PATH)
verdict["vdem_complete"] = False
if not os.path.exists(vdem_path):
    log(f"  MISSING: {vdem_path}")
else:
    cols = ["country_text_id", "year", "v2x_rule", "v2cseeorgs", "v2csprtcpt", "v2x_civlib"]
    v = pd.read_csv(vdem_path, usecols=cols)
    v = v[v["country_text_id"].isin(ISO3_LIST) & v["year"].isin(YEARS)]
    log(f"  {len(v)} rows for 25 countries x {len(YEARS)} years "
        f"(expected {len(ISO2_LIST) * len(YEARS)})")
    nulls = {c: int(v[c].isna().sum()) for c in cols[2:] if v[c].isna().any()}
    log(f"  missing values: {nulls if nulls else 'none'}")
    verdict["vdem_complete"] = len(v) == len(ISO2_LIST) * len(YEARS) and not nulls


# --- 4. OpenAlex -----------------------------------------------------------
rule("4. OpenAlex API (Layer 3)")

verdict["openalex"] = False
try:
    r = requests.get(
        "https://api.openalex.org/works",
        params={"filter": "publication_year:2020,title.search:animal welfare",
                "per-page": 1},
        headers={"User-Agent": "AWPRI academic research (mailto:jasehung123@gmail.com)"},
        timeout=30,
    )
    r.raise_for_status()
    n = r.json()["meta"]["count"]
    log(f"  reachable | sample query returned count = {n:,}")
    verdict["openalex"] = True
except Exception as exc:
    log(f"  FAILED: {exc}")


# --- summary ---------------------------------------------------------------
rule("SUMMARY")
for k, ok in verdict.items():
    log(f"  {k:22s} {'OK' if ok else 'NOT USABLE AS IS'}")

log("")
if verdict["faostat_api"]:
    log("  -> FAOSTAT API works. Collect VAR_01/02/05/07 live; no bulk file needed.")
elif verdict["fbs_csv_complete"]:
    log("  -> API down but the bulk file is complete. Collect from the bulk file.")
else:
    log("  -> Neither route is complete. The bulk FBS file needs re-downloading in")
    log("     full (it is missing Japan), or the API has to come back up.")
    log("     Download page: https://www.fao.org/faostat/en/#data/FBS  (All Data Normalized)")
log("")
