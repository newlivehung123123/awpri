"""
AWPRI — collect imports of livestock machinery from UN Comtrade, for VAR_20.

What is collected
-----------------
Three six-digit lines of the Harmonized System (HS), the customs nomenclature
every reporter uses:

  843410  milking machines
  843621  poultry incubators and brooders
  843629  poultry-keeping machinery other than incubators and brooders

Together these three lines are the equipment that mechanises the two most
intensive forms of animal farming, namely dairy and poultry. HS 847950
(industrial robots) was considered and is not used, because nothing in a
customs return says whether a robot went to a farm or to a car plant.

Where the values come from
--------------------------
The public preview endpoint of the UN Comtrade API, which needs no key:

  https://comtradeapi.un.org/public/v1/preview/C/A/HS

Two kinds of request are made, and every response is saved unchanged in
data/raw/comtrade_machinery/ so the values in the panel can be traced to a file.

  1. Reported imports. For each year 2010 to 2024, one request with the 40
     panel countries as reporters, partner 0 (the world), flow M. The value is
     the customs value of imports in current US dollars, cost, insurance and
     freight included (CIF).

  2. Mirror exports. Where a panel country reported no import of any of the
     three lines in a year, the country did not file a return to Comtrade for
     that year. For those country-years the collector asks for the exports of
     every other reporter with the panel country as partner, flow X, and sums
     them. Exports are valued free on board (FOB), so a mirror value omits
     freight and insurance and runs somewhat below the matching import figure.
     To size that difference, mirror exports are also collected for the
     reported years either side of each gap, and the ratio of mirror to
     reported value in those years is logged.

The deflator is the implicit GDP deflator of the United States, namely GDP in
current US dollars divided by GDP in constant 2015 US dollars, both taken from
the FAOSTAT Macro Indicators file already downloaded for the panel
(data/raw/faostat_macro_bulk.csv, area 231, item 22008, elements 6110 and
6184). VAR_20 is expressed in constant 2024 dollars so that bounds pooled across
years compare like with like.

Nothing here fills a value that no source reported. A country-year with neither
a reported import nor any partner export of the three lines is left missing and
the panel build stops on it.
"""

import os
import sys
import json
import time
import logging
import urllib.request
import urllib.error

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "data", "raw", "comtrade_machinery")
LOG_PATH = os.path.join(BASE_DIR, "logs", "comtrade_collection.txt")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import PANEL_COUNTRIES, PANEL_YEARS

API = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
MACRO_PATH = os.path.join(BASE_DIR, "data", "raw", "faostat_macro_bulk.csv")
USER_AGENT = "AWPRI academic research"
HS_CODES = ["843410", "843621", "843629"]
ROW_CAP = 500   # the preview endpoint returns at most 500 rows per request

# UN M49 codes as Comtrade uses them. Four differ from the ISO numeric code,
# namely France 251 (France with Monaco), India 699, Switzerland 757
# (Switzerland with Liechtenstein) and the United States 842 (with Puerto Rico
# and the US Virgin Islands).
M49 = {"AR": 32, "AU": 36, "BR": 76, "CA": 124, "CN": 156, "DE": 276,
       "DK": 208, "ES": 724, "FR": 251, "GB": 826, "IN": 699, "IT": 380,
       "JP": 392, "KE": 404, "KR": 410, "MX": 484, "NG": 566, "NL": 528,
       "NZ": 554, "PL": 616, "SE": 752, "TH": 764, "US": 842, "VN": 704,
       "ZA": 710, "AT": 40, "CH": 757, "CL": 152, "CO": 170, "EG": 818,
       "ET": 231, "ID": 360, "IR": 364, "MY": 458, "PH": 608, "PK": 586,
       "RO": 642, "RU": 643, "TR": 792, "UA": 804}

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
lines = []


def log(msg):
    logger.info(msg)
    lines.append(str(msg))


def fetch(url, path):
    """Fetch a URL once and keep the response; reuse it on later runs."""
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = resp.read()
            data = json.loads(body)
            with open(path, "wb") as fh:
                fh.write(body)
            time.sleep(2)
            return data
        except (urllib.error.URLError, TimeoutError, OSError,
                json.JSONDecodeError) as exc:
            logger.warning("  %s, attempt %d: %s", os.path.basename(path),
                           attempt + 1, repr(exc)[:160])
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"could not fetch {url}")


def rows_of(data, label):
    rows = data.get("data") or []
    if data.get("error"):
        raise RuntimeError(f"{label}: Comtrade error {data['error']}")
    if len(rows) >= ROW_CAP:
        raise RuntimeError(f"{label}: {len(rows)} rows, at the preview cap of "
                           f"{ROW_CAP}, so the response may be truncated")
    return rows


def reported_imports():
    codes = ",".join(str(M49[c]) for c in PANEL_COUNTRIES)
    inv = {v: k for k, v in M49.items()}
    values = {}
    for year in PANEL_YEARS:
        url = (f"{API}?reporterCode={codes}&period={year}&partnerCode=0"
               f"&cmdCode={','.join(HS_CODES)}&flowCode=M")
        path = os.path.join(OUT_DIR, f"imports_{year}.json")
        for r in rows_of(fetch(url, path), f"imports {year}"):
            if r["partnerCode"] != 0 or r["flowCode"] != "M":
                continue
            key = (inv[r["reporterCode"]], int(r["period"]), r["cmdCode"])
            if key in values:
                raise RuntimeError(f"duplicate import row {key}")
            values[key] = float(r["primaryValue"])
    return values


def mirror_exports(iso2, year):
    """Sum of every partner's reported exports to iso2 in year, by HS line."""
    out, reporters = {}, set()
    for hs in HS_CODES:
        url = (f"{API}?partnerCode={M49[iso2]}&period={year}"
               f"&cmdCode={hs}&flowCode=X")
        path = os.path.join(OUT_DIR, f"mirror_{iso2}_{year}_{hs}.json")
        for r in rows_of(fetch(url, path), f"mirror {iso2} {year} {hs}"):
            if r["flowCode"] != "X" or r["partnerCode"] != M49[iso2]:
                continue
            if r.get("partner2Code", 0) != 0 or r.get("motCode", 0) != 0 \
                    or r.get("customsCode", "C00") != "C00":
                continue
            out[hs] = out.get(hs, 0.0) + float(r["primaryValue"])
            reporters.add(r["reporterCode"])
    return out, reporters


def us_gdp_deflator():
    """US implicit GDP deflator, 2015 = 100, from FAOSTAT Macro Indicators."""
    import csv
    cur, const = {}, {}
    with open(MACRO_PATH, encoding="latin-1", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["Area Code"] != "231" or r["Item Code"] != "22008":
                continue
            y = int(r["Year"])
            if r["Element Code"] == "6110":
                cur[y] = float(r["Value"])
            elif r["Element Code"] == "6184":
                const[y] = float(r["Value"])
    return {y: 100 * cur[y] / const[y] for y in cur if y in const}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log("=" * 70)
    log(f"COMTRADE LIVESTOCK MACHINERY — {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")
    log(f"HS lines {', '.join(HS_CODES)} | {len(PANEL_COUNTRIES)} countries | "
        f"{PANEL_YEARS[0]}-{PANEL_YEARS[-1]}")
    log("=" * 70)

    imports = reported_imports()
    filed = {(c, y) for c, y, _ in imports}
    gaps = [(c, y) for c in PANEL_COUNTRIES for y in PANEL_YEARS
            if (c, y) not in filed]
    log(f"reported imports: {len(filed)} of "
        f"{len(PANEL_COUNTRIES) * len(PANEL_YEARS)} country-years")
    log("country-years with no import return: "
        + ", ".join(f"{c} {y}" for c, y in gaps))

    # Mirror exports for each gap, and for the nearest reported year on each
    # side, so the mirror-to-reported ratio can be measured for that country.
    rows = []
    checks = set()
    for c, y in gaps:
        checks.add((c, y))
        for step in (-1, 1):
            n = y + step
            while n in PANEL_YEARS and (c, n) not in filed:
                n += step
            if n in PANEL_YEARS:
                checks.add((c, n))
    for c, y in sorted(checks):
        mirror, reporters = mirror_exports(c, y)
        for hs, v in mirror.items():
            rows.append({"country_iso2": c, "year": y, "hs": hs,
                         "value_usd": v, "source": "mirror",
                         "n_partner_reporters": len(reporters)})
        if (c, y) in filed:
            own = sum(v for (cc, yy, _), v in imports.items()
                      if cc == c and yy == y)
            tot = sum(mirror.values())
            log(f"  check {c} {y}: reported {own:,.0f}, mirror {tot:,.0f}, "
                f"ratio {tot / own:.3f}")
        else:
            log(f"  gap   {c} {y}: mirror {sum(mirror.values()):,.0f} from "
                f"{len(reporters)} partner reporters")

    for (c, y, hs), v in imports.items():
        rows.append({"country_iso2": c, "year": y, "hs": hs,
                     "value_usd": v, "source": "reported",
                     "n_partner_reporters": None})

    defl = us_gdp_deflator()
    missing = [y for y in PANEL_YEARS if y not in defl]
    if missing:
        raise RuntimeError(f"US GDP deflator missing for {missing}")
    with open(os.path.join(OUT_DIR, "us_gdp_deflator.csv"), "w") as fh:
        fh.write("year,deflator_2015_100\n")
        for y in PANEL_YEARS:
            fh.write(f"{y},{defl[y]:.6f}\n")
    log("US GDP deflator (2015 = 100): "
        + ", ".join(f"{y} {defl[y]:.2f}" for y in PANEL_YEARS))

    import csv
    out = os.path.join(OUT_DIR, "machinery_values.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["country_iso2", "year", "hs",
                                           "value_usd", "source",
                                           "n_partner_reporters"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["country_iso2"], r["year"],
                                             r["source"], r["hs"])):
            w.writerow(r)
    log(f"saved {len(rows)} rows to {os.path.relpath(out, BASE_DIR)}")

    with open(LOG_PATH, "a") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
