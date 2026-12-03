"""
AWPRI — download the FAOSTAT bulk files.

The FAOSTAT API host (fenixservices.fao.org) has been answering HTTP 521 for
several days: Cloudflare is up but cannot reach FAO's origin server. The bulk
host (bulks-faostat.fao.org) is a different service and is currently working, so
the panel can be built from the bulk files instead of the API. Nothing in the
pipeline changes except where the rows come from.

Two files:

  QCL  Production_Crops_Livestock_E_All_Data_(Normalized).zip   ~32 MB
       Producing Animals/Slaughtered, for VAR_01. This is the file the pipeline
       has never actually had: data/raw/faostat_qcl_slaughter.json is two bytes
       long and contains an empty list, which is what the old silent fallback
       left behind when the API call failed.

  FBS  FoodBalanceSheets_E_All_Data_(Normalized).zip             ~52 MB
       Food supply, for VAR_02, VAR_05 and VAR_07. A copy is already extracted
       at data/raw/faostat_protein.csv, but Japan is absent from it, and it is
       not known whether that is FAO's coverage or a partial download. This
       script fetches a fresh copy to settle the question, and assumes nothing.

The download is resumable and verified: the file is written to a .part file,
the size is checked against the Content-Length the server advertised, and only
then is it moved into place. A truncated download that is silently accepted
would look exactly like a country with missing years.

Run:  python3 src/download_faostat_bulk.py

Roughly 85 MB over the network and about 1.5 GB on disk once extracted. Both
extracted CSVs go to data/raw/. The existing faostat_protein.csv is left alone;
the new FBS extract is written beside it as faostat_fbs_bulk.csv so the two can
be compared before anything is replaced.
"""

import os
import sys
import time
import zipfile
import logging
import urllib.parse
import urllib.request
import urllib.error

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
BULK_BASE = "https://bulks-faostat.fao.org/production"
TIMEOUT = 120
CHUNK = 1 << 20

# Contact address for the request header, read from the environment so that no
# address is committed with the code. Without it the request carries the project
# name alone.
CONTACT = os.environ.get("AWPRI_CONTACT_EMAIL", "").strip()
USER_AGENT = (f"AWPRI academic research (mailto:{CONTACT})" if CONTACT
              else "AWPRI academic research")

# (url filename, extracted name in data/raw, what it is for)
FILES = [
    ("Production_Crops_Livestock_E_All_Data_(Normalized).zip",
     "faostat_qcl_bulk.csv",
     "QCL — producing/slaughtered animals, VAR_01"),
    ("FoodBalanceSheets_E_All_Data_(Normalized).zip",
     "faostat_fbs_bulk.csv",
     "FBS — food supply, VAR_02/05/07"),
    ("Population_E_All_Data_(Normalized).zip",
     "faostat_pop_bulk.csv",
     "OA — annual population, the denominator for VAR_01"),
    ("Macro-Statistics_Key_Indicators_E_All_Data_(Normalized).zip",
     "faostat_macro_bulk.csv",
     "MK — annual GDP, the denominator for VAR_15 and the income control"),
    ("Environment_LivestockPatterns_E_All_Data_(Normalized).zip",
     "faostat_lsp_bulk.csv",
     "Livestock Patterns — LSU per ha and LSU stocks, VAR_16 and the VAR_20 denominator"),
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class DownloadFailed(RuntimeError):
    """The file could not be retrieved intact. Never caught; the run aborts.

    A partial FAOSTAT file is more dangerous than no file at all, because the
    rows it does contain are valid and the countries it lost look like genuine
    gaps in FAO's coverage.
    """


def human(n):
    return f"{n / 1e6:.1f} MB"


def download(name, dest, retries=3):
    """Fetch one bulk zip, resuming a part-file if one is already there."""
    url = f"{BULK_BASE}/{urllib.parse.quote(name)}"
    part = dest + ".part"

    for attempt in range(1, retries + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        if have:
            req.add_header("Range", f"bytes={have}-")
            logger.info("  resuming from %s", human(have))
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                declared = resp.headers.get("Content-Length")
                total = (int(declared) + have) if declared else None
                mode = "ab" if resp.status == 206 else "wb"
                if mode == "wb":
                    have = 0
                logger.info("  HTTP %s, %s to fetch", resp.status,
                            human(total) if total else "unknown size")
                got = have
                last = time.time()
                with open(part, mode) as fh:
                    while True:
                        chunk = resp.read(CHUNK)
                        if not chunk:
                            break
                        fh.write(chunk)
                        got += len(chunk)
                        if time.time() - last > 5:
                            pct = f" ({got / total * 100:.0f}%)" if total else ""
                            logger.info("  %s%s", human(got), pct)
                            last = time.time()
            if total and got != total:
                raise DownloadFailed(
                    f"{name}: got {human(got)} but the server declared "
                    f"{human(total)}. The file is truncated; not keeping it.")
            os.replace(part, dest)
            logger.info("  downloaded %s → %s", human(got), os.path.basename(dest))
            return dest
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning("  attempt %d/%d failed: %s", attempt, retries, exc)
            if attempt == retries:
                raise DownloadFailed(
                    f"{name}: could not download after {retries} attempts ({exc}). "
                    f"The bulk host may be down as well as the API. Any .part file "
                    f"is kept so a later run resumes and does not restart."
                ) from exc
            time.sleep(5 * attempt)


def _copy_member(zf, src, dest):
    with zf.open(src) as fin, open(dest, "wb") as fout:
        while True:
            chunk = fin.read(CHUNK)
            if not chunk:
                break
            fout.write(chunk)
    return dest


def extract(zip_path, out_name):
    """Pull the data CSV, and FAO's own code tables, out of the zip.

    A bulk zip holds one data file plus the lookup tables FAO publishes with it
    (AreaCodes, ItemCodes, Elements, Flags). The data file is named after the
    zip; the others are named for what they list. Matching on the zip name is
    exact, so there is nothing to guess.

    The lookup tables are kept and not discarded. Every area, item and
    element code the pipeline uses can then be checked against FAO's own
    published list instead of against a dictionary typed by hand, which is how
    the five wrong country codes survived unnoticed for months.
    """
    stem = os.path.splitext(os.path.basename(zip_path))[0]
    with zipfile.ZipFile(zip_path) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        data = [n for n in members
                if os.path.splitext(os.path.basename(n))[0] == stem]
        if len(data) != 1:
            raise DownloadFailed(
                f"{os.path.basename(zip_path)}: expected the data CSV to be named "
                f"{stem}.csv, found {len(data)} matches among {members}. "
                f"Not guessing which one to use.")

        src = data[0]
        dest = os.path.join(RAW_DIR, out_name)
        logger.info("  extracting %s (%s)", src, human(zf.getinfo(src).file_size))
        _copy_member(zf, src, dest)
        logger.info("  extracted → data/raw/%s (%s)", out_name,
                    human(os.path.getsize(dest)))

        prefix = os.path.splitext(out_name)[0]
        for member in members:
            if member == src:
                continue
            kind = os.path.basename(member).rsplit("_", 1)[-1].lower()
            lookup = os.path.join(RAW_DIR, f"{prefix}_{kind}")
            _copy_member(zf, member, lookup)
            logger.info("  lookup    → data/raw/%s", os.path.basename(lookup))
    return dest


def report(path):
    """Say what arrived, in the terms the panel actually needs.

    Read in chunks. The normalized QCL file is 545 MB and holds about 30
    million rows, and the only questions being asked of it here are which areas
    and which years are in it.
    """
    import pandas as pd
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from panel_config import FAO_CODES, NAMES

    rows, areas, years = 0, set(), set()
    names = {}
    for chunk in pd.read_csv(path, encoding="latin-1", chunksize=2_000_000,
                             usecols=["Area Code", "Area", "Year"],
                             dtype={"Area Code": "Int64", "Year": "Int64"}):
        rows += len(chunk)
        areas.update(chunk["Area Code"].dropna().astype(int))
        years.update(chunk["Year"].dropna().astype(int))
        names.update(zip(chunk["Area Code"], chunk["Area"]))

    logger.info("  %s rows, %d areas, years %d-%d",
                f"{rows:,}", len(areas), min(years), max(years))

    absent, mismatched = [], []
    for iso2 in sorted(FAO_CODES):
        code = FAO_CODES[iso2]
        if code not in areas:
            absent.append(f"{iso2} ({NAMES[iso2]}, code {code})")
        else:
            mismatched.append(f"{iso2}={names.get(code)}")
    if absent:
        logger.warning("  MISSING from this file (%d of 25): %s",
                       len(absent), "; ".join(absent))
    else:
        logger.info("  all 25 panel countries present")
    logger.info("  codes resolve to: %s", ", ".join(mismatched))


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    logger.info("=" * 70)
    logger.info("FAOSTAT BULK DOWNLOAD")
    logger.info("API host is returning 521; using the bulk host instead")
    logger.info("=" * 70)

    for name, out_name, purpose in FILES:
        logger.info("")
        logger.info("%s", purpose)
        zip_path = os.path.join(RAW_DIR, name)
        if os.path.exists(zip_path):
            logger.info("  zip already present (%s), skipping download",
                        human(os.path.getsize(zip_path)))
        else:
            download(name, zip_path)
        csv_path = extract(zip_path, out_name)
        report(csv_path)

    logger.info("")
    logger.info("=" * 70)
    logger.info("Done. The zips are kept in data/raw/ so a re-run costs nothing;")
    logger.info("delete them once the panel is rebuilt if the space is wanted.")
    logger.info("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except DownloadFailed as exc:
        logger.error("DOWNLOAD ABORTED: %s", exc)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning("Interrupted. Part-files are kept; re-run to resume.")
        sys.exit(130)
