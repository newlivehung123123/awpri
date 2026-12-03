"""
AWPRI — collect the documented animal welfare legislation events from FAOLEX.

What this is for
----------------
Layer 2 is called Policy Trajectory and, in the published version, contained no
policy. VAR_03 and VAR_06 were both built on V-Dem's v2xpe_exlpol, Exclusion by
Political Group, which measures the political exclusion of human groups; VAR_03
used the level and VAR_06 its annual first difference, and both entered with the
sign inverted, so the countries with the strongest animal welfare statutes scored
as the highest risk. VAR_08 was one hand-assigned number per country repeated
across every year. Three of the four variables in the layer are withdrawn.

This script builds the replacement: a dated table of statutory instruments, one
row per instrument, each with a citable record identifier and a public URL, so
that the count for any country-year can be checked line by line by a reader who
does not trust it.

Source
------
FAOLEX, the FAO legal database. Bulk download, complete collection:

    https://faolex.fao.org/docs/opendata/FAOLEX_All.zip     ~89 MB

The 2022 edition used the release last updated 01.04.2026, with 220,261
records. The 2024 edition uses the release generated on 3 October 2026 and
downloaded on 2 December 2026, with 225,695 records.

    "© FAO. FAOLEX Database. Complete Collection. License: CC BY-NC-SA 3.0 IGO.
     Extracted from: www.fao.org/faolex/opendata. Date of Access: 02.12.2026."

The complete collection is used and not the Agriculture subset, which is
half the size and covers the Livestock domain. The inclusion rule below is
defined on FAO's keyword vocabulary, so filtering by domain first would make it
depend on FAO's domain assignment as well, and instruments on animal
experimentation, transport and companion animals sit outside the agricultural
domains. The 2022 edition's run log reports how the matched instruments
distribute across domains. The release generated on 3 October 2026 has no
Domain column, so the 2024 edition's run cannot report that distribution.

The inclusion rule
------------------
An instrument enters the table when FAOLEX's own Keywords field carries the
controlled term "animal welfare". That term is in FAOLEX's published glossary as
a distinct entry, separate from "animal health", "animal production", "animal
by-products" and "slaughtering". The rule is therefore not a text search over
titles and abstracts written by me; it is FAO's indexers having read the
instrument and classified it. A reader can reproduce the same set from the FAOLEX
web interface without this script.

Everything that matches is written, with its type of text, its dates and its
repeal flag as columns. The decision about what counts as an event for the index
— binding instruments only, or policies and guidelines too; enacted, or in force
— belongs to panel_layer2.py, not here. Collection collects.

The European Union problem
--------------------------
Eight of the 24 panel countries are EU member states. Their farm animal
welfare law is largely made at EU level: Directive 98/58/EC on farmed animals,
1099/2009 on slaughter, 1/2005 on transport. FAOLEX files those under the
European Union as a regional organization, not under Denmark or Poland. Counting
national instruments alone would therefore record eight countries as legislating
far less than they do, and the error would be systematic and not random.

EU instruments are collected too and flagged with country_iso2 = "EU". They are
not silently added to member states here, because whether to attribute them, and
from which date, is an analytical decision that has to be stated in the paper and
tested both ways.

The coverage denominator
------------------------
FAOLEX is a database of what FAO has indexed, not a census of what exists. A
country with few matched instruments may legislate little or may be covered
thinly. The two are not distinguishable from the matched count alone, so the
script also writes every country's total FAOLEX record count by year, whatever
the subject. That is the same denominator logic Layer 3 uses for publication
counts, and it lets the paper report the matched count as a share of what FAOLEX
holds for that country as well as in absolute terms.

Run:  python3 src/collect_faolex.py

About 89 MB over the network, roughly 350 MB on disk once extracted. The zip is
kept so a re-run costs nothing. Writes:

    data/raw/faolex_events.csv    one row per matched instrument
    data/raw/faolex_totals.csv    country-year record totals, the denominator
    logs/faolex_collection.txt    the run log, including every check below
"""

import os
import re
import sys
import csv
import time
import zipfile
import logging
import urllib.request
import urllib.error
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import NAMES, PANEL_COUNTRIES, PANEL_YEARS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
LOG_PATH = os.path.join(BASE_DIR, "logs", "faolex_collection.txt")
EVENTS_PATH = os.path.join(RAW_DIR, "faolex_events.csv")
TOTALS_PATH = os.path.join(RAW_DIR, "faolex_totals.csv")

ZIP_URL = "https://faolex.fao.org/docs/opendata/FAOLEX_All.zip"
ZIP_PATH = os.path.join(RAW_DIR, "FAOLEX_All.zip")
CSV_PATH = os.path.join(RAW_DIR, "faolex_all.csv")

CITATION = ("© FAO. FAOLEX Database. Complete Collection. "
            "License: CC BY-NC-SA 3.0 IGO. "
            "Extracted from: www.fao.org/faolex/opendata.")

TIMEOUT = 180
CHUNK = 1 << 20

# Contact address for the request header, read from the environment so that no
# address is committed with the code. Without it the request carries the project
# name alone.
CONTACT = os.environ.get("AWPRI_CONTACT_EMAIL", "").strip()
USER_AGENT = (f"AWPRI academic research (mailto:{CONTACT})" if CONTACT
              else "AWPRI academic research")

# The controlled term. Lower case, matched as a substring of the keywords cell.
# No other entry in the FAOLEX glossary contains it, which the run checks rather
# than assumes: report_keyword_vocabulary lists every distinct keyword token in
# the file containing "welfare", so a second term would be visible in the log.
KEYWORD = "animal welfare"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
lines = []


def log(msg=""):
    logger.info("%s", msg)
    lines.append(str(msg))


class SourceUnavailable(RuntimeError):
    """FAOLEX could not be read, or does not hold what this script needs.

    Never caught. A partial or misread legal table is worse than none, because
    a country with zero rows looks like a country that has not legislated.
    """


def human(n):
    return f"{n / 1e6:.1f} MB"


# ── 1. the file ───────────────────────────────────────────────────────────────

def download():
    """Fetch the bulk zip, resuming a part-file, verifying the declared size."""
    if os.path.exists(ZIP_PATH):
        log(f"  zip already present ({human(os.path.getsize(ZIP_PATH))}), "
            f"skipping download")
        return
    part = ZIP_PATH + ".part"
    for attempt in range(1, 4):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(ZIP_URL, headers={"User-Agent": USER_AGENT})
        if have:
            req.add_header("Range", f"bytes={have}-")
            log(f"  resuming from {human(have)}")
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                declared = resp.headers.get("Content-Length")
                total = (int(declared) + have) if declared else None
                mode = "ab" if resp.status == 206 else "wb"
                if mode == "wb":
                    have = 0
                log(f"  HTTP {resp.status}, "
                    f"{human(total) if total else 'unknown size'} to fetch, "
                    f"last modified {resp.headers.get('Last-Modified')}")
                got, last = have, time.time()
                with open(part, mode) as fh:
                    while True:
                        buf = resp.read(CHUNK)
                        if not buf:
                            break
                        fh.write(buf)
                        got += len(buf)
                        if time.time() - last > 5:
                            pct = f" ({got / total * 100:.0f}%)" if total else ""
                            log(f"  {human(got)}{pct}")
                            last = time.time()
            if total and got != total:
                raise SourceUnavailable(
                    f"got {human(got)} but the server declared {human(total)}. "
                    f"Truncated; not keeping it.")
            os.replace(part, ZIP_PATH)
            log(f"  downloaded {human(got)} → data/raw/{os.path.basename(ZIP_PATH)}")
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            log(f"  attempt {attempt}/3 failed: {exc}")
            if attempt == 3:
                raise SourceUnavailable(
                    f"could not download FAOLEX after 3 attempts ({exc}). Any "
                    f".part file is kept so a later run resumes.") from exc
            time.sleep(5 * attempt)


def extract():
    """Pull the data file out of the zip, whatever FAO named it."""
    if os.path.exists(CSV_PATH):
        log(f"  extract already present ({human(os.path.getsize(CSV_PATH))})")
        return
    with zipfile.ZipFile(ZIP_PATH) as zf:
        members = [n for n in zf.namelist()
                   if n.lower().endswith((".csv", ".tsv", ".txt"))
                   and not n.startswith("__MACOSX")]
        if len(members) != 1:
            raise SourceUnavailable(
                f"expected one data file in the zip, found {len(members)}: "
                f"{zf.namelist()}. Not guessing which one to use.")
        src = members[0]
        log(f"  extracting {src} ({human(zf.getinfo(src).file_size)})")
        with zf.open(src) as fin, open(CSV_PATH, "wb") as fout:
            while True:
                buf = fin.read(CHUNK)
                if not buf:
                    break
                fout.write(buf)
    log(f"  extracted → data/raw/{os.path.basename(CSV_PATH)} "
        f"({human(os.path.getsize(CSV_PATH))})")


def sniff():
    """Encoding and delimiter, decided from the header line and reported.

    Neither is documented on FAO's Open Data page, so both are established from
    the file and written into the log. A wrong delimiter would put the whole row
    in one column and every keyword test would fail silently.
    """
    with open(CSV_PATH, "rb") as fh:
        head = fh.read(1 << 16)
    encoding = "utf-8"
    try:
        text = head.decode("utf-8")
    except UnicodeDecodeError:
        encoding = "latin-1"
        text = head.decode("latin-1")
    header = text.splitlines()[0]
    counts = {d: header.count(d) for d in [",", ";", "\t", "|"]}
    delim = max(counts, key=counts.get)
    if counts[delim] == 0:
        raise SourceUnavailable(
            f"no delimiter found in the header line: {header[:200]!r}")
    log(f"  encoding {encoding}, delimiter {delim!r} "
        f"(counts {counts}), header {len(header)} chars")
    return encoding, delim


# ── 2. the columns ────────────────────────────────────────────────────────────

# The metadata elements FAO documents at fao.org/faolex/opendata/metadata/en,
# mapped to the name used here. Matching is on the normalised header, so
# "Date of original text", "date_of_original_text" and "DateOfOriginalText" all
# resolve. Anything that does not resolve aborts the run with the actual header
# printed. No field is filled with nulls.
WANTED = {
    "record_id":      ["record id", "recordid", "faolex id", "id"],
    "record_url":     ["record url", "recordurl", "url"],
    "doc_url":        ["document url", "documenturl", "pdf url"],
    "title":          ["title", "title of text", "english title"],
    "date_original":  ["date of original text", "date of text", "date"],
    "date_amended":   ["last amended date", "date of consolidation",
                       "amendment date"],
    "country":        ["country/territory", "country territory", "country",
                       "countryterritory"],
    "region_org":     ["regional organizations", "regional organization",
                       "regional organisations", "regional organisation"],
    "subdivision":    ["territorial subdivision", "territorial subdivisions"],
    "type_of_text":   ["type of text", "typeoftext", "type"],
    "repealed":       ["repealed", "is repealed", "repeal"],
    "subject":        ["primary subject", "primary subjects", "subject"],
    "domain":         ["domain", "domains"],
    "keywords":       ["keywords", "keyword", "descriptors"],
}

# Present in the metadata list but not required to build the table. If FAO
# renames or drops one, the run should carry on and say so, not stop. The
# release generated on 3 October 2026 has no Domain column. Domain is reported
# and never used to select an instrument, so the run carries on without it.
OPTIONAL = {"doc_url", "date_amended", "subdivision", "subject", "region_org",
            "domain"}


def norm(s):
    """Lower case, punctuation to space, runs of space collapsed.

    The collapse is not cosmetic. FAOLEX writes the Netherlands as "Netherlands
    (Kingdom of the)", and replacing the bracket with a space leaves two spaces
    where the original had one, so an alias written with single spaces will not
    match. The first version of this function did not collapse and the run
    aborted on the Netherlands, which is the check behaving correctly and the
    normaliser behaving badly.
    """
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(s).lower())).strip()


# The Country/Territory and Regional organizations fields hold lists, not single
# values, separated by semicolons: 3,835 of the 220,261 records in the release
# last updated 01.04.2026 name more than one jurisdiction. Bilateral agreements
# are the common case — "Germany;
# Netherlands (Kingdom of the)" — and matching the whole cell would drop every
# one of them. Each part is matched separately, so a record naming two panel
# countries is one instrument for each of them.
MULTI_SEP = ";"


def split_field(value):
    """The normalised parts of a multi-valued FAOLEX field."""
    return [p for p in (norm(v) for v in str(value).split(MULTI_SEP)) if p]


def resolve_columns(header):
    """Map the file's headers onto the names used below, or abort."""
    lookup = {norm(h): h for h in header}
    resolved, missing = {}, []
    for name, candidates in WANTED.items():
        hit = next((lookup[norm(c)] for c in candidates if norm(c) in lookup), None)
        if hit is None:
            (resolved.setdefault(name, None) if name in OPTIONAL
             else missing.append(name))
            if name in OPTIONAL:
                log(f"    {name:14s} not in this release — carrying on without it")
            continue
        resolved[name] = hit
        log(f"    {name:14s} <- {hit!r}")
    if missing:
        raise SourceUnavailable(
            f"FAOLEX has no column for {missing}. The file's actual headers are: "
            f"{list(header)}. Add the right spelling to WANTED. Do not let "
            f"these fields fill with nulls.")
    return resolved


# ── 3. the countries ──────────────────────────────────────────────────────────

# FAOLEX names countries in UN style. Every spelling this script will accept is
# written out, and every panel country has to match exactly one distinct name in
# the file. The alternative — fuzzy matching — is how the FAOSTAT area codes came
# to read Ecuador for Denmark.
#
# Matching is exact against a whole part of the semicolon-separated list, which
# is what keeps the overseas territories out. FAOLEX carries "Netherlands
# Antilles (Netherlands)", "Aruba (Netherlands)" and "Curaçao (Netherlands)" as
# separate jurisdictions, and they are separate: they legislate for themselves.
# A substring test for "netherlands" would have folded all three into NL.
COUNTRY_ALIASES = {
    "AR": ["argentina"],
    "AU": ["australia"],
    "BR": ["brazil"],
    "CA": ["canada"],
    "CN": ["china"],
    "DE": ["germany"],
    "DK": ["denmark"],
    "ES": ["spain"],
    "FR": ["france"],
    "GB": ["united kingdom", "united kingdom of great britain and northern ireland"],
    "IN": ["india"],
    "IT": ["italy"],
    "KE": ["kenya"],
    "KR": ["republic of korea", "korea republic of", "south korea"],
    "MX": ["mexico"],
    "NG": ["nigeria"],
    "NL": ["netherlands kingdom of the", "netherlands", "the netherlands"],
    "NZ": ["new zealand"],
    "PL": ["poland"],
    "SE": ["sweden"],
    "TH": ["thailand"],
    "US": ["united states of america", "united states"],
    "VN": ["viet nam", "vietnam"],
    "ZA": ["south africa"],
    "JP": ["japan"],
    "DZ": ['algeria'],
    "AT": ['austria'],
    "AZ": ['azerbaijan'],
    "BY": ['belarus'],
    "CL": ['chile'],
    "CO": ['colombia'],
    "EG": ['egypt'],
    "ET": ['ethiopia'],
    "ID": ['indonesia'],
    "IR": ['iran islamic republic of'],
    "MY": ['malaysia'],
    "MA": ['morocco'],
    "MM": ['myanmar'],
    "NE": ['niger'],
    "PK": ['pakistan'],
    "PE": ['peru'],
    "PH": ['philippines'],
    "RO": ['romania'],
    "RU": ['russian federation'],
    "CH": ['switzerland'],
    "TZ": ['united republic of tanzania', 'zanzibar united republic of tanzania'],
    "TR": ['t rkiye'],
    "UA": ['ukraine'],
    "UY": ['uruguay'],
    "VE": ['venezuela bolivarian republic of'],
}

EU_ALIASES = ["european union", "european union eu", "eu",
              "european economic community", "european community",
              "european communities"]

# Panel countries bound by EU law over the window. The United Kingdom is in the
# list: it was a member state until 31 January 2020 and remained bound through
# the transition to 31 December 2020, so 11 of the 15 panel years are
# EU years for it. Austria and Romania were added with the 2024 edition and were
# member states throughout. That is a fact about the window, not a political statement,
# and it is why the attribution decision cannot be made with a single flag.
EU_MEMBERS = ["DE", "DK", "ES", "FR", "GB", "IT", "NL", "PL", "SE", "AT", "RO"]


def build_country_map(seen_countries, seen_regions):
    """{normalised FAOLEX name: iso2}, after checking every panel country is in.

    Reports which alias matched, and refuses to continue if a panel country has
    no match at all — a country silently absent from the map would be written
    into the paper as one with no animal welfare legislation.
    """
    mapping, absent = {}, []
    for iso2 in PANEL_COUNTRIES:
        hits = [a for a in COUNTRY_ALIASES[iso2] if a in seen_countries]
        if not hits:
            absent.append(iso2)
            continue
        for h in hits:
            mapping[h] = iso2
        log(f"    {iso2} {NAMES[iso2]:15s} <- "
            f"{', '.join(repr(h) for h in hits)}  "
            f"({sum(seen_countries[h] for h in hits):,} records)")
    if absent:
        stems = {a[:4] for iso2 in absent for a in COUNTRY_ALIASES[iso2]}
        close = sorted(n for n in seen_countries
                       if any(n.startswith(s) for s in stems))
        raise SourceUnavailable(
            f"{len(absent)} panel countries have no FAOLEX name: "
            f"{'; '.join(f'{c} ({NAMES[c]})' for c in absent)}. Names in the "
            f"file that begin similarly: {close[:20]}. FAOLEX holds "
            f"{len(seen_countries)} distinct country names in total. Add the "
            f"right spelling to COUNTRY_ALIASES; do not let a country through "
            f"with no rows.")

    eu = [a for a in EU_ALIASES if a in seen_regions]
    if eu:
        log(f"    EU European Union   <- {', '.join(repr(e) for e in eu)}  "
            f"({sum(seen_regions[e] for e in eu):,} records)")
    else:
        log("    EU European Union   <- no matching regional organization; "
            "member-state instruments only")
    return mapping, set(eu)


# ── 4. the pass over the file ─────────────────────────────────────────────────

YEAR_RE = re.compile(r"(1[89]\d\d|20\d\d)")


def parse_year(value):
    """The four-digit year from a FAOLEX date, or None.

    FAOLEX dates arrive in several shapes across the collection. No single
    format is assumed. Take the first plausible year in the string and record a
    miss when there is none, so the log says how many dates were unreadable.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    m = YEAR_RE.search(str(value))
    return int(m.group(1)) if m else None


def scan(encoding, delim):
    """One pass: resolve the columns, count every record, keep the matches.

    Read row by row with the csv module, so that 350 MB never enters pandas.
    Three things are collected at once because the file is large and reading it
    three times would be three times as slow: the country-year totals for every
    record whatever its subject, the distinct keyword tokens containing
    "welfare", and the matched rows themselves.
    """
    matches = []
    totals = {}
    seen_countries, seen_regions = {}, {}
    welfare_terms = {}
    types, domains = {}, {}
    n_rows = n_undated = 0

    with open(CSV_PATH, newline="", encoding=encoding, errors="replace") as fh:
        reader = csv.reader(fh, delimiter=delim)
        try:
            header = next(reader)
        except StopIteration:
            raise SourceUnavailable("the extracted file is empty")
        log("\n  column resolution:")
        cols = resolve_columns(header)
        idx = {name: header.index(h) for name, h in cols.items() if h is not None}

        def cell(row, name):
            i = idx.get(name)
            return row[i].strip() if i is not None and i < len(row) else ""

        for row in reader:
            if not row:
                continue
            n_rows += 1
            country_raw = cell(row, "country")
            region_raw = cell(row, "region_org")
            countries = split_field(country_raw)
            regions = split_field(region_raw)
            for c in countries:
                seen_countries[c] = seen_countries.get(c, 0) + 1
            for r in regions:
                seen_regions[r] = seen_regions.get(r, 0) + 1

            year = parse_year(cell(row, "date_original"))
            if year is None:
                n_undated += 1
            # The denominator is counted the same way as the numerator: a record
            # naming two countries counts once for each. Counting it once here
            # and twice above would make the share wrong in exactly the cases
            # the split was added for.
            for c in countries:
                totals[(c, year)] = totals.get((c, year), 0) + 1

            kw = cell(row, "keywords")
            kwl = kw.lower()
            if "welfare" in kwl:
                for tok in re.split(r"[;,|]", kw):
                    tok = tok.strip().lower()
                    if "welfare" in tok:
                        welfare_terms[tok] = welfare_terms.get(tok, 0) + 1
            if KEYWORD not in kwl:
                continue

            t = cell(row, "type_of_text")
            d = cell(row, "domain")
            types[t] = types.get(t, 0) + 1
            for part in re.split(r"[;|]", d):
                part = part.strip()
                if part:
                    domains[part] = domains.get(part, 0) + 1

            matches.append({
                "record_id": cell(row, "record_id"),
                "record_url": cell(row, "record_url"),
                "doc_url": cell(row, "doc_url"),
                "country_faolex": country_raw,
                "country_parts": countries,
                "region_parts": regions,
                "subdivision": cell(row, "subdivision"),
                "year_original": year,
                "year_amended": parse_year(cell(row, "date_amended")),
                "type_of_text": t,
                "repealed": cell(row, "repealed"),
                "subject": cell(row, "subject"),
                "domain": d,
                "keywords": kw,
                "title": cell(row, "title"),
            })

    log(f"\n  read {n_rows:,} records, {len(seen_countries)} distinct country "
        f"names, {n_undated:,} with no readable date")
    log(f"  {len(matches):,} carry the keyword {KEYWORD!r}")

    log("\n  every keyword token in the file containing 'welfare':")
    for tok, n in sorted(welfare_terms.items(), key=lambda kv: -kv[1]):
        log(f"    {n:6,}  {tok}")

    return matches, totals, seen_countries, seen_regions, types, domains


# ── 5. reporting ──────────────────────────────────────────────────────────────

def report_distribution(label, counts, limit=25):
    log(f"\n  matched instruments by {label}:")
    if not counts:
        log("    not in this release")
    for k, n in sorted(counts.items(), key=lambda kv: -kv[1])[:limit]:
        log(f"    {n:6,}  {k or '(blank)'}")


def report_coverage(events):
    """What the panel would actually get, country by country and year by year.

    This is the number that decides whether the variable is usable. A layer built
    on a series that is zero in most cells has the same problem the precision
    agriculture variable has, and the paper has to say so before building on it.
    """
    panel = events[events["country_iso2"].isin(PANEL_COUNTRIES)]
    win = panel[panel["year_original"].isin(PANEL_YEARS)]

    log(f"\n  in the panel window {PANEL_YEARS[0]}-{PANEL_YEARS[-1]}: "
        f"{len(win):,} instruments across {win['country_iso2'].nunique()} "
        f"of {len(PANEL_COUNTRIES)} countries")

    log(f"\n  per country: total in FAOLEX | before {PANEL_YEARS[0]} | "
        f"{PANEL_YEARS[0]}-{PANEL_YEARS[-1]} | "
        "years with at least one")
    for iso2 in PANEL_COUNTRIES:
        allc = panel[panel["country_iso2"] == iso2]
        pre = allc[allc["year_original"].fillna(0) < PANEL_YEARS[0]]
        inw = win[win["country_iso2"] == iso2]
        log(f"    {iso2} {NAMES[iso2]:15s} {len(allc):5d} {len(pre):6d} "
            f"{len(inw):6d} {inw['year_original'].nunique():4d}/{len(PANEL_YEARS)}")

    empty = [c for c in PANEL_COUNTRIES
             if len(win[win["country_iso2"] == c]) == 0]
    if empty:
        log(f"\n  no instrument in the window at all: "
            f"{', '.join(f'{c} ({NAMES[c]})' for c in empty)}")

    cells = len(PANEL_COUNTRIES) * len(PANEL_YEARS)
    filled = win.groupby(["country_iso2", "year_original"]).size()
    log(f"\n  country-years with at least one instrument: {len(filled)}/{cells} "
        f"({len(filled) / cells * 100:.0f}%)")

    # Sub-national instruments are not a nuisance category to be filtered out.
    # The United States has no general federal farm animal welfare statute, and
    # what protection exists is at state level: California's Proposition 12,
    # Massachusetts Question 3. Germany, Canada and Australia legislate partly
    # at Land, provincial and state level too. Counting only national
    # instruments would record those countries as doing less than they do, in
    # the same way that ignoring EU law would for the member states.
    sub = win[win["subdivision"].fillna("").str.strip() != ""]
    log(f"\n  of the {len(win):,} in the window, {len(sub):,} are sub-national")
    if len(sub):
        for iso2, n in sub["country_iso2"].value_counts().head(10).items():
            share = n / max(len(win[win["country_iso2"] == iso2]), 1) * 100
            log(f"    {iso2} {NAMES.get(iso2, iso2):15s} {n:5d}  "
                f"{share:3.0f}% of its instruments in the window")

    eu = events[events["country_iso2"] == "EU"]
    eu_win = eu[eu["year_original"].isin(PANEL_YEARS)]
    log(f"\n  European Union instruments: {len(eu):,} in total, {len(eu_win):,} "
        f"in the window. These bind {len(EU_MEMBERS)} panel countries "
        f"({', '.join(EU_MEMBERS)}) and FAOLEX does not count them under those "
        f"countries. If they are not attributed, those countries are recorded "
        f"as legislating less than they do; if they are, all nine move together "
        f"and the layer loses most of its between-country variation among them. "
        f"The paper has to report the index both ways.")


# ── 6. main ───────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    log("=" * 78)
    log(f"FAOLEX LEGISLATION EVENTS — {datetime.now().isoformat(timespec='seconds')}")
    log(CITATION)
    log(f"Inclusion rule: FAOLEX keyword field contains {KEYWORD!r}")
    log("=" * 78)

    log("\n--- 1. the file ---")
    download()
    extract()
    encoding, delim = sniff()

    log("\n--- 2. one pass over the collection ---")
    matches, totals, seen_countries, seen_regions, types, domains = scan(
        encoding, delim)
    if not matches:
        raise SourceUnavailable(
            f"no record in FAOLEX carries the keyword {KEYWORD!r}. Either the "
            f"keywords column resolved to the wrong field or FAO has renamed the "
            f"term. Check the 'welfare' token list above before changing KEYWORD.")

    log("\n--- 3. countries ---")
    cmap, eu_names = build_country_map(seen_countries, seen_regions)

    # One row per instrument per jurisdiction it applies to. A bilateral
    # agreement between two panel countries becomes two rows with the same
    # record_id, which is what a per-country count needs; the record_id column
    # is what lets a reader collapse them again.
    rows = []
    for m in matches:
        codes = {cmap[p] for p in m["country_parts"] if p in cmap}
        if not codes and any(p in eu_names for p in m["region_parts"]):
            codes = {"EU"}
        for code in sorted(codes):
            rows.append({**{k: v for k, v in m.items()
                            if k not in ("country_parts", "region_parts")},
                         "country_iso2": code})
    kept = pd.DataFrame(rows)
    if kept.empty:
        raise SourceUnavailable(
            "no matched instrument belongs to a panel country or the EU, which "
            "cannot be right for 3,657 matches worldwide. Check the country "
            "split before changing anything else.")
    n_instruments = kept["record_id"].nunique()
    log(f"\n  {n_instruments:,} of {len(matches):,} matched instruments belong "
        f"to a panel country or the EU; they produce {len(kept):,} country rows, "
        f"so {len(kept) - n_instruments:,} are listed for more than one of them")

    report_distribution("type of text", types)
    report_distribution("domain", domains)
    report_coverage(kept)

    out_cols = ["record_id", "country_iso2", "country_faolex", "subdivision",
                "year_original", "year_amended", "type_of_text", "repealed",
                "title", "subject", "domain", "keywords", "record_url",
                "doc_url"]
    kept = kept.sort_values(["country_iso2", "year_original", "record_id"])
    kept[out_cols].to_csv(EVENTS_PATH, index=False)
    log(f"\nSaved → data/raw/{os.path.basename(EVENTS_PATH)}  "
        f"{kept.shape[0]} rows x {len(out_cols)} cols")

    trows = [{"country_norm": c, "country_iso2": cmap.get(c), "year": y,
              "n_records": n}
             for (c, y), n in totals.items() if c in cmap and y is not None]
    tdf = pd.DataFrame(trows).sort_values(["country_iso2", "year"])
    tdf.to_csv(TOTALS_PATH, index=False)
    log(f"Saved → data/raw/{os.path.basename(TOTALS_PATH)}  "
        f"{tdf.shape[0]} rows, the coverage denominator")

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log(f"\nRetrieved {stamp} from {ZIP_URL}")
    log("=" * 78)

    with open(LOG_PATH, "a") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    try:
        main()
    except SourceUnavailable as exc:
        with open(LOG_PATH, "a") as fh:
            fh.write("\n".join(lines) + f"\nABORTED: {exc}\n")
        logger.error("FAOLEX COLLECTION ABORTED: %s", exc)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning("Interrupted. The .part file is kept; re-run to resume.")
        sys.exit(130)
