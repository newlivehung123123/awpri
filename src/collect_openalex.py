"""
AWPRI — OpenAlex research-output collection for Layer 3.

Retrieves annual publication counts per country for four search constructs and
writes the raw counts. No normalisation, no risk transformation, no inversion is
applied here; those are decisions for the assembly step and are kept separate so
that the retrieved quantity and the constructed indicator can be audited apart
from each other.

Design rule: no fallbacks. The previous Layer 3 collector returned 0 when a
query failed, which is indistinguishable from a genuine count of zero, and in
practice Layer 3 never called OpenAlex at all: VAR_12 to VAR_15 were assumed
2022 values scaled backwards at fixed compound rates of 15 and 20 per cent, so
every country's year-on-year ratio was exactly 1.15 or 1.20. Here a failed query
aborts the run.

One request per country-construct. OpenAlex returns the whole publication-year
distribution for a filter through group_by, so the 15 panel years come back
in a single response and not in 15. That is 100 requests instead of 1,500.
It was verified against the per-year route before being adopted: Australia's
animal welfare counts for 2010 to 2022 are identical either way.

Because group_by returns the full year distribution for a successful query, a
year missing from the response is a true count of zero and not a failure
to retrieve. The two cases stay distinguishable: a failure raises.

Why a denominator is collected. Counting animal welfare papers per country
measures two things at once: how much of that work a country does, and how much
research the country produces in total. TOTAL_OUTPUT is retrieved so the
indicator can be expressed as a share of national output and the second effect
removed. Without it the measure is close to a proxy for research-system size.

Resumability. Each country-construct is appended as soon as it is retrieved, and
a re-run skips any that already has a complete set of panel years. An interrupted
run can be restarted without repeating work or losing it.

API key. Since February 2026 OpenAlex meters requests against a daily credit
budget. A list query costs 10 credits, so the 100 requests this script makes cost
1,000 credits, which is the entire allowance for an unauthenticated caller. A free
key raises the allowance to 100,000 credits a day and the run then costs one per
cent of it. Register at https://openalex.org/pricing and put the key in the
environment before running:

    export OPENALEX_API_KEY=your_key_here
    python3 src/collect_openalex.py

or write it to ~/.openalex_api_key, which is read automatically. The key is kept
outside the repository so it is not committed.

Output: data/raw/openalex_counts.csv
Runtime: about 3 minutes for 25 countries x 4 constructs.

Run:  python3 src/collect_openalex.py
"""

import os
import sys
import csv
import time
import json
import logging
import urllib.parse
import urllib.request
import urllib.error
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import ISO2_LIST, NAMES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(BASE_DIR, "data", "raw", "openalex_counts.csv")
LOG_PATH = os.path.join(BASE_DIR, "logs", "openalex_collection.txt")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_URL = "https://api.openalex.org/works"
# Contact address for OpenAlex's polite pool, read from the environment so that
# no address is committed with the code. The API key, not the address, sets the
# daily budget, so a run without the address loses nothing.
MAILTO = os.environ.get("AWPRI_CONTACT_EMAIL", "").strip()
USER_AGENT = (f"AWPRI academic research (mailto:{MAILTO})" if MAILTO
              else "AWPRI academic research")
REQUEST_DELAY = 1.0                    # 1 req/s; the polite pool 429s well below
                                       # its nominal 10/s, and 429 recovery is slow
YEARS = list(range(2010, 2025))        # panel window, see panel_config.PANEL_YEARS

KEY_FILE = os.path.expanduser("~/.openalex_api_key")
MAX_WAIT = 120                         # never sleep longer than this on a 429.
                                       # OpenAlex answers an exhausted budget with
                                       # Retry-After set to the seconds remaining
                                       # until midnight UTC, which on the first
                                       # run was 47,861 - 13 hours. Honouring
                                       # that literally looks identical to a hang.


def api_key():
    """The OpenAlex key from the environment, or from ~/.openalex_api_key."""
    key = os.environ.get("OPENALEX_API_KEY", "").strip()
    if not key and os.path.exists(KEY_FILE):
        with open(KEY_FILE, encoding="utf-8") as fh:
            key = fh.read().strip()
    return key or None

# The direct intersection of AI and animal welfare was tested first and is not
# measurable at this resolution. Querying '"animal welfare" AND ("machine
# learning" OR "artificial intelligence")' returns, for the United Kingdom, the
# most productive country in the panel on this topic: 0 0 0 0 0 0 1 0 2 1 2 2 7
# for 2010 to 2022. Denmark, New Zealand, Kenya, Nigeria, Viet Nam and Thailand
# all return zero in both 2015 and 2020. An indicator built on those counts would
# be zero in most cells and noise in the rest. This is very likely why the
# previous Layer 3 generated its series from a compound growth rate instead.
#
# The three constructs below are each measurable in every country in the panel.
# Amplification is then expressed as a relationship between them at the assembly
# step - a country deploying AI intensively into agriculture while its animal
# welfare research base is weak - and not as a direct count of a literature
# that has not been written yet.
QUERIES = {
    # National AI research intensity.
    "AI_RESEARCH": (
        '"artificial intelligence" OR "machine learning" OR "deep learning" OR '
        '"neural network"'
    ),
    # National animal welfare research base.
    "ANIMAL_WELFARE_RESEARCH": (
        '"animal welfare" OR "animal husbandry" OR "livestock welfare" OR '
        '"farm animal"'
    ),
    # Digital and precision agriculture, including precision livestock farming.
    "PRECISION_AGRICULTURE": (
        '"precision agriculture" OR "precision livestock farming" OR '
        '"smart farming" OR "digital agriculture"'
    ),
    # Denominator: all works with an institution in the country, same year.
    "TOTAL_OUTPUT": None,
}


class CollectionError(RuntimeError):
    """Raised when a query cannot be retrieved. Never swallowed."""


class BudgetExhausted(CollectionError):
    """The daily credit allowance is spent. Waiting inside the run cannot help."""


def budget_message(exc):
    """Describe an exhausted-budget 429 in terms of when it clears and why.

    Distinguished from ordinary rate limiting because the two need opposite
    responses. Ordinary throttling clears in seconds and is worth waiting out;
    an exhausted budget clears at midnight UTC and waiting for it inside the run
    is indistinguishable from a hang.
    """
    hdrs = exc.headers or {}
    reset = hdrs.get("X-RateLimit-Reset")
    remaining = hdrs.get("X-RateLimit-Remaining-USD")
    limit = hdrs.get("X-RateLimit-Limit-USD")
    when = ""
    if reset and str(reset).isdigit():
        secs = int(reset)
        clears = datetime.now(timezone.utc).timestamp() + secs
        when = (f" Resets in {secs // 3600}h {secs % 3600 // 60}m, at "
                f"{datetime.fromtimestamp(clears, timezone.utc):%Y-%m-%d %H:%M} UTC.")
    have_key = api_key() is not None
    advice = (
        "The key in use has spent its allowance for today."
        if have_key else
        "This run sent no API key. Unauthenticated callers get $0.10 of credit a "
        "day, and a list query costs 10 credits, so 100 requests exhaust it "
        "exactly. A free key from https://openalex.org/pricing raises the daily "
        "allowance to 100,000 credits, which makes this collection cost about one "
        "per cent of a day. Set OPENALEX_API_KEY or write the key to "
        f"{KEY_FILE}, then re-run to resume."
    )
    budget = f" Budget {remaining} of {limit} USD remaining." if limit else ""
    return f"OpenAlex daily budget exhausted.{budget}{when} {advice}"


def openalex_year_counts(country_iso2, query, retries=5):
    """Return {year: count} for one country-construct across all years.

    Raises CollectionError. Partial or zeroed results are never returned.
    """
    filters = [f"institutions.country_code:{country_iso2}"]
    if query is not None:
        filters.append(f"title_and_abstract.search:{query}")

    fields = {
        "filter": ",".join(filters),
        "group_by": "publication_year",
        "per-page": 200,          # group_by is truncated by per-page; 200 is the max
    }
    if MAILTO:
        fields["mailto"] = MAILTO
    key = api_key()
    if key:
        fields["api_key"] = key
    url = f"{BASE_URL}?{urllib.parse.urlencode(fields)}"

    last = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 200:
                    raise CollectionError(f"HTTP {resp.status}")
                payload = json.loads(resp.read().decode("utf-8"))

            groups = payload.get("group_by")
            if groups is None:
                raise CollectionError(f"response contained no group_by: {payload}")
            if not groups:
                raise CollectionError(
                    "group_by came back empty, which means the filter matched "
                    "nothing at all and not nothing in a given year"
                )
            return {int(g["key"]): int(g["count"])
                    for g in groups if str(g["key"]).isdigit()}

        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 429:
                body = ""
                try:
                    body = exc.read().decode("utf-8", "replace")
                except Exception:
                    pass
                spent = (exc.headers or {}).get("X-RateLimit-Remaining-USD")
                if "budget" in body.lower() or spent in ("0", "0.0"):
                    raise BudgetExhausted(budget_message(exc)) from exc
                hdr = (exc.headers or {}).get("Retry-After")
                asked = int(hdr) if hdr and str(hdr).isdigit() else 30 * attempt
                if asked > MAX_WAIT:
                    raise CollectionError(
                        f"OpenAlex asked for a {asked}s wait, longer than the "
                        f"{MAX_WAIT}s this script will sleep. Aborting, so that the run "
                        f"does not appear to hang. Re-run later to resume; the "
                        f"{country_iso2} rows already written are kept."
                    ) from exc
                wait = asked
            else:
                wait = min(5 * attempt, MAX_WAIT)
            logger.warning("  HTTP %s for %s, waiting %ds (attempt %d/%d)",
                           exc.code, country_iso2, wait, attempt, retries)
            if attempt < retries:
                time.sleep(wait)
        except CollectionError:
            raise
        except Exception as exc:
            last = exc
            logger.warning("  %s for %s (attempt %d/%d)",
                           exc, country_iso2, attempt, retries)
            if attempt < retries:
                time.sleep(min(5 * attempt, MAX_WAIT))

    raise CollectionError(
        f"could not retrieve {country_iso2} after {retries} attempts: {last}. "
        f"Re-run to resume; completed rows are already saved."
    )


COLUMNS = ["country_iso2", "country_name", "construct", "year", "count",
           "query", "retrieved_at"]


def load_done():
    """Country-constructs already holding a complete set of panel years."""
    if not os.path.exists(OUT_PATH):
        return set()
    seen = {}
    with open(OUT_PATH, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            seen.setdefault((r["country_iso2"], r["construct"]), set()).add(int(r["year"]))
    return {k for k, years in seen.items() if set(YEARS) <= years}


def compact():
    """Drop any country-construct that is not a complete set of panel years.

    An interrupted run can leave a construct part-collected. Those rows are
    removed and not topped up, so that every country-construct in the file
    comes from a single response and no series is stitched together from two
    retrievals taken at different times.
    """
    if not os.path.exists(OUT_PATH):
        return
    with open(OUT_PATH, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    keep_keys = load_done()
    kept = [r for r in rows if (r["country_iso2"], r["construct"]) in keep_keys]
    if len(kept) == len(rows):
        return
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(kept)
    logger.info("Dropped %d part-collected rows from a previous run",
                len(rows) - len(kept))


def main():
    total = len(ISO2_LIST) * len(QUERIES)
    logger.info("=" * 72)
    logger.info("OpenAlex collection for AWPRI Layer 3")
    logger.info("%d countries x %d constructs = %d requests, %d-%d in each",
                len(ISO2_LIST), len(QUERIES), total, YEARS[0], YEARS[-1])
    key = api_key()
    if key:
        logger.info("API key: ...%s (100,000 credits/day; this run costs ~%d)",
                    key[-4:], total * 10)
    else:
        logger.warning("API key: NONE. Unauthenticated callers get 1,000 credits a "
                       "day and this run needs %d. Set OPENALEX_API_KEY or write "
                       "the key to %s. Free key: https://openalex.org/pricing",
                       total * 10, KEY_FILE)
    logger.info("No fallbacks: a failed query aborts the run. Re-run to resume.")
    logger.info("=" * 72)

    compact()
    done = load_done()
    if done:
        logger.info("Resuming: %d of %d country-constructs already complete",
                    len(done), total)

    new_file = not os.path.exists(OUT_PATH)
    fh = open(OUT_PATH, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=COLUMNS)
    if new_file:
        writer.writeheader()

    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    n = 0
    try:
        for iso2 in ISO2_LIST:
            for construct, query in QUERIES.items():
                if (iso2, construct) in done:
                    continue
                counts = openalex_year_counts(iso2, query)
                for year in YEARS:
                    writer.writerow({
                        "country_iso2": iso2,
                        "country_name": NAMES[iso2],
                        "construct": construct,
                        "year": year,
                        "count": counts.get(year, 0),
                        "query": query if query is not None else "(all works)",
                        "retrieved_at": retrieved_at,
                    })
                fh.flush()
                n += 1
                logger.info("  %-3s %-24s %s", iso2, construct,
                            " ".join(f"{counts.get(y, 0):>6d}" for y in YEARS))
                time.sleep(REQUEST_DELAY)
    finally:
        fh.close()

    logger.info("")
    logger.info("Collected %d country-constructs this run -> %s", n, OUT_PATH)
    with open(LOG_PATH, "a", encoding="utf-8") as lf:
        lf.write(f"{retrieved_at} collected {n} country-constructs -> {OUT_PATH}\n")

    with open(OUT_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    logger.info("")
    logger.info("Coverage check:")
    for construct in QUERIES:
        sub = [r for r in rows if r["construct"] == construct]
        nz = sum(1 for r in sub if int(r["count"]) > 0)
        logger.info("  %-24s %4d/%4d country-years non-zero", construct, nz, len(sub))
        if sub and nz == 0:
            logger.error("  ^ zero everywhere; the query is wrong, not the world")
    missing = [f"{c}/{q}" for c in ISO2_LIST for q in QUERIES
               if (c, q) not in load_done()]
    if missing:
        logger.error("INCOMPLETE, re-run to finish: %s", ", ".join(missing))
    else:
        logger.info("")
        logger.info("All %d country-constructs complete.", total)


if __name__ == "__main__":
    try:
        main()
    except BudgetExhausted as exc:
        logger.error("COLLECTION PAUSED: %s", exc)
        sys.exit(2)
    except CollectionError as exc:
        logger.error("COLLECTION ABORTED: %s", exc)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning("Interrupted. Completed country-constructs are saved; "
                       "re-run to resume.")
        sys.exit(130)
