"""
AWPRI — World Animal Protection, Animal Protection Index (API) collector.

Retrieves the published 2020-edition grades for the 40 AWPRI panel countries from
api.worldanimalprotection.org: the overall grade, the four goal grades, and the
10 named indicator grades beneath them.

Design rule: THIS SCRIPT HAS NO FALLBACKS. If a country page cannot be reached
or its score fields cannot be parsed, the run aborts with a non-zero exit status.
A partially-collected file is never written. This is deliberate: the previous
pipeline silently substituted hard-coded dictionaries whenever a source was
unreachable, which is how synthetic values entered the analytical dataset without
leaving any trace in the console.

Why the indicator level matters. AWPRI's Layer 1 is built almost entirely from
farmed-animal quantities: animals slaughtered per capita, meat supply per capita,
and the aquaculture share of animal protein. Validating that against a country's
overall animal protection grade compares it with a score that also covers
companion animals, zoo animals, laboratory animals and wildlife. The API scores
"Protecting animals used in farming" separately, and that indicator is the
sector-matched comparison. Both are retrieved so the validation can be reported
at the level that matches the index and at the level that does not.

Coverage note. The Animal Protection Index has two editions, 2014 and 2020. The
2020 edition revised the indicator set and applied deliberately more stringent
scoring, so the two are not directly comparable and no numeric 2014 series is
published on the current site. The direction of change each country page states
("improved", "worsened", "stayed the same") is recorded as published text and is
not converted into a numeric trajectory.

Structure of a country page, verified against the United Kingdom and the
Netherlands on 2026-08-04: four goals, and within them 10 indicators in a fixed
order, each indicator being a score followed by a label in
field--name-field-indicator-value. The six indicators under "Presence of animal
welfare legislation" are the six animal categories the goal description names, in
the order it names them.

The labels cannot be trusted on their own. On the Netherlands page the farming
indicator is labelled "Laws against causing animal suffering", which duplicates
the label of the indicator above it; the section beneath that label is
unmistakably the farming one (Rearing - pigs, Rearing - broiler chickens, Rearing
- egg-laying hens, Rearing - dairy cattle and calves, Transport, Slaughter). The
grade is right and the label is wrong, so the farming indicator is identified by
its position within the legislation goal, that position is checked against the
category order the goal description itself publishes, and the published label is
recorded verbatim alongside so any mislabelling is visible in the data rather
than resolved silently.

Output: data/raw/wap_api_2020.csv            one row per country
        data/raw/wap_api_2020_indicators.csv one row per country-indicator
"""

import os
import re
import sys
import csv
import time
import logging
import urllib.request
import urllib.error
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import PANEL_COUNTRIES, NAMES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(BASE_DIR, "data", "raw", "wap_api_2020.csv")
IND_PATH = os.path.join(BASE_DIR, "data", "raw", "wap_api_2020_indicators.csv")
LOG_PATH = os.path.join(BASE_DIR, "logs", "wap_collection.txt")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_URL = "https://api.worldanimalprotection.org/country/{slug}"
USER_AGENT = "Mozilla/5.0 (compatible; AWPRI academic research; +https://awpri.aiinsocietyhub.com/)"
REQUEST_DELAY = 1.0  # polite spacing between requests

# Slugs verified individually against the live site on 2026-08-04. Note that
# several do not follow from the country name: the United States is "usa" and
# South Korea is "korea". Region pages link to /node/<id>, which renders a
# template without the score block, so /country/<slug> is the required route.
SLUGS = {
    "AU": "australia",      "BR": "brazil",         "CA": "canada",
    "FR": "france",         "DE": "germany",        "IN": "india",
    "IT": "italy",          "JP": "japan",          "NL": "netherlands",
    "NZ": "new-zealand",    "KR": "korea",          "ES": "spain",
    "SE": "sweden",         "GB": "united-kingdom", "US": "usa",
    "AR": "argentina",      "CN": "china",          "DK": "denmark",
    "KE": "kenya",          "MX": "mexico",         "NG": "nigeria",
    "PL": "poland",         "ZA": "south-africa",   "TH": "thailand",
    "VN": "vietnam",
    # The 15 countries added for the 2024 edition. Japan was already collected.
    "AT": "austria",        "CH": "switzerland",    "CL": "chile",
    "CO": "colombia",       "EG": "egypt",          "ET": "ethiopia",
    "ID": "indonesia",      "IR": "iran",           "MY": "malaysia",
    "PH": "philippines",    "PK": "pakistan",       "RO": "romania",
    "RU": "russia",         "TR": "turkey",         "UA": "ukraine",
}

# Published scale: A is the highest result, G the most room for improvement.
GRADE_TO_NUMERIC = {"A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}

# The indicator AWPRI's Layer 1 is actually about, and the goal it sits under.
FARM_INDICATOR = "Protecting animals used in farming"
LEGISLATION_GOAL = "presence-of-animal-welfare-legislation"
N_INDICATORS = 10

RE_OVERALL = re.compile(r'score-([A-G])\s+field\s+field--name-field-overall-score')
RE_CHANGE = re.compile(r'field--name-field-score-change-indicator.*?>(.*?)</', re.S)
RE_GOAL = re.compile(
    r'about="/goals/([^"]+)".*?field--name-name[^>]*>([^<]+)<'
    r'.*?field--name-description[^>]*>(.*?)</div>', re.S)
RE_SCORE = re.compile(
    r'score-([A-G])\s+field\s+field--name-field-score\s+field--type-entity-reference')
RE_LABEL = re.compile(r'field--name-field-indicator-value[^>]*>(.*?)</div>', re.S)


class CollectionError(RuntimeError):
    """Raised when a source cannot be retrieved or parsed. Never swallowed."""


def fetch(url, retries=3):
    last = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                if resp.status != 200:
                    raise CollectionError(f"HTTP {resp.status}")
                return resp.read().decode("utf-8", errors="replace")
        except Exception as exc:
            last = exc
            logger.warning("  attempt %d/%d failed for %s: %s", attempt, retries, url, exc)
            if attempt < retries:
                time.sleep(2 * attempt)
    raise CollectionError(f"could not retrieve {url} after {retries} attempts: {last}")


def strip_tags(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html)).strip()


def parse_country(html, url):
    overall = RE_OVERALL.search(html)
    if not overall:
        raise CollectionError(
            f"overall-score field not found at {url}. The site markup may have "
            f"changed; inspect the page before editing the regex."
        )

    goals = [(m.start(), m.group(1), strip_tags(m.group(2)), strip_tags(m.group(3)))
             for m in RE_GOAL.finditer(html)]
    if not any(slug == LEGISLATION_GOAL for _p, slug, _n, _d in goals):
        raise CollectionError(
            f"{url}: goal '{LEGISLATION_GOAL}' not found. Goals parsed: "
            f"{[slug for _p, slug, _n, _d in goals]}"
        )

    # A score, then the first label that follows it. Matched separately rather
    # than as one pattern so that a missing or duplicated label shifts nothing:
    # each grade keeps its own position and carries whatever label sits with it.
    indicators = []
    for m in RE_SCORE.finditer(html):
        label = RE_LABEL.search(html, m.end())
        goal_slug, goal_name = "", ""
        for pos, slug, name, _desc in goals:
            if pos < m.start():
                goal_slug, goal_name = slug, name
        indicators.append({
            "grade": m.group(1),
            "label": strip_tags(label.group(1)) if label else "",
            "goal_slug": goal_slug,
            "goal": goal_name,
            "pos": m.start(),
        })

    if len(indicators) != N_INDICATORS:
        found = "; ".join(f"{i['grade']} {i['label']}" for i in indicators)
        raise CollectionError(
            f"{url}: expected {N_INDICATORS} indicators, parsed {len(indicators)}. "
            f"Found: {found or 'nothing'}"
        )

    # The farming indicator is the first one under the legislation goal. That
    # ordering is not assumed: the goal's own description lists the six animal
    # categories it covers, and it is checked here that farm animals is the first
    # of them before the position is relied upon.
    desc = next(d for _p, slug, _n, d in goals if slug == LEGISLATION_GOAL).lower()
    order = [(desc.find(cat), cat) for cat in
             ("farm animals", "animals in captivity", "companion animals",
              "scientific research", "wild animals")]
    if any(pos < 0 for pos, _cat in order) or order != sorted(order):
        raise CollectionError(
            f"{url}: the legislation goal description does not list the animal "
            f"categories in the expected order, so the position of the farming "
            f"indicator cannot be relied on. Description: {desc[:300]}"
        )

    legislation = [i for i in indicators if i["goal_slug"] == LEGISLATION_GOAL]
    if len(legislation) != 6:
        raise CollectionError(
            f"{url}: expected 6 indicators under '{LEGISLATION_GOAL}', parsed "
            f"{len(legislation)}: {[i['label'] for i in legislation]}"
        )
    farm = legislation[0]

    # Secondary guard on content, because position and description could both be
    # right while the page body belongs to something else entirely.
    end = legislation[1]["pos"]
    body = html[farm["pos"]:end].lower()
    if not any(w in body for w in ("rearing", "slaughter", "broiler", "livestock",
                                   "laying hen", "pigs", "cattle")):
        raise CollectionError(
            f"{url}: the section under the first legislation indicator contains "
            f"none of the farming subject terms, so it is not the farming section."
        )

    grade = overall.group(1)
    change = RE_CHANGE.search(html)
    return {
        "overall_grade": grade,
        "overall_numeric": GRADE_TO_NUMERIC[grade],
        "farm_grade": farm["grade"],
        "farm_numeric": GRADE_TO_NUMERIC[farm["grade"]],
        "farm_label_published": farm["label"],
        "farm_label_as_expected": farm["label"] == FARM_INDICATOR,
        "n_indicators": len(indicators),
        "indicator_grades": "|".join(i["grade"] for i in indicators),
        "change_since_2014": strip_tags(change.group(1)) if change else "",
        "_indicators": indicators,
    }


def main():
    logger.info("=" * 72)
    logger.info("WAP Animal Protection Index (2020 edition) collection")
    logger.info("Countries: %d | no fallbacks — any failure aborts the run", len(PANEL_COUNTRIES))
    logger.info("=" * 72)

    missing = [c for c in PANEL_COUNTRIES if c not in SLUGS]
    if missing:
        raise CollectionError(f"no slug configured for: {missing}")

    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows, long_rows, schema, mislabelled = [], [], None, []
    for iso2 in PANEL_COUNTRIES:
        url = BASE_URL.format(slug=SLUGS[iso2])
        html = fetch(url)
        rec = parse_country(html, url)
        indicators = rec.pop("_indicators")

        # Every country must place its 10 indicators under the same sequence of
        # goals. Taken from the first country retrieved and not hard-coded, so
        # the check follows the source instead of an assumption about it. Labels
        # are deliberately excluded from this check: they are unreliable on at
        # least one page, and a label difference is recorded and is not fatal.
        shape = [i["goal_slug"] for i in indicators]
        if schema is None:
            schema = shape
        elif shape != schema:
            raise CollectionError(
                f"{url}: indicators fall under a different sequence of goals than "
                f"{PANEL_COUNTRIES[0]}. Expected {schema}, got {shape}"
            )
        if not rec["farm_label_as_expected"]:
            mislabelled.append(f"{iso2} ({rec['farm_label_published']!r})")

        rec.update({
            "country_iso2": iso2,
            "country_name": NAMES[iso2],
            "slug": SLUGS[iso2],
            "source_url": url,
            "edition": 2020,
            "retrieved_at": retrieved_at,
        })
        rows.append(rec)
        for position, ind in enumerate(indicators, 1):
            long_rows.append({
                "country_iso2": iso2,
                "country_name": NAMES[iso2],
                "edition": 2020,
                "position": position,
                "goal": ind["goal"],
                "label_published": ind["label"],
                "grade": ind["grade"],
                "numeric": GRADE_TO_NUMERIC[ind["grade"]],
                "source_url": url,
                "retrieved_at": retrieved_at,
            })

        logger.info(
            "  %-3s %-16s overall=%s farm=%s | %s",
            iso2, NAMES[iso2], rec["overall_grade"], rec["farm_grade"],
            rec["change_since_2014"] or "no change note",
        )
        time.sleep(REQUEST_DELAY)

    if len(rows) != len(PANEL_COUNTRIES):
        raise CollectionError(f"expected {len(PANEL_COUNTRIES)} rows, assembled {len(rows)}")

    cols = ["country_iso2", "country_name", "slug", "edition", "overall_grade",
            "overall_numeric", "farm_grade", "farm_numeric", "farm_label_published",
            "farm_label_as_expected", "n_indicators", "indicator_grades",
            "change_since_2014", "source_url", "retrieved_at"]
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    long_cols = ["country_iso2", "country_name", "edition", "position", "goal",
                 "label_published", "grade", "numeric", "source_url", "retrieved_at"]
    with open(IND_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=long_cols)
        w.writeheader()
        w.writerows(long_rows)

    logger.info("")
    logger.info("Wrote %d country rows -> %s", len(rows), OUT_PATH)
    logger.info("Wrote %d country-indicator rows -> %s", len(long_rows), IND_PATH)
    logger.info("")
    logger.info("Indicator positions (same goal sequence in all %d countries):",
                len(PANEL_COUNTRIES))
    for position in range(1, N_INDICATORS + 1):
        at = [r for r in long_rows if r["position"] == position]
        labels = sorted({r["label_published"] for r in at})
        shown = labels[0] if len(labels) == 1 else f"{labels[0]} (+{len(labels)-1} other)"
        logger.info("  %2d  %-52s  %s", position, shown[:52], at[0]["goal"])

    if mislabelled:
        logger.warning("")
        logger.warning("Farming indicator mislabelled on the source page for %d "
                       "countries: %s", len(mislabelled), ", ".join(mislabelled))
        logger.warning("The grade is taken from its position under the legislation "
                       "goal; the published label is kept in farm_label_published.")

    for field, label in (("overall_grade", "overall"), ("farm_grade", "farming")):
        dist = {}
        for r in rows:
            dist[r[field]] = dist.get(r[field], 0) + 1
        logger.info("%s grade distribution: %s", label.capitalize(),
                    " ".join(f"{g}={dist[g]}" for g in sorted(dist)))

    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(f"{retrieved_at} collected {len(rows)} countries, "
                 f"{len(long_rows)} indicator rows -> {OUT_PATH}, {IND_PATH}\n")


if __name__ == "__main__":
    try:
        main()
    except CollectionError as exc:
        logger.error("COLLECTION ABORTED: %s", exc)
        logger.error("No output file written. Fix the cause and re-run; do not "
                     "substitute values by hand.")
        sys.exit(1)
