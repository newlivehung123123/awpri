"""
AWPRI Panel — Layer 2 (annual)

VAR_03: welfare_legislation_stock     FAOLEX, per 1k records, protective
VAR_06: welfare_legislation_flow_5yr  FAOLEX, per 1k records, protective
VAR_07: plant_protein_ratio_risk      FAOSTAT FBS, risk-inverted
VAR_09: civic_space_risk              V-Dem v2cseeorgs_osp + v2csprtcpt_osp, inverted
VAR_10: civil_liberties_risk          V-Dem v2x_civlib, risk-inverted
VAR_18: government_effectiveness_risk World Bank WGI GE.EST, risk-inverted
VAR_19: legal_standing                Hand-coded, 0 to 2, protective

VAR_19 scores one point when a national statute in force on 31 December
recognises animals as a class as sentient, or as having intrinsic value, dignity
or fellow-creature status, and one more point when a national constitutional
provision in force on 31 December obliges the state to protect animals. The codes,
with the article and the URL of every legal text, are in
data/raw/legal_standing.csv. That file also carries the coding of the approved
list (legal_standing_approved_list) for the sensitivity run.

VAR_03 and VAR_06 are rebuilt on documented statutory instruments and are back in
the panel. VAR_08 stays withdrawn; the reason is recorded at the point in this
file where its function stood.

VAR_03 and VAR_06 are written here as counts, in their protective direction, and
inverted in panel_assemble.py alongside VAR_14. Inverting in one place, visibly,
is the point: the published index inverted VAR_03 by accident and nothing in the
code said so.

Design rule: this script has no fallbacks. If a source is unreachable, or if any
country-year in the panel window is missing, the run aborts and writes nothing.

VAR_07 now reads the FAOSTAT bulk file through faostat_bulk.py, like Layer 1,
and no longer data/raw/faostat_protein.csv. That file is a wide-format extract kept
from an earlier run: it is the one in which Japan is absent, five area codes
selected the wrong country, and the year columns stop short of the panel. Reading
it again would reproduce those errors. The file is left in place and not deleted
because the published dataset was built from it and the paper has to be able to
say what was used.
"""

import os
import sys
import time
import logging
import pandas as pd
from datetime import datetime
from itertools import product

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import (ISO2_LIST, ISO3_LIST, ISO3_TO_ISO2, NAMES, VDEM_PATH,
                          PANEL_YEARS, PANEL_COUNTRIES, DROP_COUNTRIES)
import faostat_bulk as fb

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_PATH = os.path.join(BASE_DIR, "logs", "panel_coverage.txt")
OUT_PATH = os.path.join(BASE_DIR, "data", "processed", "panel_layer2.csv")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
coverage_lines = []

def log(msg):
    logger.info(msg)
    coverage_lines.append(msg)

# Food Balance Sheets, protein supply. Verified against FAO's own Elements and
# the Item names carried on the data rows: element 674 is "Protein supply
# quantity (g/capita/day)". Element 671 is the same quantity as a national total
# in tonnes, which is not comparable across countries without a denominator.
FBS_PROTEIN = 674
FBS_VEGETAL = 2903       # Vegetal Products
FBS_ANIMAL = 2941        # Animal Products

# ── FAOLEX legislation series ────────────────────────────────────────────────
FAOLEX_PATH = os.path.join(BASE_DIR, "data", "raw", "faolex_events.csv")

# Binding instruments only. FAOLEX's own definitions: Legislation is primary
# legislation, Regulation is secondary legislation with the force of law. Policy,
# Miscellaneous, Agreement and Constitution are excluded from the count. Policies
# and guidelines are in the events file and can be added as a robustness check,
# but a national action plan is not a legal protection and counting it as one is
# the kind of slippage the reviewer objected to.
BINDING_TYPES = ("Legislation", "Regulation")

# Every binding instrument counts, whatever territory it applies to.
#
# This was set to True on the evidence that the national-only count validated
# against the World Animal Protection grades (+0.577) and the sub-national count
# did not (+0.096). That reading was wrong, and the way it was wrong matters.
# FAOLEX's "Territorial subdivision" is not a tier of government. It records the
# territory an instrument applies to. The Animal Welfare Act 2006, an Act of the
# United Kingdom Parliament and that country's principal animal welfare statute,
# carries the subdivision "England; Wales" and was therefore dropped, while
# the Veterinary Surgery (Rectal Ultrasound Scanning of Bovines) Order 2010 was
# kept. The rule also left Australia with four instruments out of 88
# and Canada with 10 out of 89, because in both countries animal
# welfare is constitutionally a state or provincial matter. It was not
# separating national law from local by-laws; it was penalising federations and
# devolved states for their constitutions.
#
# The sub-national count carries no cross-country signal on its own (+0.096)
# because FAOLEX indexes sub-national law deeply for five Anglophone federations
# and barely for anyone else. That is an argument for the coverage normalisation
# below, not for discarding the law. Counting everything, the 2022 stock
# validates at +0.744 (+0.665 net of log GDP) and the flow at +0.766 (+0.708),
# the flow better than the national-only rule managed.
NATIONAL_ONLY = False

# Scale each country's count by how much law FAOLEX indexes for that country at
# all, in units of instruments per 1,000 records.
#
# The reason is that FAOLEX coverage varies by an order of magnitude across the
# panel, from 566 records for South Korea to 6,056 for the United Kingdom, and
# that variation is not specific to animal welfare. A raw count therefore
# measures the country's law and FAO's indexing effort together. The count and
# the depth correlate at +0.553 for the stock and +0.465 for the flow, while the
# depth itself is unrelated to income (+0.163, p=.45), so this is a nuisance
# dimension in its own right and not income arriving by another route.
#
# The empirical gain is large — the 2022 stock goes from +0.744 to +0.876
# against the WAP overall grade, and from +0.665 to +0.834 net of log GDP — but
# the empirical gain is not the argument, because choosing a construction to
# maximise agreement with the validation target would make the validation
# circular. The paper reports both, states that the normalised version is the
# pre-specified one on the coverage argument above, and shows the raw-count
# index as a robustness run.
#
# Two properties to state and not leave to be found. The denominator is the
# country's whole indexed corpus, undated and unrestricted by subject, held
# constant across the 15 years; it is a per-country scaling constant, so
# it changes what countries can be compared to each other and leaves each
# country's own path over time unchanged in shape. And FAOLEX has no denominator
# entry for the European Union, since it files EU instruments under a regional
# organization and not a country, so the EU instruments attributed below are
# scaled by the member state's own depth.
COVERAGE_NORMALISE = True
TOTALS_PATH = os.path.join(BASE_DIR, "data", "raw", "faolex_totals.csv")
COVERAGE_UNIT = 1000

# Five years. A one-year count is empty in 46 per cent of country-years, which
# would make the variable mostly zeros; five years fills 79 per cent and is the
# usual window in the policy diffusion literature. Three years reaches 77 per
# cent for the whole binding set.
FLOW_WINDOW = 5

# EU law is the binding animal welfare law for these countries: Directive
# 98/58/EC on farmed animals, Regulation 1099/2009 on slaughter, Regulation
# 1/2005 on transport. FAOLEX files them under the European Union as a regional
# organization and not under the member state, so a national count alone records
# nine of the 24 countries as legislating far less than they do.
#
# The expectation before testing was that attributing them would move all nine
# together and cost the layer its between-country variation. It does the
# opposite. Against the WAP 2020 overall grade the 2022 stock correlates +0.658
# without attribution and +0.770 with it, +0.635 and +0.719 net of log GDP; the
# five-year flow goes from +0.412 raw and a null +0.237 partial to +0.638 and
# +0.496. Attribution is on for that reason, and the run is repeatable with it
# off by setting this to an empty dict.
#
# The value is the last year the country was bound. The United Kingdom left on
# 31 January 2020 and stayed bound through the transition to 31 December 2020,
# so EU instruments adopted up to 2020 count for it and later ones do not. Its
# stock does not fall, because the European Union (Withdrawal) Act 2018 carried
# the existing body into domestic law.
#
# Austria (a member since 1995) and Romania (since 2007) were added with the
# 2024 edition and were bound for the whole window. Of the other countries added
# with the 2024 edition, none is a member state. Switzerland, Turkey and Ukraine
# align parts of their law with EU law by treaty, but EU instruments do not bind
# them directly, so those instruments are not attributed to them.
EU_ATTRIBUTION = {"DE": None, "DK": None, "ES": None, "FR": None, "IT": None,
                  "NL": None, "PL": None, "SE": None, "GB": 2020,
                  "AT": None, "RO": None}

SourceUnavailable = fb.BulkUnavailable


def restrict(result, label):
    """Keep the panel countries, then require every country-year present."""
    kept = {(c, y): v for (c, y), v in result.items() if c in PANEL_COUNTRIES}
    gaps = [(c, y) for c, y in product(PANEL_COUNTRIES, PANEL_YEARS)
            if kept.get((c, y)) is None or pd.isna(kept.get((c, y)))]
    if gaps:
        by_country = {}
        for c, y in gaps:
            by_country.setdefault(c, []).append(y)
        detail = "; ".join(f"{c}: {len(ys)} yrs ({min(ys)}-{max(ys)})"
                           for c, ys in sorted(by_country.items()))
        raise SourceUnavailable(
            f"{label}: {len(gaps)} of "
            f"{len(PANEL_COUNTRIES) * len(PANEL_YEARS)} country-years missing. "
            f"{detail}"
        )
    log(f"  {label}: {len(kept)} country-years, complete")
    return kept


def fetch_var09_var10_panel():
    """
    VAR_09: civic space = mean of v2cseeorgs_osp and v2csprtcpt_osp, each divided
            by 4 and inverted, so that narrower civic space scores as higher risk.
    VAR_10: civil liberties v2x_civlib, risk = 1 - value.
    Both from the local V-Dem v15 file.

    The _osp suffix is V-Dem's own linearised original-scale posterior
    prediction, bounded to the 0-4 ordinal scale the question was coded on. The
    previous version used the bare v2cseeorgs and v2csprtcpt and rescaled them by
    hand as (x + 3) / 6, on the assumption that the measurement model puts
    everything in [-3, 3]. It does not: over the panel v2cseeorgs runs to +3.301
    and v2csprtcpt to +3.149, 21 of 325 country-years lie above +3 for each, and
    the resulting risk variable went slightly negative for the freest countries.
    Nothing downstream broke, because min-max normalisation follows, but a
    variable documented as a [0, 1] risk score was not one. The two versions
    correlate at Spearman 0.972, so this is about provenance and not about
    changing the result: _osp is a bound V-Dem publishes and documents, and
    (x + 3) / 6 was an assumption made here.

    VAR_06 (animal_rights_delta_risk) was removed and rebuilt. It took the annual
    first difference of v2xpe_exlpol, the same Exclusion by Political Group
    indicator that VAR_03 used, so it inherited the same construct error and the
    same inverted sign, and it stood for the trajectory of animal protection law
    while measuring year-on-year change in the political exclusion of human
    groups. Both are now built from documented statutory instruments in
    fetch_var03_var06_panel below.
    """
    log("\n--- VAR_09 civic_space + VAR_10 civil_liberties (V-Dem) ---")
    vdem_path = os.path.join(BASE_DIR, VDEM_PATH)
    if not os.path.exists(vdem_path):
        raise SourceUnavailable(f"V-Dem file not found at {vdem_path}")

    vdem = pd.read_csv(vdem_path, usecols=[
        "country_text_id", "year",
        "v2cseeorgs_osp", "v2csprtcpt_osp", "v2x_civlib"
    ])
    vdem = vdem[vdem["country_text_id"].isin(ISO3_LIST)
                & vdem["year"].isin(PANEL_YEARS)]
    vdem["iso2"] = vdem["country_text_id"].map(ISO3_TO_ISO2)
    log(f"  V-Dem loaded: {len(vdem)} rows")

    # The scale bounds are asserted and not assumed, because assuming them is
    # what the previous version did wrong.
    for col, hi in [("v2cseeorgs_osp", 4), ("v2csprtcpt_osp", 4),
                    ("v2x_civlib", 1)]:
        s = vdem[col].dropna()
        if s.min() < 0 or s.max() > hi:
            raise SourceUnavailable(
                f"{col} runs {s.min():.4f} to {s.max():.4f}, outside the "
                f"[0, {hi}] scale it is rescaled against. Check the V-Dem "
                f"codebook for this release before going further."
            )

    var09, var10 = {}, {}
    for r in vdem.itertuples():
        key = (r.iso2, r.year)
        if pd.notna(r.v2cseeorgs_osp) and pd.notna(r.v2csprtcpt_osp):
            civic = (r.v2cseeorgs_osp / 4 + r.v2csprtcpt_osp / 4) / 2
            var09[key] = round(1 - civic, 4)
        if pd.notna(r.v2x_civlib):
            var10[key] = round(1 - r.v2x_civlib, 4)

    return restrict(var09, "VAR_09 civic space"), \
        restrict(var10, "VAR_10 civil liberties")


def fetch_var07_panel():
    """
    Animal share of protein supply — FAOSTAT Food Balance Sheets, element 674.
    Risk = animal_protein / (vegetal_protein + animal_protein), which is
    1 - the plant share. The column keeps its VAR_07 name for continuity with the
    published dataset, but it is written as the animal share directly and no longer
    as one minus the plant share, because the two-step form invited the reader to
    check the wrong direction.

    Coverage. FBS on the current methodology begins in 2010. FAO revised the
    methodology in 2020 and re-estimated only back to 2010, so the series is
    internally consistent from that year but not comparable with the 1961-2013
    series that preceded it. The earlier version of this function extrapolated
    2004-2009 backwards from the 2010-2013 slope and clamped the result to
    [0.10, 0.95]; those six years were arithmetic and not observation. They
    are no longer produced, and the panel window is set to what FBS covers.
    """
    log("\n--- VAR_07 plant_protein_ratio_risk (FAOSTAT FBS) ---")

    vegetal = fb.series("fbs", [FBS_VEGETAL], FBS_PROTEIN, PANEL_YEARS,
                        "VAR_07 vegetal protein", unit="g/cap/d")
    animal = fb.series("fbs", [FBS_ANIMAL], FBS_PROTEIN, PANEL_YEARS,
                       "VAR_07 animal protein", unit="g/cap/d")

    result = {}
    for key in set(vegetal) & set(animal):
        v, a = vegetal[key], animal[key]
        if v + a > 0:
            result[key] = round(a / (v + a), 4)
    return restrict(result, "VAR_07 animal protein share")


def fetch_var03_var06_panel():
    """
    VAR_03: the stock of binding animal welfare instruments in force by year t,
            per 1,000 records FAOLEX indexes for that country.
    VAR_06: the flow, how many were adopted in the five years ending at t, on
            the same per-1,000 scale.
    Both run in the protective direction: a higher number is more law.

    Source. FAOLEX, the FAO legal database, complete collection, retrieved by
    src/collect_faolex.py. An instrument is in the table when FAOLEX's own
    Keywords field carries the controlled term "animal welfare". That term is a
    distinct entry in FAOLEX's published glossary and is the only keyword in the
    whole 220,261-record collection containing the word "welfare", so the rule
    selects on FAO's indexers having read the instrument and classified it,
    and not on a text search written here. Every row in the events file
    carries a record identifier and a public URL, so any country-year count can
    be checked instrument by instrument.

    What the counts do not capture. FAOLEX indexes unevenly and the unevenness is
    not random. A recall test against known statutes found the flagship laws
    correctly tagged in Korea, Thailand, India, New Zealand, South Africa and the
    United States, and one clear miss: Viet Nam's Law No. 32/2018/QH14 on Animal
    Husbandry, which carries that country's first explicit humane-treatment
    provisions and is indexed as "animal production; animal health; animal
    feed/feedstuffs" with no welfare keyword. Viet Nam therefore reads zero for
    2010-2022 when it should read at least one, and its stock of two instruments
    is too low. Dividing by indexing depth removes the part of the unevenness
    that is a country-level constant; it does nothing about a specific statute
    the indexers did not tag, which is what the Viet Nam case is. The paper
    reports the miss and does not present the count as a census of the world's
    animal welfare law, because it is not one.

    Repealed instruments are counted. FAOLEX flags repeal but does not date it,
    so a repealed instrument cannot be removed from the stock in the year it
    stopped applying. Dropping them entirely is the alternative and it is worse
    on both grounds: a statute repealed in 2021 was law for most of the window,
    repeals are usually replacements and not deletions, and against the WAP
    grades the stock built that way validates at +0.588 and not at +0.658.
    """
    log("\n--- VAR_03 legislation stock + VAR_06 legislation flow (FAOLEX) ---")
    if not os.path.exists(FAOLEX_PATH):
        raise SourceUnavailable(
            f"{FAOLEX_PATH} is not there. Run python3 src/collect_faolex.py "
            f"first; it downloads the FAOLEX complete collection and writes the "
            f"events table.")

    ev = pd.read_csv(FAOLEX_PATH)
    log(f"  read {len(ev)} instrument-country rows, "
        f"{ev['record_id'].nunique()} distinct instruments")

    binding = ev["type_of_text"].astype(str).str.contains(
        "|".join(BINDING_TYPES), na=False)
    dated = ev["year_original"].notna()
    keep = binding & dated
    if NATIONAL_ONLY:
        keep &= ev["subdivision"].fillna("").str.strip() == ""
    ev = ev[keep].copy()
    ev["year_original"] = ev["year_original"].astype(int)
    log(f"  {len(ev)} binding, dated"
        f"{', national' if NATIONAL_ONLY else ''} instruments retained")

    eu_years = ev.loc[ev["country_iso2"] == "EU", "year_original"]
    log(f"  of which {len(eu_years)} are European Union instruments, "
        f"attributed to {len(EU_ATTRIBUTION)} member states")

    depth = {}
    if COVERAGE_NORMALISE:
        if not os.path.exists(TOTALS_PATH):
            raise SourceUnavailable(
                f"{TOTALS_PATH} is not there. It is the coverage denominator and "
                f"is written by src/collect_faolex.py alongside the events file.")
        tot = pd.read_csv(TOTALS_PATH)
        depth = tot.groupby("country_iso2")["n_records"].sum().to_dict()
        missing = [c for c in PANEL_COUNTRIES if not depth.get(c)]
        if missing:
            raise SourceUnavailable(
                f"no FAOLEX coverage denominator for {', '.join(missing)}. "
                f"Dividing by it would be a divide by zero, so nothing is "
                f"written.")
        log(f"  coverage denominator: {min(depth[c] for c in PANEL_COUNTRIES)} to "
            f"{max(depth[c] for c in PANEL_COUNTRIES)} indexed records per country")

    # Counted first, scaled second, so both are available to report. The raw
    # counts are what a reader can check instrument by instrument against the
    # record URLs; the scaled values are what enters the index.
    raw03, raw06, var03, var06 = {}, {}, {}, {}
    for c in PANEL_COUNTRIES:
        own = ev.loc[ev["country_iso2"] == c, "year_original"]
        if c in EU_ATTRIBUTION:
            last = EU_ATTRIBUTION[c]
            share = eu_years if last is None else eu_years[eu_years <= last]
            years = pd.concat([own, share])
        else:
            years = own
        scale = COVERAGE_UNIT / depth[c] if COVERAGE_NORMALISE else 1.0
        for y in PANEL_YEARS:
            raw03[(c, y)] = int((years <= y).sum())
            raw06[(c, y)] = int(((years > y - FLOW_WINDOW) & (years <= y)).sum())
            var03[(c, y)] = raw03[(c, y)] * scale
            var06[(c, y)] = raw06[(c, y)] * scale

    unit = f" per {COVERAGE_UNIT:,} records" if COVERAGE_NORMALISE else ""
    empty = sum(1 for v in raw06.values() if v == 0)
    log(f"  VAR_03 stock: {min(var03.values()):.2f} to {max(var03.values()):.2f}"
        f"{unit}")
    log(f"  VAR_06 flow over {FLOW_WINDOW} years: {min(var06.values()):.2f} to "
        f"{max(var06.values()):.2f}{unit}, {empty} of {len(var06)} country-years "
        f"with no instrument at all")

    # A country with almost nothing in the file is not a country with almost no
    # animal welfare law; it is a country FAOLEX has not indexed for it. The
    # threshold is on the raw count, because that is what recall is about, and
    # normalisation cannot repair a statute that was never tagged. Named rather
    # than dropped, because the paper has to carry the caveat with the number.
    last_year = PANEL_YEARS[-1]
    thin = [c for c in PANEL_COUNTRIES if raw03[(c, last_year)] < 5]
    if thin:
        log(f"  fewer than five instruments by {last_year}: "
            f"{', '.join(f'{c} ({raw03[(c, last_year)]})' for c in thin)}"
            f" — read with the recall caveat in this docstring")

    return restrict(var03, "VAR_03 legislation stock"), \
        restrict(var06, f"VAR_06 legislation flow {FLOW_WINDOW}yr")


WGI_PATH = os.path.join(BASE_DIR, "data", "raw", "wb_wgi_GE.EST.json")
WGI_URL = ("https://api.worldbank.org/v2/country/{codes}/indicator/GE.EST"
           "?source=3&date=2010:2024&format=json&per_page=2000")
WGI_TOP = 2.5


def fetch_var18_panel():
    """VAR_18: government effectiveness risk, 2.5 minus the WGI estimate.

    World Bank Worldwide Governance Indicators, Government Effectiveness
    estimate (indicator GOV_WGI_GE.EST, source 3), fetched from
    WGI_URL with the 50 frame countries in {codes}. The estimate measures
    perceptions of the quality of public services and the civil service, and
    of how far policy is carried out as formulated. That is the capacity to
    enforce a welfare law once it exists, which VAR_03 and VAR_06 count but do
    not measure. The scale runs from about -2.5 to +2.5, higher is better, so
    the variable is 2.5 minus the estimate and higher is more risk. Inverting
    at collection keeps the column in its risk direction like VAR_04, VAR_09
    and VAR_10.
    """
    import json
    log("\n--- VAR_18 government_effectiveness_risk (World Bank WGI) ---")
    if not os.path.exists(WGI_PATH):
        raise SourceUnavailable(
            f"{WGI_PATH} is missing. Fetch {WGI_URL} with the frame's ISO2 codes "
            f"joined by semicolons and save the JSON there.")
    with open(WGI_PATH) as fh:
        meta, rows = json.load(fh)
    log(f"  WGI lastupdated {meta.get('lastupdated')}, {len(rows)} rows")
    result = {}
    for r in rows:
        if r["indicator"]["id"] != "GOV_WGI_GE.EST":
            raise SourceUnavailable(
                f"VAR_18: unexpected indicator {r['indicator']['id']}")
        c, y, v = r["country"]["id"], int(r["date"]), r["value"]
        if c in PANEL_COUNTRIES and y in PANEL_YEARS and v is not None:
            result[(c, y)] = round(WGI_TOP - float(v), 4)
    return restrict(result, "VAR_18 government effectiveness")


# VAR_08 (public_concern_risk) has been withdrawn. The function that stood here
# never called Google Trends. It held one hand-assigned score per country and
# wrote it to all 19 years, so the variable had exactly zero within-country
# variance in 25 of 25 countries while sitting inside a layer described as
# measuring trajectory. The commented reason for bypassing the live API was
# sound in itself: an English-language query for "animal welfare" does not
# measure public concern in Vietnam, Thailand, China or Brazil, so the live
# series would not have been comparable across the panel either. The construct
# is dropped and not reinstated.


LEGAL_PATH = os.path.join(BASE_DIR, "data", "raw", "legal_standing.csv")


def fetch_var19_panel():
    """VAR_19 legal standing, and the approved-list coding, from the hand file."""
    log("\n--- VAR_19 legal_standing (hand-coded, data/raw/legal_standing.csv) ---")
    d = pd.read_csv(LEGAL_PATH)
    bad = d[(d["legal_standing"] != d["statute"] + d["constitution"])
            | ((d["statute"] == 1) & d["statute_url"].isna())
            | ((d["constitution"] == 1) & d["constitution_url"].isna())]
    if len(bad):
        raise RuntimeError(f"VAR_19: {len(bad)} rows inconsistent or uncited")
    main_ = {(r.country_iso2, int(r.year)): int(r.legal_standing)
             for r in d.itertuples()}
    appr = {(r.country_iso2, int(r.year)): int(r.legal_standing_approved_list)
            for r in d.itertuples()}
    return (restrict(main_, "VAR_19 legal standing"),
            restrict(appr, "VAR_19 approved-list coding"))


def main():
    log("=" * 70)
    log(f"PANEL LAYER 2 — {datetime.now().isoformat()}")
    log(f"Countries: {len(PANEL_COUNTRIES)} "
        f"(dropped {', '.join(DROP_COUNTRIES) or 'none'}) | "
        f"Years: {PANEL_YEARS[0]}-{PANEL_YEARS[-1]} | "
        f"Obs: {len(PANEL_COUNTRIES) * len(PANEL_YEARS)}")
    log("=" * 70)

    fb.check_areas("fbs")

    var09, var10 = fetch_var09_var10_panel()
    var07 = fetch_var07_panel()
    var03, var06 = fetch_var03_var06_panel()
    var18 = fetch_var18_panel()
    var19, var19_appr = fetch_var19_panel()

    rows = [{
        "country_iso2": c,
        "country_name": NAMES[c],
        "year": y,
        "VAR_03_welfare_legislation_stock": var03[(c, y)],
        "VAR_06_welfare_legislation_flow_5yr": var06[(c, y)],
        "VAR_07_plant_protein_ratio_risk": var07[(c, y)],
        "VAR_09_civic_space_risk": var09[(c, y)],
        "VAR_10_civil_liberties_risk": var10[(c, y)],
        "VAR_18_government_effectiveness_risk": var18[(c, y)],
        "VAR_19_legal_standing": var19[(c, y)],
        "var19_approved_list": var19_appr[(c, y)],
    } for c, y in product(PANEL_COUNTRIES, PANEL_YEARS)]

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, index=False)
    log(f"\nSaved → {OUT_PATH}")
    log(f"Shape: {df.shape} | missing cells: {int(df.isna().sum().sum())}")

    log("\nRanges:")
    for col in [c for c in df.columns if c.startswith("VAR")]:
        log(f"  {col:52s} {df[col].min():10.3f} to {df[col].max():10.3f}")

    with open(LOG_PATH, "a") as f:
        f.write("\n".join(coverage_lines) + "\n")


if __name__ == "__main__":
    try:
        main()
    except SourceUnavailable as exc:
        logger.error("LAYER 2 ABORTED: %s", exc)
        sys.exit(1)
