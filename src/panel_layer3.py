"""
AWPRI Panel — Layer 3 (annual)

VAR_12: ai_research_intensity_pct                   OpenAlex
VAR_13: precision_agriculture_intensity_per_10k     OpenAlex
VAR_14: animal_welfare_research_intensity_per_10k   OpenAlex, protective
VAR_20: livestock_machinery_usd_per_1000_lsu        UN Comtrade and FAOSTAT

VAR_20 is the value of imported dairy and poultry machinery (HS 843410 milking
machines, 843621 incubators and brooders, 843629 other poultry machinery) in
constant 2024 US dollars per 1,000 livestock units (LSU) held. The import values
come from data/raw/comtrade_machinery/machinery_values.csv, which
src/collect_comtrade.py builds. A reported import return is used wherever a
country filed one. Where a country filed no return, the sum of every partner's
reported exports to that country (the mirror value) is used, and the log names
each of those country-years. The LSU stock is FAOSTAT Livestock Patterns item
1752 "Major livestock types", element 5118. Countries that build this machinery
(Germany, the Netherlands, Sweden, Italy, the United States and China) import
less of it than they use, so VAR_20 understates mechanisation for those six
countries.

Built from the counts in data/raw/openalex_counts.csv, which src/collect_openalex.py
retrieves. No value in this file is generated, scaled, extrapolated or assumed.

What this replaces, and why
---------------------------
The version that produced the published dataset called no API at all. VAR_12 to
VAR_15 were 2022 figures typed into the script and scaled backwards by a fixed
compound rate, 15 per cent a year for the research variables and 20 per cent for
patents. Every country therefore had a year-on-year ratio of exactly 1.15 or
1.20, and within-country movement in the layer score correlated 1.0000 with
VAR_11 alone, because VAR_11 was the only variable in the layer that moved
independently. The layer had a time dimension only in the sense that it had a
year column.

VAR_11 is withdrawn. It was meant to record whether a country's national AI
governance framework extends to non-human stakeholders. The OECD.AI keyword
search run on 2026-03-03 returned zero matches for all 25 countries across
"animal", "welfare", "sentience", "non-human", "livestock" and "species". That
result is worth reporting and the paper should report it, but it is a constant:
a variable that takes the same value everywhere shifts every country's score by
the same amount and can carry no information about differences between them. The
script rescued its variance by recoding to whether a national AI strategy exists
at all, from a dictionary typed by hand, which measures the maturity of a
country's technology policy and nothing about animals. OECD.AI publishes
initiative start years but offers no export or API, so even the recoded variable
has no reproducible provenance.

VAR_15 is withdrawn. Livestock AI patent intensity has no accessible source. EPO
OPS and PATSTAT both require credentials, Google Patents needs a billed BigQuery
project, and PATENTSCOPE has no API. The published series was a dictionary of
2022 counts divided by a single 2022 GDP figure and scaled backwards at 20 per
cent a year. VAR_13 now carries what the patent variable was meant to carry: how
much of a country's research effort goes into agricultural automation.

The direct construct is not measurable
--------------------------------------
The obvious variable is the intersection: papers about AI applied to animal
welfare. It was queried first. For the United Kingdom, the most productive
country in the panel on this topic, '"animal welfare" AND ("machine learning" OR
"artificial intelligence")' returns 0 0 0 0 0 0 1 0 2 1 2 2 7 for 2010 to 2022.
Denmark, New Zealand, Kenya, Nigeria, Viet Nam and Thailand return zero in both
2015 and 2020. An indicator built on those counts is zero in most cells and noise
in the rest. So the layer measures the two capacities separately and lets the
relationship between them do the work: how much a country is building
agricultural automation, against how much it is studying the welfare of the
animals that automation is applied to.

Denominator
-----------
All three are shares of the country's total publication output in the same year,
not counts and not counts per head of population. A raw count measures the size
of the national research system more than anything else: the United States
published 43 precision-agriculture papers in 2010 and Kenya 3, but the United
States published 815,000 papers in total that year and Kenya 2,736. Dividing by
total output removes that. It does not remove the fact that a share computed on
3 papers is noisy, which is why the counts are carried through to the output file
alongside the shares.
"""

import os
import sys
import logging
from datetime import datetime
from itertools import product

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import (NAMES, OPENALEX_PATH, PANEL_YEARS, PANEL_COUNTRIES,
                          DROP_COUNTRIES)
import faostat_bulk as fb

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MACHINERY_DIR = os.path.join(BASE_DIR, "data", "raw", "comtrade_machinery")
LOG_PATH = os.path.join(BASE_DIR, "logs", "panel_coverage.txt")
OUT_PATH = os.path.join(BASE_DIR, "data", "processed", "panel_layer3.csv")
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
coverage_lines = []


def log(msg):
    logger.info(msg)
    coverage_lines.append(str(msg))


class SourceUnavailable(RuntimeError):
    """The OpenAlex counts are missing or incomplete. Never caught."""


# Scales chosen so the numbers are readable, not to change anything. AI research
# is a percentage of national output; the other two are per 10 thousand papers,
# because they are two orders of magnitude smaller.
AI_SCALE = 100
AG_SCALE = 10_000
AW_SCALE = 10_000


def load_counts():
    """The OpenAlex counts, one row per country-year, one column per construct."""
    path = os.path.join(BASE_DIR, OPENALEX_PATH)
    if not os.path.exists(path):
        raise SourceUnavailable(
            f"{OPENALEX_PATH} is not there. Run python3 src/collect_openalex.py "
            f"first; it needs a free key from https://openalex.org/pricing in "
            f"~/.openalex_api_key."
        )
    raw = pd.read_csv(path)
    log(f"  read {len(raw)} rows retrieved {sorted(raw['retrieved_at'].unique())}")

    wide = raw.pivot_table(index=["country_iso2", "year"],
                           columns="construct", values="count")

    need = {"AI_RESEARCH", "ANIMAL_WELFARE_RESEARCH",
            "PRECISION_AGRICULTURE", "TOTAL_OUTPUT"}
    absent = need - set(wide.columns)
    if absent:
        raise SourceUnavailable(
            f"openalex_counts.csv is missing the constructs {sorted(absent)}. "
            f"Re-run src/collect_openalex.py, which resumes and does not restart."
        )

    gaps = [(c, y) for c, y in product(PANEL_COUNTRIES, PANEL_YEARS)
            if (c, y) not in wide.index]
    if gaps:
        raise SourceUnavailable(
            f"{len(gaps)} of {len(PANEL_COUNTRIES) * len(PANEL_YEARS)} "
            f"country-years absent from openalex_counts.csv: {gaps[:10]}"
        )

    wide = wide.loc[[(c, y) for c, y in product(PANEL_COUNTRIES, PANEL_YEARS)]]

    if (wide["TOTAL_OUTPUT"] <= 0).any():
        bad = wide.index[wide["TOTAL_OUTPUT"] <= 0].tolist()
        raise SourceUnavailable(
            f"TOTAL_OUTPUT is zero or negative for {bad}, so the shares in this "
            f"layer have no denominator. A country with no publications at all is "
            f"a retrieval failure, not a fact."
        )
    return wide


def report_thin_cells(wide):
    """Say which shares rest on counts small enough to be noise.

    Not an error and nothing is dropped. A country that published two
    precision-agriculture papers in 2010 published two, and that is the
    observation. But a share computed on two papers moves by 50 per cent when
    one more appears, so the paper has to say how many cells are like that rather
    than let the reader assume the series is equally precise everywhere.
    """
    log("\n  cells resting on fewer than 10 papers:")
    for construct, label in [("PRECISION_AGRICULTURE", "precision agriculture"),
                             ("ANIMAL_WELFARE_RESEARCH", "animal welfare"),
                             ("AI_RESEARCH", "AI research")]:
        s = wide[construct]
        thin, zero = int((s < 10).sum()), int((s == 0).sum())
        log(f"    {label:22s} {thin:3d}/{len(s)} below 10, of which "
            f"{zero:3d} are exactly zero")
        if thin:
            worst = s[s < 10].groupby(level=0).size().sort_values(ascending=False)
            log(f"      {', '.join(f'{c} {n}yr' for c, n in worst.head(8).items())}")


LSP_MAJOR_LIVESTOCK = 1752   # Major livestock types
LSP_LSU_STOCK = 5118         # Stocks, in livestock units


def fetch_var20():
    """Imported dairy and poultry machinery per 1,000 LSU, constant 2024 USD."""
    log("\n--- VAR_20 livestock machinery (UN Comtrade, FAOSTAT LSU) ---")
    mach = pd.read_csv(os.path.join(MACHINERY_DIR, "machinery_values.csv"))
    defl = pd.read_csv(os.path.join(MACHINERY_DIR, "us_gdp_deflator.csv"))
    defl = dict(zip(defl["year"], defl["deflator_2015_100"]))
    rep = mach[mach["source"] == "reported"].groupby(
        ["country_iso2", "year"])["value_usd"].sum()
    mir = mach[mach["source"] == "mirror"].groupby(
        ["country_iso2", "year"])["value_usd"].sum()
    fb.check_areas("lsp")
    lsu = fb.series("lsp", [LSP_MAJOR_LIVESTOCK], LSP_LSU_STOCK, PANEL_YEARS,
                    "VAR_20 LSU stocks", unit="LSU")
    out, source, gaps = {}, {}, []
    for c, y in product(PANEL_COUNTRIES, PANEL_YEARS):
        if (c, y) in rep.index:
            v, src = rep[(c, y)], "reported"
        elif (c, y) in mir.index:
            v, src = mir[(c, y)], "mirror"
        else:
            gaps.append((c, y))
            continue
        if lsu.get((c, y)) is None or lsu[(c, y)] <= 0:
            gaps.append((c, y))
            continue
        real = v * defl[2024] / defl[y]
        out[(c, y)] = round(real / lsu[(c, y)] * 1000, 4)
        source[(c, y)] = src
    if gaps:
        raise SourceUnavailable(
            f"VAR_20: {len(gaps)} country-years with no import value or no LSU "
            f"stock: {', '.join(f'{c} {y}' for c, y in gaps)}")
    mirrored = sorted(k for k, v in source.items() if v == "mirror")
    log(f"  VAR_20: {len(out)} country-years, {len(mirrored)} from mirror "
        f"exports: {', '.join(f'{c} {y}' for c, y in mirrored)}")
    return out, source


def main():
    log("=" * 70)
    log(f"PANEL LAYER 3 — {datetime.now().isoformat()}")
    log(f"Countries: {len(PANEL_COUNTRIES)} "
        f"(dropped {', '.join(DROP_COUNTRIES) or 'none'}) | "
        f"Years: {PANEL_YEARS[0]}-{PANEL_YEARS[-1]} | "
        f"Obs: {len(PANEL_COUNTRIES) * len(PANEL_YEARS)}")
    log("VAR_11 and VAR_15 are withdrawn; see the module docstring.")
    log("=" * 70)

    log("\n--- OpenAlex counts ---")
    wide = load_counts()
    report_thin_cells(wide)

    var20, var20_src = fetch_var20()

    total = wide["TOTAL_OUTPUT"]
    rows = []
    for (iso2, year), r in wide.iterrows():
        rows.append({
            "country_iso2": iso2,
            "country_name": NAMES[iso2],
            "year": int(year),
            "VAR_12_ai_research_intensity_pct":
                round(r["AI_RESEARCH"] / r["TOTAL_OUTPUT"] * AI_SCALE, 4),
            "VAR_13_precision_agriculture_intensity_per_10k":
                round(r["PRECISION_AGRICULTURE"] / r["TOTAL_OUTPUT"] * AG_SCALE, 4),
            "VAR_14_animal_welfare_research_intensity_per_10k":
                round(r["ANIMAL_WELFARE_RESEARCH"] / r["TOTAL_OUTPUT"] * AW_SCALE, 4),
            "VAR_20_livestock_machinery_usd_per_1000_lsu":
                var20[(iso2, int(year))],
            "var20_source": var20_src[(iso2, int(year))],
            # The counts travel with the shares so a reader can see what each
            # share was computed on without going back to the raw file.
            "n_ai_research": int(r["AI_RESEARCH"]),
            "n_precision_agriculture": int(r["PRECISION_AGRICULTURE"]),
            "n_animal_welfare_research": int(r["ANIMAL_WELFARE_RESEARCH"]),
            "n_total_output": int(r["TOTAL_OUTPUT"]),
        })

    df = pd.DataFrame(rows)
    if df.isna().any().any():
        raise SourceUnavailable(
            f"{int(df.isna().sum().sum())} null cells after construction, which "
            f"should be impossible given the coverage check. Not writing."
        )
    df.to_csv(OUT_PATH, index=False)
    log(f"\nSaved → {OUT_PATH}")
    log(f"Shape: {df.shape} | missing cells: {int(df.isna().sum().sum())}")

    log("\nRanges:")
    for col in [c for c in df.columns if c.startswith("VAR")]:
        log(f"  {col:52s} {df[col].min():10.3f} to {df[col].max():10.3f}")

    # The defect this layer existed to hide was that its year-on-year ratio was
    # a constant. Reporting the spread of that ratio makes a return to a
    # generated series visible in the run log and not only in the data.
    log("\nWithin-country spread of the year-on-year ratio "
        "(0.0000 would mean the series is generated):")
    for col in [c for c in df.columns if c.startswith("VAR")]:
        sd = (df.sort_values("year").groupby("country_iso2")[col]
                .apply(lambda s: (s / s.shift()).std()).mean())
        log(f"  {col:52s} {sd:.4f}")

    with open(LOG_PATH, "a") as fh:
        fh.write("\n".join(coverage_lines) + "\n")


if __name__ == "__main__":
    try:
        main()
    except SourceUnavailable as exc:
        logger.error("LAYER 3 ABORTED: %s", exc)
        sys.exit(1)
