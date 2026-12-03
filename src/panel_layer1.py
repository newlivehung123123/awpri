"""
AWPRI Panel — Layer 1 (annual)

VAR_01: farmed_animals_slaughtered_per_capita   FAOSTAT QCL
VAR_02: aquatic_animal_share_of_flesh_supply    FAOSTAT FBS
VAR_04: rule_of_law_risk                        V-Dem v2x_rule, risk-inverted
VAR_05: meat_supply_per_capita_kg               FAOSTAT FBS
VAR_16: livestock_units_per_ha                  FAOSTAT Livestock Patterns
VAR_17: aquaculture_kg_live_weight_per_capita   FAO FishStat aquaculture

Read from the FAOSTAT bulk files through src/faostat_bulk.py, which checks the
area, element and unit of every row before it is used. The API host has been
returning HTTP 521 for days; the bulk files are the same observations.

There are no fallbacks. Every value written to data/processed/panel_layer1.csv
comes from FAOSTAT or V-Dem in the run that produced the file. If a source is
unreachable, or any country-year is missing, the run aborts and writes nothing.

Three things changed from the version that produced the published dataset, all
of them because the codes it used did not select what their variable names said.

VAR_01 asked QCL for item 1746 with element 5321. Item 1746 is "Cattle and
Buffaloes" and carries no slaughter rows at all, and element 5321 is in units of
1000 An, not head. There is no FAO aggregate that reports a slaughter count
across all meat, so the variable has to be summed from species series, and the
species have to be chosen so they do not overlap: FAO repeats the same head
count on the meat, offal, fat and hides rows of one animal, so a naive sum over
everything that matches multiplies the count by about four.

VAR_02 asked for item 2761, "Freshwater Fish", for a variable named aquaculture
share. That understates every coastal country: the United Kingdom is 3.7 per
cent on freshwater fish alone and 17.7 per cent on all aquatic animals. The item
is now 2960, which FAOSTAT called "Fish, Seafood" until the release of 23
November 2026 and "Aquatic Animals" since. The variable name has changed too,
because Food Balance
Sheets report supply and cannot distinguish farmed from wild-caught: a genuine
aquaculture share needs FishStat, and no item code in FBS can produce one.

VAR_05 asked for element 684 for a variable named meat consumption in kg. 684 is
"Fat supply quantity (g/capita/day)". Supply in kg/capita/yr is element 645. The
name has changed to say supply and no longer consumption, which is what FBS
measures.
"""

import os
import sys
import logging
from datetime import datetime
from itertools import product

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import (ISO2_LIST, ISO3_LIST, ISO3_TO_ISO2, NAMES,
                          FAO_CODES, VDEM_PATH,
                          PANEL_YEARS, PANEL_COUNTRIES, DROP_COUNTRIES)
import faostat_bulk as fb

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_PATH = os.path.join(BASE_DIR, "logs", "panel_coverage.txt")
OUT_PATH = os.path.join(BASE_DIR, "data", "processed", "panel_layer1.csv")
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
coverage_lines = []


def log(msg):
    logger.info(msg)
    coverage_lines.append(str(msg))


# The window and the country set are defined in panel_config, with the reasons,
# so that every layer is built over the same frame. QCL reaches back to 1961, so
# VAR_01 alone could run longer than PANEL_YEARS; it is held to the common window
# so the layer stays balanced.

# Species whose slaughter counts FAO reports in head. 1806 and 1807 are FAO's
# own aggregates (1806 = cattle + buffalo, 1807 = sheep + goat), verified against
# their components. Pigs have no aggregate, so the primary meat item is used.
# Game meat (1163) and other mammal meat (1166) are deliberately excluded: they
# are hunted and not farmed, and the variable is about farmed animals.
SLAUGHTER_HEAD = [
    1806,   # Beef and Buffalo Meat, primary
    1807,   # Sheep and Goat Meat
    1035,   # Meat of pig with the bone
    1097,   # Horse meat
    1108,   # Meat of asses
    1111,   # Meat of mules
    1127,   # Meat of camels
    1158,   # Meat of other domestic camelids
]

# Species FAO reports in thousands of head. 1808 is FAO's poultry aggregate
# (chickens, ducks, geese, turkeys, pigeons and other birds), verified against
# its components; rabbits and other domestic rodents are outside it.
SLAUGHTER_THOUSAND = [
    1808,   # Meat, Poultry
    1141,   # Meat of rabbits and hares
    1151,   # Meat of other domestic rodents
]

FBS_MEAT = 2943          # Meat
FBS_AQUATIC = 2960       # Aquatic Animals, called Fish, Seafood before 23 Nov 2026
FBS_SUPPLY_KG = 645      # Food supply quantity (kg/capita/yr)

POP_ITEM = 3010          # Population
POP_ELEMENT = 511        # Total Population - Both sexes


def fetch_population():
    """Annual population, the denominator for VAR_01.

    The published dataset divided by a single 2022 population applied to all
    19 years, which turns population growth into apparent movement in the
    variable. India grew by about 250 million over the panel window.
    """
    log("\n--- population denominator (FAOSTAT OA) ---")
    pop = fb.series("pop", [POP_ITEM], POP_ELEMENT, PANEL_YEARS,
                    "population", unit="1000 No", scale=1000)
    return fb.require_complete(pop, "population", PANEL_YEARS)


def fetch_var01(pop):
    """Farmed animals slaughtered per capita, summed over non-overlapping species.

    Poultry are between 75 and 99 per cent of this count in every country in the
    panel, so it is substantively a measure of how many birds a country kills.
    That is a fact about farmed-animal numbers and not a defect, but it has
    to be stated: the variable does not weight species by anything.
    """
    log("\n--- VAR_01 farmed_animals_slaughtered_per_capita ---")
    head = fb.series("qcl", SLAUGHTER_HEAD, 5320, PANEL_YEARS,
                     "VAR_01 head", unit="An")
    thousand = fb.series("qcl", SLAUGHTER_THOUSAND, 5321, PANEL_YEARS,
                         "VAR_01 thousand head", unit="1000 An", scale=1000)

    total = {k: head.get(k, 0.0) + thousand.get(k, 0.0)
             for k in set(head) | set(thousand)}
    fb.require_complete(total, "VAR_01 slaughter counts", PANEL_YEARS)

    return {k: round(v / pop[k], 4) for k, v in total.items() if k in pop}


def fetch_meat_supply():
    """Meat supply in kg/capita/yr. FBS element 645, the basis of VAR_05 and
    the denominator of VAR_02, so it is read once and shared."""
    log("\n--- meat supply (FBS 645 / 2943) ---")
    return fb.series("fbs", [FBS_MEAT], FBS_SUPPLY_KG, PANEL_YEARS,
                     "meat supply", unit="kg/cap")


def fetch_var02(meat):
    """Aquatic animals as a share of flesh supply.

    Not an aquaculture share. Food Balance Sheets report supply and do not
    separate farmed from wild-caught, so the farmed proportion cannot be
    recovered from this source at all.
    """
    log("\n--- VAR_02 aquatic_animal_share_of_flesh_supply ---")
    aquatic = fb.series("fbs", [FBS_AQUATIC], FBS_SUPPLY_KG, PANEL_YEARS,
                        "VAR_02 aquatic supply", unit="kg/cap")

    result = {}
    for key in set(meat) & set(aquatic):
        m, a = meat[key], aquatic[key]
        if m + a > 0:
            result[key] = round(a / (m + a) * 100, 2)
    return result


def fetch_var04():
    """Rule of law, risk-inverted. V-Dem v15 v2x_rule.

    VAR_03 was removed from this script. It read V-Dem v2xpe_exlpol, Exclusion
    by Political Group, which measures exclusion of human political groups and
    is already coded so that higher means more exclusion; the script then
    inverted it. The published series scored Denmark and Sweden as the
    highest-risk countries in the panel and China among the lowest. Animal
    protection law now enters through the documented-legislation series, and the
    World Animal Protection Index is used to validate the index from outside
    and is never an input to it.
    """
    log("\n--- VAR_04 rule_of_law_risk (V-Dem) ---")
    path = os.path.join(BASE_DIR, VDEM_PATH)
    if not os.path.exists(path):
        raise fb.BulkUnavailable(f"V-Dem file not found at {path}")

    vdem = pd.read_csv(path, usecols=["country_text_id", "year", "v2x_rule"])
    vdem = vdem[vdem["country_text_id"].isin(ISO3_LIST)
                & vdem["year"].isin(PANEL_YEARS)]
    vdem["iso2"] = vdem["country_text_id"].map(ISO3_TO_ISO2)
    log(f"  V-Dem rows: {len(vdem)}")

    return {(r.iso2, r.year): round(1 - r.v2x_rule, 4)
            for r in vdem.itertuples() if not pd.isna(r.v2x_rule)}


def fetch_var05(meat):
    """Meat supply per capita in kg/capita/yr. FBS element 645."""
    log("\n--- VAR_05 meat_supply_per_capita_kg ---")
    return {k: round(v, 2) for k, v in meat.items()}


LSP_MAJOR_LIVESTOCK = 1752   # Major livestock types, FAO's all-species aggregate
LSP_LSU_PER_HA = 7213        # Livestock units per agricultural land area (LSU/ha)

FISHSTAT_DIR = os.path.join(BASE_DIR, "data", "raw",
                            "fishstat_aquaculture_2026.1.0")
FISHSTAT_URL = "https://www.fao.org/fishery/static/Data/Aquaculture_2026.1.0.zip"
FISHSTAT_PLANTS = "PLANTAE AQUATICAE"


def fetch_var16():
    """Livestock density, in livestock units per hectare of agricultural land.

    FAOSTAT Livestock Patterns (Environment_LivestockPatterns), item 1752 "Major
    livestock types" and element 7213. FAO converts head counts of cattle,
    buffalo, sheep, goats, pigs, equids, camels and chickens into livestock units
    (LSU) with regional coefficients, so a hectare carrying one dairy cow and a
    hectare carrying several hundred hens are put on one scale. The bulk file is
    https://bulks-faostat.fao.org/production/Environment_LivestockPatterns_E_All_Data_(Normalized).zip
    """
    log("\n--- VAR_16 livestock_units_per_ha (FAOSTAT Livestock Patterns) ---")
    lsu = fb.series("lsp", [LSP_MAJOR_LIVESTOCK], LSP_LSU_PER_HA, PANEL_YEARS,
                    "VAR_16 livestock density", unit="LSU/ha")
    return {k: round(v, 4) for k, v in lsu.items()}


def fetch_var17(pop):
    """Aquaculture production of animals, kg live weight per person.

    FAO FishStat Global aquaculture production, release 2026.1.0, from
    https://www.fao.org/fishery/static/Data/Aquaculture_2026.1.0.zip
    Every species row in tonnes of live weight (MEASURE Q_tlw) is summed by
    country and year across all production environments, except the species
    FAO groups as "PLANTAE AQUATICAE" (seaweeds and other aquatic plants). The
    total is divided by the FAOSTAT population used for VAR_01.

    Countries are matched on the ISO2 code in FAO's own country list
    (CL_FI_COUNTRY_GROUPS), never on a number typed here. FishStat code 156 is
    China excluding Hong Kong, Macao and Taiwan, which is the same territory as
    FAOSTAT area 41.

    FishStat flags each value. Values flagged I were imputed by FAO because the
    country did not report, and their share is logged per country. Spain flagged
    a set of species as suppressed for confidentiality (Q, value 0) in 2023 and
    2024, so the Spanish totals for those years omit them. Before suppression
    those species came to under 250 tonnes a year of animals, against a Spanish
    total of about 245,000 tonnes.
    """
    log("\n--- VAR_17 aquaculture_kg_live_weight_per_capita (FishStat) ---")
    log(f"  source {FISHSTAT_URL}")
    path = os.path.join(FISHSTAT_DIR, "Aquaculture_Quantity.csv")
    if not os.path.exists(path):
        raise fb.BulkUnavailable(
            f"{path} is missing. Download {FISHSTAT_URL} and extract it to "
            f"data/raw/fishstat_aquaculture_2026.1.0/.")
    read = dict(keep_default_na=False, na_values=[""])
    q = pd.read_csv(path, dtype={"COUNTRY.UN_CODE": str}, **read)
    countries = pd.read_csv(os.path.join(FISHSTAT_DIR, "CL_FI_COUNTRY_GROUPS.csv"),
                            dtype={"UN_Code": str}, **read)
    species = pd.read_csv(os.path.join(FISHSTAT_DIR, "CL_FI_SPECIES_GROUPS.csv"),
                          **read)

    un_to_iso2 = {r.UN_Code: r.ISO2_Code
                  for r in countries.itertuples() if r.ISO2_Code in ISO2_LIST}
    missing = sorted(set(ISO2_LIST) - set(un_to_iso2.values()))
    if missing:
        raise fb.BulkUnavailable(
            f"VAR_17: FishStat country list has no ISO2 entry for {missing}.")
    group = dict(zip(species["3A_Code"], species["Major_Group"]))
    unknown = set(q["SPECIES.ALPHA_3_CODE"]) - set(group)
    if unknown:
        raise fb.BulkUnavailable(
            f"VAR_17: {len(unknown)} species codes are not in FAO's species list.")

    units = set(q["MEASURE"].unique())
    if units != {"Q_tlw"}:
        raise fb.BulkUnavailable(
            f"VAR_17: expected only tonnes live weight (Q_tlw), found {sorted(units)}.")

    q = q[q["COUNTRY.UN_CODE"].isin(un_to_iso2)
          & q["PERIOD"].isin(PANEL_YEARS)].copy()
    q["iso2"] = q["COUNTRY.UN_CODE"].map(un_to_iso2)
    q["group"] = q["SPECIES.ALPHA_3_CODE"].map(group)
    plants = q["group"].eq(FISHSTAT_PLANTS)
    log(f"  {int(plants.sum())} rows of aquatic plants excluded, "
        f"{q.loc[plants, 'VALUE'].sum():,.0f} tonnes over the window")
    animals = q[~plants]

    tonnes = animals.groupby(["iso2", "PERIOD"])["VALUE"].sum()
    result = {}
    for (c, y), t in tonnes.items():
        if (c, int(y)) in pop:
            result[(c, int(y))] = round(t * 1000 / pop[(c, int(y))], 4)

    panel = animals[animals["iso2"].isin(PANEL_COUNTRIES)]
    by_status = panel.groupby("STATUS")["VALUE"].sum()
    share = (by_status / by_status.sum()).round(4)
    log("  share of panel tonnes by FishStat flag: "
        + ", ".join(f"{k or 'blank'} {v:.4f}" for k, v in share.items()))
    imputed = (panel[panel["STATUS"].eq("I")].groupby("iso2")["VALUE"].sum()
               / panel.groupby("iso2")["VALUE"].sum()).fillna(0)
    high = imputed[imputed > 0.25].sort_values(ascending=False)
    log("  countries with over 25 percent of tonnes imputed by FAO (flag I): "
        + ", ".join(f"{c} {v:.3f}" for c, v in high.items()))
    suppressed = panel[panel["STATUS"].eq("Q")]
    for (c, y), n in suppressed.groupby(["iso2", "PERIOD"]).size().items():
        log(f"  {c} {y}: {n} species suppressed for confidentiality (flag Q, "
            f"value 0), so the total omits them")
    return result


def restrict(result, label):
    """Keep only the panel countries, then require every country-year present."""
    kept = {(c, y): v for (c, y), v in result.items() if c in PANEL_COUNTRIES}
    gaps = [(c, y) for c, y in product(PANEL_COUNTRIES, PANEL_YEARS)
            if kept.get((c, y)) is None or pd.isna(kept.get((c, y)))]
    if gaps:
        by_country = {}
        for c, y in gaps:
            by_country.setdefault(c, []).append(y)
        detail = "; ".join(f"{c}: {len(ys)} yrs ({min(ys)}-{max(ys)})"
                           for c, ys in sorted(by_country.items()))
        raise fb.BulkUnavailable(
            f"{label}: {len(gaps)} of "
            f"{len(PANEL_COUNTRIES) * len(PANEL_YEARS)} country-years missing. "
            f"{detail}"
        )
    log(f"  {label}: {len(kept)} country-years, complete")
    return kept


def main():
    log("=" * 70)
    log(f"PANEL LAYER 1 — {datetime.now().isoformat()}")
    log(f"Countries: {len(PANEL_COUNTRIES)} "
        f"(dropped {', '.join(DROP_COUNTRIES) or 'none'}) | "
        f"Years: {PANEL_YEARS[0]}-{PANEL_YEARS[-1]} | "
        f"Obs: {len(PANEL_COUNTRIES) * len(PANEL_YEARS)}")
    log("=" * 70)

    for dataset in ("qcl", "fbs", "pop", "lsp"):
        fb.check_areas(dataset)

    pop = fetch_population()
    meat = fetch_meat_supply()
    var01 = restrict(fetch_var01(pop), "VAR_01")
    var02 = restrict(fetch_var02(meat), "VAR_02")
    var04 = restrict(fetch_var04(), "VAR_04")
    var05 = restrict(fetch_var05(meat), "VAR_05")
    var16 = restrict(fetch_var16(), "VAR_16")
    var17 = restrict(fetch_var17(pop), "VAR_17")

    rows = [{
        "country_iso2": c,
        "country_name": NAMES[c],
        "year": y,
        "VAR_01_farmed_animals_slaughtered_per_capita": var01[(c, y)],
        "VAR_02_aquatic_animal_share_of_flesh_supply": var02[(c, y)],
        "VAR_04_rule_of_law_risk": var04[(c, y)],
        "VAR_05_meat_supply_per_capita_kg": var05[(c, y)],
        "VAR_16_livestock_units_per_ha": var16[(c, y)],
        "VAR_17_aquaculture_kg_live_weight_per_capita": var17[(c, y)],
    } for c, y in product(PANEL_COUNTRIES, PANEL_YEARS)]

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, index=False)
    log(f"\nSaved → {OUT_PATH}")
    log(f"Shape: {df.shape} | missing cells: {int(df.isna().sum().sum())}")

    log("\nRanges:")
    for col in [c for c in df.columns if c.startswith("VAR")]:
        log(f"  {col:52s} {df[col].min():10.3f} to {df[col].max():10.3f}")

    with open(LOG_PATH, "a") as fh:
        fh.write("\n".join(coverage_lines) + "\n")


if __name__ == "__main__":
    try:
        main()
    except fb.BulkUnavailable as exc:
        logger.error("LAYER 1 ABORTED: %s", exc)
        sys.exit(1)
