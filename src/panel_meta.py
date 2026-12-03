"""
AWPRI — the codebook, as the single place that defines what each variable is

Three files used to carry their own copy of the variable labels and layer
assignments: nowcast.py, policy_sim.py and the site generator. They drifted, and
by the time the review arrived the dashboard was describing a different index
from the manuscript. Everything that needs a label, a source, a direction or a
layer now imports it from here, and `python3 src/panel_meta.py` writes the
codebook out for the supplementary material.

The pathway field
-----------------
The review asked for a conceptual pathway from each indicator to specified
welfare harms. Every variable below states one, and states how well supported it
is, in the `support` field:

  direct     the variable counts animals, or counts instruments that bind how
             animals may be treated
  indirect   the variable measures a condition under which harms are more or
             less likely to be identified, contested or remedied
  assumed    the pathway is a premise of the index, not something this
             study establishes

Four of the 17 are `assumed`, and they are all of Layer 3. That is not a
concession made under pressure; it is the layer's actual epistemic status, and
an index that hid it would be worse. The paper should carry these labels into
the text so a reader can see which parts of the construct rest on evidence and
which rest on argument.

Direction
---------
Two fields, because one is not enough to say what is going on.

`source_direction` is what the underlying measure means. `risk_coded` means a
high value in the source is already high risk. `protective` means the opposite:
V-Dem's rule of law index and a count of welfare statutes are both good when
they are large.

`inverted_at` is where the flip happens, and it differs between variables that
are otherwise alike. Rule of law, civic space, civil liberties and government
effectiveness are inverted in the collection scripts, so panel_awpri_raw.csv
already holds them oriented to risk and their column names end in `_risk`. The
two legislation counts, the welfare research base and legal standing are
inverted in panel_assemble, so the raw file still holds the protective quantity
and the flip happens on the way into the index. Either is fine. Recording which
is not optional, because a reader who assumes the wrong one reads eight of the
17 variables backwards.

The `inverted_at: assembly` set is checked against panel_assemble.INVERT_VARS
when this module is imported. A sign error in exactly this place is what produced
the animal-rights defect in the published index, and it went unnoticed because
nothing compared the two lists.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_assemble import (ALL_VARS, SHORT_NAMES, INVERT_VARS,
                            LAYER1_VARS, LAYER2_VARS, LAYER3_VARS)
from panel_config import PANEL_COUNTRIES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LAYERS = {
    "L1": {"name": "Animal-use exposure",
           "vars": LAYER1_VARS,
           "construct": "How many animals a country uses, and how intensively, "
                        "which sets how much welfare is at stake before any "
                        "question of protection arises."},
    "L2": {"name": "Governance capacity",
           "vars": LAYER2_VARS,
           "construct": "Whether a country has binding animal welfare law and "
                        "the institutional conditions under which such law is "
                        "enforced and contested."},
    "L3": {"name": "AI amplification",
           "vars": LAYER3_VARS,
           "construct": "How much of a country's research effort and machinery "
                        "imports goes into automating animal agriculture, read "
                        "against how much research goes into animal welfare "
                        "itself."},
}

# id -> everything that has to be said about it. Nothing here is display sugar:
# `source` and `query` are what makes a number reproducible, and the review asked
# for both.
VARIABLES = {
    "VAR_01": {
        "label": "Farmed animals slaughtered per capita",
        "layer": "L1",
        "source": "FAOSTAT QCL (Crops and livestock products)",
        "query": "Producing animals/slaughtered, summed over non-overlapping "
                 "species series so one animal is counted once; FAO repeats the "
                 "same head count on the meat, offal, fat and hides rows",
        "unit": "head per person per year",
        "source_direction": "risk_coded",
        "inverted_at": "not inverted",
        "pathway": "Each slaughtered animal is an animal that lived under "
                   "husbandry and died in an abattoir. The count is the number "
                   "of animals exposed to whatever standards a country applies.",
        "support": "direct",
    },
    "VAR_02": {
        "label": "Aquatic animal share of flesh supply",
        "layer": "L1",
        "source": "FAOSTAT Food Balance Sheets, item 2960 Aquatic Animals",
        "query": "Aquatic animal supply as a share of total flesh supply. FBS "
                 "cannot separate farmed from wild-caught, so this is not an "
                 "aquaculture share and is not named as one",
        "unit": "proportion of flesh supply",
        "source_direction": "risk_coded",
        "inverted_at": "not inverted",
        "pathway": "Aquatic animals are excluded from most slaughter and "
                   "transport welfare law, are killed in numbers that are "
                   "counted by tonnage and not by individual, and their "
                   "capacity for suffering is contested in a way that keeps "
                   "them outside protective regimes.",
        "support": "direct",
    },
    "VAR_03": {
        "label": "Animal welfare legislation, stock",
        "layer": "L2",
        "source": "FAOLEX Open Data, complete collection",
        "query": "Binding instruments (Type of text Legislation or Regulation) "
                 "carrying the FAO keyword 'animal welfare', cumulative to the "
                 "year, per 1,000 indexed records for that country",
        "unit": "instruments per 1,000 indexed records",
        "source_direction": "protective",
        "inverted_at": "assembly",
        "pathway": "A binding instrument is a rule about how animals may be "
                   "kept, transported or killed. More of them means more "
                   "conduct is regulated. The per-1,000 denominator is there "
                   "because FAOLEX indexes some countries six times as deeply "
                   "as others, and an unnormalised count measures the indexing.",
        "support": "direct",
    },
    "VAR_04": {
        "label": "Rule of law",
        "layer": "L2",
        "source": "V-Dem v15, v2x_rule",
        "query": "Rule of law index, inverted so a high value is high risk",
        "unit": "index 0-1",
        "source_direction": "protective",
        "inverted_at": "collection",
        "pathway": "Animal welfare law binds only where law binds. Where courts "
                   "and inspectorates are weak, a statute on the books does not "
                   "change what happens in a shed.",
        "support": "indirect",
    },
    "VAR_05": {
        "label": "Meat supply per capita",
        "layer": "L1",
        "source": "FAOSTAT Food Balance Sheets, element 645",
        "query": "Meat supply quantity, kg per capita per year. FBS measures "
                 "supply, not consumption, and the label says so",
        "unit": "kg per person per year",
        "source_direction": "risk_coded",
        "inverted_at": "not inverted",
        "pathway": "Volume of animal product supplied is the demand signal that "
                   "sets how many animals are raised and how intensively.",
        "support": "direct",
    },
    "VAR_06": {
        "label": "Animal welfare legislation, five-year flow",
        "layer": "L2",
        "source": "FAOLEX Open Data, complete collection",
        "query": "Binding instruments carrying the keyword 'animal welfare' "
                 "dated within the preceding five years, per 1,000 indexed "
                 "records",
        "unit": "instruments per 1,000 indexed records",
        "source_direction": "protective",
        "inverted_at": "assembly",
        "pathway": "Recent instruments indicate a live legislative programme "
                   "and not a body of law that stopped being added to. "
                   "Stock and flow are separated because a country can have a "
                   "large historic stock and no current activity.",
        "support": "direct",
    },
    "VAR_07": {
        "label": "Animal share of protein supply",
        "layer": "L1",
        "source": "FAOSTAT Food Balance Sheets, element 674",
        "query": "Animal products (item 2941) as a share of animal plus "
                 "vegetal (item 2903) protein supply, g/capita/day",
        "unit": "proportion of protein supply",
        "source_direction": "risk_coded",
        "inverted_at": "not inverted",
        "pathway": "How much of a population's protein comes from animals sets "
                   "the scale of animal use per person independently of total "
                   "food volume, and is the quantity a dietary transition "
                   "would move.",
        "support": "direct",
    },
    "VAR_09": {
        "label": "Civic space",
        "layer": "L2",
        "source": "V-Dem v15, v2cseeorgs_osp and v2csprtcpt_osp",
        "query": "Mean of CSO entry and exit and CSO participatory environment, "
                 "inverted",
        "unit": "index, standardised scale",
        "source_direction": "protective",
        "inverted_at": "collection",
        "pathway": "Almost every documented case of intensive-farming cruelty "
                   "in the historical record was surfaced by an NGO, a "
                   "journalist or a whistleblower, not by an "
                   "inspectorate. Where civil society cannot organise, harms "
                   "are less likely to be identified at all.",
        "support": "indirect",
    },
    "VAR_10": {
        "label": "Civil liberties",
        "layer": "L2",
        "source": "V-Dem v15, v2x_civlib",
        "query": "Civil liberties index, inverted",
        "unit": "index 0-1",
        "source_direction": "protective",
        "inverted_at": "collection",
        "pathway": "Ag-gag statutes, restrictions on filming inside facilities "
                   "and constraints on protest all operate through civil "
                   "liberties, and each of them suppresses the evidence on "
                   "which welfare enforcement depends.",
        "support": "indirect",
    },
    "VAR_12": {
        "label": "AI research intensity",
        "layer": "L3",
        "source": "OpenAlex",
        "query": "Works with AI concepts as a percentage of the country's "
                 "total works, by publication year and author affiliation "
                 "country",
        "unit": "per cent of national research output",
        "source_direction": "risk_coded",
        "inverted_at": "not inverted",
        "pathway": "A large national AI research base is the capacity from "
                   "which agricultural automation is built. That capacity "
                   "reaching animal agriculture, and doing so in ways that "
                   "worsen welfare and do not improve it, is a premise of "
                   "this index and is not established by it.",
        "support": "assumed",
    },
    "VAR_13": {
        "label": "Precision agriculture research intensity",
        "layer": "L3",
        "source": "OpenAlex",
        "query": "Works on precision agriculture and livestock automation per "
                 "10,000 national works",
        "unit": "works per 10,000 national works",
        "source_direction": "risk_coded",
        "inverted_at": "not inverted",
        "pathway": "Research on automating livestock production is the closest "
                   "measurable proxy for technology that will be deployed on "
                   "animals. Whether such technology harms or helps welfare "
                   "depends on the application, and the direction assumed here "
                   "is that automation at scale increases stocking density and "
                   "reduces human contact.",
        "support": "assumed",
    },
    "VAR_14": {
        "label": "Animal welfare research base",
        "layer": "L3",
        "source": "OpenAlex",
        "query": "Works on animal welfare per 10,000 national works. Plain "
                 "animal welfare research, not AI-and-welfare",
        "unit": "works per 10,000 national works",
        "source_direction": "protective",
        "inverted_at": "assembly",
        "pathway": "A country with a substantial welfare research base has "
                   "expertise that can evaluate and contest new husbandry "
                   "technology. The welfare research base sits in Layer 3 "
                   "because the welfare research base is the quantity against "
                   "which the other two Layer 3 variables are read, which is a "
                   "claim about amplification. Placing the variable in Layer 2 "
                   "instead is reported as a robustness check.",
        "support": "assumed",
    },
    "VAR_16": {
        "label": "Livestock density",
        "layer": "L1",
        "source": "FAOSTAT Livestock Patterns, item 1752, element 7213",
        "query": "Major livestock types in livestock units (LSU) per hectare "
                 "of agricultural land. FAO converts head counts of cattle, "
                 "buffalo, sheep, goats, pigs, equids, camels and chickens "
                 "into LSU with regional coefficients",
        "unit": "LSU per hectare of agricultural land",
        "source_direction": "risk_coded",
        "inverted_at": "not inverted",
        "pathway": "More animals kept on each hectare means higher stocking "
                   "densities, more confinement and less space per animal, "
                   "which are the conditions most welfare standards for "
                   "housing are written to limit. Density sets the conditions "
                   "under which harm is likely and does not count harm, so "
                   "the pathway is indirect.",
        "support": "indirect",
    },
    "VAR_17": {
        "label": "Aquaculture production per capita",
        "layer": "L1",
        "source": "FAO FishStat Global aquaculture production, release 2026.1.0",
        "query": "Tonnes live weight (Q_tlw) summed over every species except "
                 "aquatic plants (PLANTAE AQUATICAE), all production "
                 "environments, divided by the FAOSTAT population used for "
                 "VAR_01. Values FAO imputed (flag I) are kept and their share "
                 "is logged",
        "unit": "kg live weight per person per year",
        "source_direction": "risk_coded",
        "inverted_at": "not inverted",
        "pathway": "Farmed fish and crustaceans are held at high densities for "
                   "their whole lives and are killed by methods that most "
                   "slaughter law does not regulate. FishStat separates farmed "
                   "from wild-caught production, which VAR_02 cannot do.",
        "support": "direct",
    },
    "VAR_18": {
        "label": "Government effectiveness",
        "layer": "L2",
        "source": "World Bank Worldwide Governance Indicators, GE.EST",
        "query": "Government Effectiveness estimate, computed as 2.5 minus "
                 "the estimate so a high value is high risk",
        "unit": "index, about 0 to 5",
        "source_direction": "protective",
        "inverted_at": "collection",
        "pathway": "A welfare statute changes practice only where the "
                   "inspectorate that enforces the statute is staffed and "
                   "carries out policy as written. VAR_03 and VAR_06 count "
                   "the law, and this variable measures the capacity to apply "
                   "the law.",
        "support": "indirect",
    },
    "VAR_19": {
        "label": "Legal standing of animals",
        "layer": "L2",
        "source": "Hand-coded from FAOLEX, the Harvard Animal Law & Policy "
                  "Program constitutions compilation and national legal "
                  "texts, data/raw/legal_standing.csv",
        "query": "One point when a national statute in force on 31 December "
                 "recognises animals as a class as sentient, or as having "
                 "intrinsic value, dignity or fellow-creature status. One more "
                 "point when a national constitutional provision in force on "
                 "31 December obliges the state to protect animals. The "
                 "article and URL of every legal text are in the file",
        "unit": "score 0 to 2",
        "source_direction": "protective",
        "inverted_at": "assembly",
        "pathway": "Recognition of sentience in statute, and a constitutional "
                   "duty to protect animals, bind how courts read every other "
                   "welfare rule and give animal interests weight against "
                   "economic interests in litigation.",
        "support": "direct",
    },
    "VAR_20": {
        "label": "Livestock machinery imports",
        "layer": "L3",
        "source": "UN Comtrade (HS 843410, 843621, 843629) and FAOSTAT "
                  "Livestock Patterns",
        "query": "Imports of milking machines, poultry incubators and brooders, "
                 "and other poultry machinery, in constant 2024 US dollars "
                 "(US GDP deflator from the FAOSTAT Macro Indicators file), "
                 "per 1,000 LSU held. Reported imports where filed, partner "
                 "mirror exports otherwise",
        "unit": "constant 2024 US dollars per 1,000 LSU",
        "source_direction": "risk_coded",
        "inverted_at": "not inverted",
        "pathway": "Milking and poultry machinery is the equipment that "
                   "mechanises dairy and poultry production. That mechanisation "
                   "raises flock and herd sizes and reduces human contact with "
                   "each animal is a premise of this index and is not "
                   "established by it. Countries that build the machinery "
                   "import less of it than they use, so the variable "
                   "understates mechanisation for Germany, the Netherlands, "
                   "Sweden, Italy, the United States and China.",
        "support": "assumed",
    },
}

# Variables in the published 15-variable index that no longer exist. Kept here
# because a reader comparing the manuscript to the repository has to be able to
# find out where they went without asking.
WITHDRAWN = {
    "VAR_08": {
        "label": "Public concern for animals",
        "reason": "Hand-assigned constant. The variable did not vary within a "
                  "country across 19 years and correlated with GDP per capita. "
                  "No source was recorded.",
    },
    "VAR_11": {
        "label": "AI governance framework covering non-human stakeholders",
        "reason": "The OECD.AI keyword search returned zero matches for all 25 "
                  "countries across animal, welfare, sentience, non-human, "
                  "livestock and species. That null is worth reporting and the "
                  "paper reports it, but a constant carries no information "
                  "about differences between countries. The published script "
                  "recoded it to whether any national AI strategy exists, from "
                  "a hand-typed dictionary, which measures technology policy "
                  "maturity, and nothing about animals.",
    },
    "VAR_15": {
        "label": "Livestock AI patent intensity",
        "reason": "No accessible source. EPO OPS and PATSTAT need credentials, "
                  "Google Patents needs a billed BigQuery project, PATENTSCOPE "
                  "has no API. The published series was a dictionary of 2022 "
                  "counts divided by one 2022 GDP figure and scaled backwards "
                  "at 20 per cent a year. VAR_13 now carries the construct.",
    },
}

# Display labels keyed by the column name that actually appears in the CSVs,
# which is what every consumer of this module needs.
COLS = [SHORT_NAMES[v] for v in ALL_VARS]
LABELS = {SHORT_NAMES[v]: VARIABLES[v]["label"] for v in ALL_VARS}
LAYER_OF = {SHORT_NAMES[v]: VARIABLES[v]["layer"] for v in ALL_VARS}
LAYER_NAME = {k: v["name"] for k, v in LAYERS.items()}
LAYER_COLS = {k: [SHORT_NAMES[v] for v in spec["vars"]] for k, spec in LAYERS.items()}
SUPPORT_OF = {SHORT_NAMES[v]: VARIABLES[v]["support"] for v in ALL_VARS}
PATHWAY_OF = {SHORT_NAMES[v]: VARIABLES[v]["pathway"] for v in ALL_VARS}
UNIT_OF = {SHORT_NAMES[v]: VARIABLES[v]["unit"] for v in ALL_VARS}
SOURCE_OF = {SHORT_NAMES[v]: VARIABLES[v]["source"] for v in ALL_VARS}
WEIGHT_OF = {SHORT_NAMES[v]: 1.0 / (3 * len(LAYERS[VARIABLES[v]["layer"]]["vars"]))
             for v in ALL_VARS}

# World Bank regional classification, https://datahelpdesk.worldbank.org/
# knowledgebase/articles/906519, as the World Bank API returned it on
# 2026-12-03. That release groups Pakistan with the Middle East and North Africa
# region and no longer with South Asia. The review objected to the six-region scheme
# the published paper used, which put Australia and New Zealand in an "Oceania"
# group of two and drew the other lines on no stated principle. Australia and
# New Zealand are East Asia and Pacific here, which is the point of using a
# published classification instead of inventing one: a reader can check it.
REGIONS = {
    "AU": "East Asia & Pacific", "CN": "East Asia & Pacific",
    "KR": "East Asia & Pacific", "NZ": "East Asia & Pacific",
    "TH": "East Asia & Pacific", "VN": "East Asia & Pacific",
    "JP": "East Asia & Pacific", "ID": "East Asia & Pacific",
    "MY": "East Asia & Pacific", "PH": "East Asia & Pacific",
    "DE": "Europe & Central Asia", "DK": "Europe & Central Asia",
    "ES": "Europe & Central Asia", "FR": "Europe & Central Asia",
    "GB": "Europe & Central Asia", "IT": "Europe & Central Asia",
    "NL": "Europe & Central Asia", "PL": "Europe & Central Asia",
    "SE": "Europe & Central Asia", "AT": "Europe & Central Asia",
    "CH": "Europe & Central Asia", "RO": "Europe & Central Asia",
    "RU": "Europe & Central Asia", "TR": "Europe & Central Asia",
    "UA": "Europe & Central Asia",
    "AR": "Latin America & Caribbean", "BR": "Latin America & Caribbean",
    "MX": "Latin America & Caribbean", "CL": "Latin America & Caribbean",
    "CO": "Latin America & Caribbean",
    "EG": "Middle East, North Africa, Afghanistan & Pakistan",
    "IR": "Middle East, North Africa, Afghanistan & Pakistan",
    "PK": "Middle East, North Africa, Afghanistan & Pakistan",
    "CA": "North America", "US": "North America",
    "IN": "South Asia",
    "KE": "Sub-Saharan Africa", "NG": "Sub-Saharan Africa",
    "ZA": "Sub-Saharan Africa", "ET": "Sub-Saharan Africa",
}


def _check():
    """Fail on import if the codebook and the pipeline disagree.

    A variable described here as protective must be one the assembly inverts.
    The published index got exactly this wrong for the animal-rights variable
    and nothing caught it, so it is checked and not trusted.
    """
    missing = [v for v in ALL_VARS if v not in VARIABLES]
    if missing:
        raise ImportError(f"no codebook entry for {missing}")
    extra = [v for v in VARIABLES if v not in ALL_VARS]
    if extra:
        raise ImportError(f"codebook describes {extra}, which the panel lacks")
    said = {v for v in ALL_VARS if VARIABLES[v]["inverted_at"] == "assembly"}
    done = set(INVERT_VARS)
    if said != done:
        raise ImportError(
            f"inversion mismatch: the codebook says {sorted(said)} are flipped "
            f"at assembly and panel_assemble flips {sorted(done)}"
        )
    for v in ALL_VARS:
        m = VARIABLES[v]
        if (m["source_direction"] == "risk_coded") != (m["inverted_at"] == "not inverted"):
            raise ImportError(
                f"{v} is {m['source_direction']} at source but says it is "
                f"inverted at '{m['inverted_at']}', which cannot both be true"
            )
    for v in ALL_VARS:
        if VARIABLES[v]["layer"] not in LAYERS:
            raise ImportError(f"{v} claims layer {VARIABLES[v]['layer']}")
        if v not in LAYERS[VARIABLES[v]["layer"]]["vars"]:
            raise ImportError(
                f"{v} says it is in {VARIABLES[v]['layer']} but that layer's "
                f"variable list does not contain it"
            )
    unplaced = [c for c in PANEL_COUNTRIES if c not in REGIONS]
    if unplaced:
        raise ImportError(f"no region for {unplaced}")
    if abs(sum(WEIGHT_OF.values()) - 1.0) > 1e-9:
        raise ImportError(
            f"the {len(ALL_VARS)} weights sum to {sum(WEIGHT_OF.values())}, "
            f"not one"
        )


_check()


def to_frame():
    import pandas as pd
    rows = []
    for v in ALL_VARS:
        m = VARIABLES[v]
        rows.append({"variable_id": v, "column_name": SHORT_NAMES[v],
                     "label": m["label"], "layer": m["layer"],
                     "layer_name": LAYERS[m["layer"]]["name"],
                     "weight_in_index": round(WEIGHT_OF[SHORT_NAMES[v]], 4),
                     "source": m["source"], "query": m["query"],
                     "unit": m["unit"],
                     "source_direction": m["source_direction"],
                     "inverted_at": m["inverted_at"],
                     "welfare_pathway": m["pathway"], "pathway_support": m["support"],
                     "status": "in the index"})
    for v, m in WITHDRAWN.items():
        rows.append({"variable_id": v, "column_name": "", "label": m["label"],
                     "layer": "", "layer_name": "", "weight_in_index": 0.0,
                     "source": "", "query": "", "unit": "",
                     "source_direction": "", "inverted_at": "",
                     "welfare_pathway": "", "pathway_support": "",
                     "status": "withdrawn: " + m["reason"]})
    return pd.DataFrame(rows)


def main():
    import pandas as pd
    out = os.path.join(BASE_DIR, "data", "final", "codebook.csv")
    df = to_frame()
    df.to_csv(out, index=False)
    print(f"{len(ALL_VARS)} variables in the index, {len(WITHDRAWN)} withdrawn")
    for lab, spec in LAYERS.items():
        names = [VARIABLES[v]["label"] for v in spec["vars"]]
        print(f"\n{lab} {spec['name']} ({len(spec['vars'])} variables, "
              f"weight {1/3:.3f})")
        for v in spec["vars"]:
            m = VARIABLES[v]
            print(f"  {v}  {m['label']:42s} "
                  f"{m['source_direction']:11s} {m['support']}")
    n = {s: sum(1 for v in ALL_VARS if VARIABLES[v]["support"] == s)
         for s in ("direct", "indirect", "assumed")}
    print(f"\npathway support: {n['direct']} direct, {n['indirect']} indirect, "
          f"{n['assumed']} assumed")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
