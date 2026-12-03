"""
AWPRI Panel — assembly and normalisation

Merges the three layer files, puts every variable on a common risk direction,
normalises within year, and averages up: variables to layer scores, layer scores
to the index. Equal weights throughout, as in the published design.

Outputs
  data/final/panel_awpri_raw.csv         merged values on their own scales
  data/final/panel_awpri_normalized.csv  normalised values, layer scores, AWPRI
  data/final/panel_awpri_wide.csv        one row per country, columns var_year

The 2024 edition has 17 variables: the 12 of the rebuilt 2022 design, plus
livestock density (VAR_16) and aquaculture production per person (VAR_17) in L1,
government effectiveness (VAR_18) and the legal standing of animals (VAR_19) in
L2, and imports of dairy and poultry machinery per livestock unit (VAR_20) in L3.
VAR_19 is protective and is inverted below with VAR_03, VAR_06 and VAR_14.

The rebuilt 2022 design had 12 variables, not 15. Five were withdrawn during the
data audit and each is recorded at the point in its layer script where it stood:

  VAR_03  animal_rights_risk          V-Dem Exclusion by Political Group, used
                                      with the sign inverted, so Denmark and
                                      Sweden scored as the highest-risk countries
                                      in the panel and China among the lowest
  VAR_06  animal_rights_delta_risk    the annual first difference of VAR_03, so
                                      it inherited the same construct and sign
  VAR_08  public_concern_risk         one hand-assigned score per country written
                                      to every year, zero within-country variance
  VAR_11  ai_governance_aw_risk       zero variance in its stated construct; the
                                      variance it had came from a hand-typed
                                      recoding to something else
  VAR_15  patent_intensity            no accessible source; the series was a 2022
                                      dictionary scaled backwards at 20 per cent

Two of the five have been rebuilt and not left out. VAR_03 and VAR_06 keep
their numbers and their place in the design — a stock of animal welfare law and
its recent flow — but are now counted from dated statutory instruments in
FAOLEX and are no longer derived from a political exclusion index. The construction is
in panel_layer2.py, the collection in collect_faolex.py, and every instrument
counted carries a record id and a public URL, so any country-year figure can be
checked one law at a time. VAR_08, VAR_11 and VAR_15 remain withdrawn.

The layers are no longer of equal size: four variables, then five, then three.
They still carry equal weight in the index, because the weighting is a claim
about the three constructs and not about how many indicators each was measured
with. The paper should state this and not leave it to be noticed, since
it means a single Layer 1 variable now moves the index more than a single Layer 2
variable does.
"""

import os
import sys
import logging
from datetime import datetime
from itertools import product

import pandas as pd
import numpy as np
from scipy.stats import skew

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import NAMES, PANEL_YEARS, PANEL_COUNTRIES, DROP_COUNTRIES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
FINAL_DIR = os.path.join(BASE_DIR, "data", "final")
LOG_PATH = os.path.join(BASE_DIR, "logs", "panel_coverage.txt")
os.makedirs(FINAL_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

RAW_OUT = os.path.join(FINAL_DIR, "panel_awpri_raw.csv")
NORM_OUT = os.path.join(FINAL_DIR, "panel_awpri_normalized.csv")
WIDE_OUT = os.path.join(FINAL_DIR, "panel_awpri_wide.csv")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
coverage_lines = []


def log(msg):
    logger.info(msg)
    coverage_lines.append(str(msg))


class AssemblyError(RuntimeError):
    """The layer files do not describe the panel this script expects."""


# Layer 1 is animal-use exposure: how many animals a country uses and how much
# of its diet comes from them. Layer 2 is governance capacity: whether the
# country legislates on animal welfare, and whether it has the rule of law and
# the civic space for that legislation to mean anything. Layer 3 is AI
# amplification.
#
# Two variables changed layer when the index was reframed around exposure and
# governance and no longer around a "Current Welfare State". VAR_04, rule of law,
# is a governance variable and was in Layer 1. VAR_07, the animal share of
# protein supply, is an exposure variable and was in Layer 2. Under the old
# framing both placements were arguable; under this one they were backwards, and
# leaving them would have meant defining the layers one way in the paper and
# computing them another.
#
# VAR_14 is the one placement that stays arguable. It counts a country's animal
# welfare research output, which is research capacity and so reads as governance.
# It is kept in Layer 3 because of what it does there: it is the welfare-specific
# research base against which the AI and precision-agriculture research bases are
# read, so a country automating its agriculture without a welfare literature
# scores worse than one doing both. That is a claim about amplification, not
# about governance in general. The paper reports the alternative.
LAYER1_VARS = ["VAR_01", "VAR_02", "VAR_05", "VAR_07", "VAR_16", "VAR_17"]
LAYER2_VARS = ["VAR_03", "VAR_04", "VAR_06", "VAR_09", "VAR_10", "VAR_18",
               "VAR_19"]
LAYER3_VARS = ["VAR_12", "VAR_13", "VAR_14", "VAR_20"]
ALL_VARS = LAYER1_VARS + LAYER2_VARS + LAYER3_VARS

# Column name in the layer file, and the short name used in the outputs. The
# columns are named for what the variable measures. The published dataset's
# names described the intended construct and not the retrieved quantity —
# "aquaculture_pct" for a food-supply share that cannot distinguish farmed from
# wild-caught, "meat_consumption_kg" for a supply figure — and a mismatch of
# exactly that kind is how three wrong FAOSTAT codes went unnoticed.
RAW_COLS = {
    "VAR_01": "VAR_01_farmed_animals_slaughtered_per_capita",
    "VAR_02": "VAR_02_aquatic_animal_share_of_flesh_supply",
    "VAR_04": "VAR_04_rule_of_law_risk",
    "VAR_05": "VAR_05_meat_supply_per_capita_kg",
    "VAR_03": "VAR_03_welfare_legislation_stock",
    "VAR_06": "VAR_06_welfare_legislation_flow_5yr",
    "VAR_07": "VAR_07_plant_protein_ratio_risk",
    "VAR_09": "VAR_09_civic_space_risk",
    "VAR_10": "VAR_10_civil_liberties_risk",
    "VAR_12": "VAR_12_ai_research_intensity_pct",
    "VAR_13": "VAR_13_precision_agriculture_intensity_per_10k",
    "VAR_14": "VAR_14_animal_welfare_research_intensity_per_10k",
    "VAR_16": "VAR_16_livestock_units_per_ha",
    "VAR_17": "VAR_17_aquaculture_kg_live_weight_per_capita",
    "VAR_18": "VAR_18_government_effectiveness_risk",
    "VAR_19": "VAR_19_legal_standing",
    "VAR_20": "VAR_20_livestock_machinery_usd_per_1000_lsu",
}

SHORT_NAMES = {
    "VAR_01": "farmed_animals_per_capita",
    "VAR_02": "aquatic_share_of_flesh",
    "VAR_04": "rule_of_law_risk",
    "VAR_05": "meat_supply_kg",
    "VAR_03": "welfare_legislation_stock_risk",
    "VAR_06": "welfare_legislation_flow_risk",
    "VAR_07": "animal_protein_share",
    "VAR_09": "civic_space_risk",
    "VAR_10": "civil_liberties_risk",
    "VAR_12": "ai_research_intensity",
    "VAR_13": "precision_ag_intensity",
    "VAR_14": "animal_welfare_research_risk",
    "VAR_16": "livestock_density",
    "VAR_17": "aquaculture_per_capita",
    "VAR_18": "government_effectiveness_risk",
    "VAR_19": "legal_standing_risk",
    "VAR_20": "livestock_machinery",
}

# Higher values of these mean less risk, so they are flipped after normalisation.
# Four variables are in this state. A country doing more animal welfare research
# is better placed to notice welfare harm, not worse; a country with more animal
# welfare law on its books, and more of it passed recently, is likewise better
# placed, and so is a country whose statute or constitution recognises animals
# (VAR_19). Everything else is written in risk terms by the layer script that
# produces it, which is where the direction belongs — VAR_04, VAR_09 and VAR_10
# are inverted at source against the V-Dem scale, and the arithmetic is visible
# there.
#
# For these three the raw file holds the protective quantity, on its own scale,
# and the short name carries the "_risk" suffix because it names the variable as
# it enters the index. This is the one place in the pipeline where the direction
# of a variable is set, and it is set in a list you can read. The published index
# inverted VAR_03 too, but by accident and nowhere on the record, which is how a
# statute count ended up entering the score as though more law meant more risk.
INVERT_VARS = ["VAR_03", "VAR_06", "VAR_14", "VAR_19"]

# Log transform before normalisation. The reason to transform at all is narrow:
# min-max on a variable with a long right tail lets the single largest
# observation define the whole upper range and squashes everyone else towards
# zero. That is a problem about right tails specifically.
#
# The rule has two conditions and both are needed.
#
#   1. skew > +1. Not |skew| > 1. A left-skewed variable has the mirror problem,
#      and log1p always makes left skew worse and never better, because it
#      compresses the right tail. The first version of this rule tested the
#      absolute value and duly transformed the animal protein share, whose skew
#      is -1.19, and made it -1.36.
#
#   2. |skew| after the transform is below 1. A transform that leaves the
#      distribution still skewed has not solved the problem it was applied for
#      and has added an undocumented nonlinearity for nothing. This is what
#      excludes the two V-Dem risk variables: civic space goes 1.48 to 1.02 and
#      civil liberties 1.50 to 1.29, so neither is transformed, and both are
#      reported with their untransformed skew instead.
#
# On this panel the rule selects the three OpenAlex intensities and nothing
# else, which is also the substantive answer: they are the only variables built
# from counts, and counts of publications are close to log-normal.
#
# The realised before-and-after skew of every variable is printed by build_raw
# whether it is transformed or not, so a release that changes the distributions
# changes the transforms and does not silently keep these ones.
SKEW_THRESHOLD = 1.0


def load_and_merge():
    """The three layer files, inner-joined on the panel frame.

    Inner, not outer. An outer join fills whatever one layer has and another
    lacks with nulls, and the layer means below use nanmean, so a country missing
    from Layer 3 would still receive an AWPRI score computed from two thirds of
    the index without anything in the output marking it. That is how the merge
    behaved when the layers ran over different windows.
    """
    frames = {}
    for n, name in [(1, "panel_layer1.csv"), (2, "panel_layer2.csv"),
                    (3, "panel_layer3.csv")]:
        path = os.path.join(PROC_DIR, name)
        if not os.path.exists(path):
            raise AssemblyError(f"{name} is not in data/processed/. "
                                f"Run src/panel_layer{n}.py first.")
        frames[n] = pd.read_csv(path)
        log(f"  Layer {n}: {frames[n].shape}  {name}")

    df = frames[1].merge(frames[2], on=["country_iso2", "country_name", "year"],
                         how="inner")
    df = df.merge(frames[3], on=["country_iso2", "country_name", "year"],
                  how="inner")
    df = df.sort_values(["country_iso2", "year"]).reset_index(drop=True)

    expected = set(product(PANEL_COUNTRIES, PANEL_YEARS))
    actual = set(zip(df["country_iso2"], df["year"]))
    if actual != expected:
        raise AssemblyError(
            f"the merged panel is not the frame in panel_config: "
            f"{len(expected - actual)} country-years expected and absent "
            f"{sorted(expected - actual)[:8]}, "
            f"{len(actual - expected)} present and unexpected "
            f"{sorted(actual - expected)[:8]}. Re-run the layer scripts."
        )

    missing = [c for c in RAW_COLS.values() if c not in df.columns]
    if missing:
        raise AssemblyError(
            f"the layer files do not carry {missing}. The column names in "
            f"RAW_COLS must match what the layer scripts write; a name that no "
            f"longer exists would otherwise become a column of nulls and drop "
            f"silently out of its layer mean."
        )

    log(f"  merged: {df.shape} — {df['country_iso2'].nunique()} countries, "
        f"{df['year'].nunique()} years, {int(df.isna().sum().sum())} null cells")
    return df


def decide_transform(s):
    """Whether to log1p this series, with the numbers behind the decision.

    Returns (apply, skew_before, skew_after_or_None, reason).
    """
    before = skew(s)
    if before <= SKEW_THRESHOLD:
        return False, before, None, "not right-skewed enough to need it"
    if s.min() <= -1:
        return False, before, None, "log1p undefined at this minimum"
    after = skew(np.log1p(s))
    if abs(after) >= SKEW_THRESHOLD:
        return False, before, after, "log1p would not bring it below the threshold"
    return True, before, after, "log1p applied"


def build_raw(df):
    """Variables on their own scales, with the log rule applied and reported."""
    raw = df[["country_iso2", "country_name", "year"]].copy()
    log("\n  distribution and transform:")
    logged = []
    for var in ALL_VARS:
        s = df[RAW_COLS[var]].astype(float)
        apply, before, after, reason = decide_transform(s)
        raw[SHORT_NAMES[var]] = np.log1p(s) if apply else s
        if apply:
            logged.append(var)
        shown = f"-> {after:+5.2f}" if after is not None else "          "
        log(f"    {SHORT_NAMES[var]:30s} skew {before:+6.2f} {shown}  {reason}")
    log(f"    transformed: {', '.join(logged) or 'none'}")
    return raw


def minmax(s):
    """Min-max a series to [0,1]. A constant series returns 0.5 throughout."""
    valid = s.dropna()
    if valid.empty:
        return s.copy()
    lo, hi = valid.min(), valid.max()
    if hi == lo:
        return pd.Series(np.where(s.isna(), np.nan, 0.5), index=s.index)
    return (s - lo) / (hi - lo)


def normalize_panel(raw):
    """Min-max within each year, then flip the protective variables.

    Within year, so that a country's position is read against its contemporaries
    and not against the panel's own history. The consequence, which the paper
    has to state, is that the normalised score is a rank-like quantity: if every
    country improved in absolute terms between two years, the normalised values
    would not move at all.

    Inversion is applied after normalisation, as 1 - v, and not by
    subtracting from a pooled maximum beforehand. The two are arithmetically
    identical here; this way the direction of every variable is legible at the
    point where it is set.
    """
    norm = raw[["country_iso2", "country_name", "year"]].copy()
    invert = {SHORT_NAMES[v] for v in INVERT_VARS}

    for var in ALL_VARS:
        col = SHORT_NAMES[var]
        out = pd.Series(index=raw.index, dtype=float)
        for year in PANEL_YEARS:
            mask = raw["year"] == year
            out.loc[mask] = minmax(raw.loc[mask, col]).values
        if col in invert:
            out = 1 - out
        norm[col] = out.round(4)
    return norm


def compute_scores(norm):
    """Layer means, then the equal-weighted mean of the three layer scores."""
    for label, vars_ in [("L1", LAYER1_VARS), ("L2", LAYER2_VARS),
                         ("L3", LAYER3_VARS)]:
        cols = [SHORT_NAMES[v] for v in vars_]
        if norm[cols].isna().any().any():
            raise AssemblyError(
                f"{label} has null cells in {cols}, so a mean over them would be "
                f"taken across a different number of variables for different "
                f"countries. Not scoring."
            )
        norm[f"{label}_score"] = norm[cols].mean(axis=1).round(4)

    norm["AWPRI_score"] = norm[["L1_score", "L2_score",
                                "L3_score"]].mean(axis=1).round(4)
    return norm


def build_wide(norm):
    """One row per country, one column per variable-year. For PCA and clustering.

    24 rows and 12 x 13 + 4 x 13 = 208 columns. The published wide file had 25
    rows and 285 columns, and the clustering was run on it: with fewer countries
    than columns, the k-means solution is fitted in a space where every point is
    nearly equidistant from every other. That was true of the published analysis
    and is more true here, which is why the paper should cluster on the layer
    scores and not on all 182 columns.
    """
    cols = [SHORT_NAMES[v] for v in ALL_VARS] + \
           ["L1_score", "L2_score", "L3_score", "AWPRI_score"]
    wide = norm.pivot(index=["country_iso2", "country_name"],
                      columns="year", values=cols)
    wide.columns = [f"{c}_{y}" for c, y in wide.columns]
    return wide.reset_index()


def validate(raw, norm, wide):
    """Refuse to write anything that is not the panel described in panel_config."""
    n_expected = len(PANEL_COUNTRIES) * len(PANEL_YEARS)
    checks = [
        (len(norm) == n_expected,
         f"{len(norm)} rows, expected {n_expected}"),
        (norm["country_iso2"].nunique() == len(PANEL_COUNTRIES),
         f"{norm['country_iso2'].nunique()} countries, "
         f"expected {len(PANEL_COUNTRIES)}"),
        (norm["year"].nunique() == len(PANEL_YEARS),
         f"{norm['year'].nunique()} years, expected {len(PANEL_YEARS)}"),
        (len(wide) == len(PANEL_COUNTRIES),
         f"wide file has {len(wide)} rows, expected {len(PANEL_COUNTRIES)}"),
        (int(norm.isna().sum().sum()) == 0,
         f"{int(norm.isna().sum().sum())} null cells in the normalised file"),
        (int(raw.isna().sum().sum()) == 0,
         f"{int(raw.isna().sum().sum())} null cells in the raw file"),
    ]
    value_cols = [SHORT_NAMES[v] for v in ALL_VARS] + \
                 ["L1_score", "L2_score", "L3_score", "AWPRI_score"]
    lo, hi = norm[value_cols].min().min(), norm[value_cols].max().max()
    checks.append((lo >= 0 and hi <= 1,
                   f"normalised values run {lo:.4f} to {hi:.4f}, outside [0,1]"))

    failed = [msg for ok, msg in checks if not ok]
    if failed:
        raise AssemblyError("; ".join(failed))
    log(f"\n  validated: {len(norm)} rows, {len(PANEL_COUNTRIES)} countries, "
        f"{len(PANEL_YEARS)} years, no nulls, all values in [0,1]")


def print_rankings(norm):
    """AWPRI ranking at the ends and the middle of the window."""
    for year in [PANEL_YEARS[0], PANEL_YEARS[len(PANEL_YEARS) // 2],
                 PANEL_YEARS[-1]]:
        sub = norm[norm["year"] == year].sort_values("AWPRI_score",
                                                     ascending=False)
        log(f"\n  {year}, highest risk first:")
        for i, r in enumerate(sub.itertuples(), 1):
            log(f"    {i:2d}. {r.country_name:16s} {r.AWPRI_score:.4f}   "
                f"L1 {r.L1_score:.3f}  L2 {r.L2_score:.3f}  L3 {r.L3_score:.3f}")


def report_movement(norm):
    """How much each country moved, and how much of the panel's variance is
    between countries and how much is within countries.

    The published paper read year-on-year movement in the index as policy
    trajectory. Under within-year normalisation a country only moves if it moves
    relative to the others, so the between/within split says how much there is to
    read at all: if almost all the variance is between countries, the index is
    close to a fixed ranking with noise on top, and claims about trajectory rest
    on the remainder.
    """
    log("\n  variance decomposition of AWPRI:")
    grand = norm["AWPRI_score"].mean()
    country_means = norm.groupby("country_iso2")["AWPRI_score"].mean()
    between = ((country_means - grand) ** 2).sum() * len(PANEL_YEARS)
    within = ((norm["AWPRI_score"]
               - norm["country_iso2"].map(country_means)) ** 2).sum()
    total = between + within
    log(f"    between countries {between / total:6.1%}   "
        f"within countries {within / total:6.1%}")

    first, last = PANEL_YEARS[0], PANEL_YEARS[-1]
    a = norm[norm["year"] == first].set_index("country_iso2")["AWPRI_score"]
    b = norm[norm["year"] == last].set_index("country_iso2")["AWPRI_score"]
    delta = (b - a).sort_values()
    log(f"\n  change {first} to {last}, largest fall first:")
    for iso2, d in delta.items():
        log(f"    {NAMES[iso2]:16s} {a[iso2]:.4f} -> {b[iso2]:.4f}  {d:+.4f}")


def main():
    log("=" * 70)
    log(f"PANEL ASSEMBLY — {datetime.now().isoformat()}")
    log(f"Countries: {len(PANEL_COUNTRIES)} "
        f"(dropped {', '.join(DROP_COUNTRIES) or 'none'}) | "
        f"Years: {PANEL_YEARS[0]}-{PANEL_YEARS[-1]} | "
        f"Obs: {len(PANEL_COUNTRIES) * len(PANEL_YEARS)} | "
        f"Variables: {len(ALL_VARS)} "
        f"({len(LAYER1_VARS)}/{len(LAYER2_VARS)}/{len(LAYER3_VARS)})")
    log("=" * 70)

    log("\n--- merge ---")
    df = load_and_merge()

    log("\n--- raw ---")
    raw = build_raw(df)

    log("\n--- normalise and score ---")
    norm = compute_scores(normalize_panel(raw))
    wide = build_wide(norm)

    validate(raw, norm, wide)

    raw.to_csv(RAW_OUT, index=False)
    norm.to_csv(NORM_OUT, index=False)
    wide.to_csv(WIDE_OUT, index=False)
    log(f"\n  wrote {RAW_OUT}  {raw.shape}")
    log(f"  wrote {NORM_OUT}  {norm.shape}")
    log(f"  wrote {WIDE_OUT}  {wide.shape}")

    log("\n--- layer scores ---")
    for label in ["L1_score", "L2_score", "L3_score", "AWPRI_score"]:
        s = norm[label]
        log(f"  {label:12s} mean {s.mean():.4f}  sd {s.std():.4f}  "
            f"range {s.min():.4f} to {s.max():.4f}")

    log("\n--- rankings ---")
    print_rankings(norm)

    log("\n--- movement ---")
    report_movement(norm)

    with open(LOG_PATH, "a") as fh:
        fh.write("\n".join(coverage_lines) + "\n")


if __name__ == "__main__":
    try:
        main()
    except AssemblyError as exc:
        logger.error("ASSEMBLY ABORTED: %s", exc)
        sys.exit(1)
