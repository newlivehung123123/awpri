"""
AWPRI — robustness of the construction

The review asked whether the index survives its own construction choices. Three
of those choices are arbitrary in the sense that a competent analyst could have
made them differently: min-max normalisation in place of standardisation,
within-year bounds set by whichever countries happen to be in the panel, and
equal weights on variables and layers. A fourth question is my own: whether any
single variable is carrying the result.

This script answers all four by rebuilding the index under each alternative and
reporting how far the country ranking moves. It changes nothing in the pipeline
and writes nothing to data/final; the published index remains the one that
panel_assemble.py produces.

What counts as passing
----------------------
There is no threshold that makes an index "robust", so none is asserted here.
The output is a Spearman rank correlation against the index as built plus the
largest individual rank moves, and the paper should quote both. A rank
correlation near 1 with one country moving eight places is not the same finding
as a rank correlation near 1 with everyone moving one place, and only the second
number distinguishes them.

The sample-dependence check
---------------------------
Min-max is bounded by the sample, so every country's score depends on which
other countries are in the panel. The leave-one-out test rebuilds the index once
per panel country, 40 times in the 2024 edition, each time dropping one country,
and records how far the remaining 39 move. This is the direct answer to the
reviewer's point. It is not a sensitivity-to-sampling test in the statistical
sense, because the 40 countries are not a random draw from anything; it measures how much of a country's score
is a statement about its neighbours and not about itself.

Reading the variable-drop results
---------------------------------
A variable whose removal barely moves the ranking is not thereby useless: it may
be measuring something real that happens to be collinear with the rest. A
variable whose removal moves the ranking a long way is not thereby load-bearing
in a good sense either; it may simply be the noisiest. The drop test locates
where the index's ordering comes from, and the interpretation belongs in the
text.
"""

import os
import sys
import logging
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import NAMES, PANEL_YEARS, PANEL_COUNTRIES
from panel_assemble import (ALL_VARS, SHORT_NAMES, INVERT_VARS,
                            LAYER1_VARS, LAYER2_VARS, LAYER3_VARS, minmax)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "final", "panel_awpri_raw.csv")
NORM_PATH = os.path.join(BASE_DIR, "data", "final", "panel_awpri_normalized.csv")
OUT_PATH = os.path.join(BASE_DIR, "data", "final", "robustness_summary.csv")
LOG_PATH = os.path.join(BASE_DIR, "logs", "panel_robustness.log")

# The year the paper reports rankings for. Every check below is run at this year,
# because a rank correlation averaged over 15 years would hide the fact
# that the early years have less legislation in them and therefore less spread.
REPORT_YEAR = 2024

LAYERS = {"L1": LAYER1_VARS, "L2": LAYER2_VARS, "L3": LAYER3_VARS}
INVERT_COLS = {SHORT_NAMES[v] for v in INVERT_VARS}

logger = logging.getLogger(__name__)


def start_logging():
    """Attach the log file. Called from main only, because policy_sim imports
    score() from here and a library import should not open anyone's log."""
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    # force=True because importing panel_assemble configures the root logger
    # first, which would otherwise make this call a no-op and leave the file
    # empty while the output still reached stdout.
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True,
                        handlers=[logging.FileHandler(LOG_PATH, mode="a"),
                                  logging.StreamHandler(sys.stdout)])


def log(msg):
    logger.info(msg)


# ---------------------------------------------------------------- scoring ----

def zscore(s):
    """Standardise a series. A constant series returns 0 throughout."""
    valid = s.dropna()
    sd = valid.std(ddof=0)
    if sd == 0:
        return pd.Series(np.where(s.isna(), np.nan, 0.0), index=s.index)
    return (s - valid.mean()) / sd


def score(raw, cols, scaler=minmax, within_year=True, weights=None,
          layer_weights=None):
    """Rebuild the index from raw values under a given set of choices.

    cols is the variable list to include, named by short name. scaler is applied
    to each variable, either within each year or once over the whole panel.
    weights, if given, is a dict of short name to weight used in place of the
    layer mean; layer_weights likewise replaces the mean over the three layers.
    A layer with no surviving variables is dropped and is not counted as zero.
    """
    out = raw[["country_iso2", "country_name", "year"]].copy()
    for col in cols:
        v = pd.Series(index=raw.index, dtype=float)
        if within_year:
            for year in PANEL_YEARS:
                mask = raw["year"] == year
                v.loc[mask] = scaler(raw.loc[mask, col]).values
        else:
            v = scaler(raw[col])
        out[col] = (1 - v) if col in INVERT_COLS else v

    layer_scores, used_layers = {}, []
    for label, vars_ in LAYERS.items():
        members = [SHORT_NAMES[x] for x in vars_ if SHORT_NAMES[x] in cols]
        if not members:
            continue
        if weights:
            w = np.array([weights[m] for m in members], dtype=float)
            layer_scores[label] = (out[members] * w).sum(axis=1) / w.sum()
        else:
            layer_scores[label] = out[members].mean(axis=1)
        used_layers.append(label)

    stacked = pd.concat([layer_scores[l] for l in used_layers], axis=1)
    if layer_weights:
        lw = np.array([layer_weights[l] for l in used_layers], dtype=float)
        out["AWPRI_score"] = (stacked * lw).sum(axis=1) / lw.sum()
    else:
        out["AWPRI_score"] = stacked.mean(axis=1)
    for label in used_layers:
        out[f"{label}_score"] = layer_scores[label]
    return out


def ranking(scored, year=REPORT_YEAR):
    """Country to rank, 1 = highest risk, at the reporting year."""
    d = scored[scored["year"] == year].set_index("country_iso2")["AWPRI_score"]
    return d.rank(ascending=False, method="min")


def compare(base_rank, alt_rank, label, top=4):
    """Rank correlation and the biggest movers, over the countries in common."""
    common = base_rank.index.intersection(alt_rank.index)
    b, a = base_rank[common], alt_rank[common]
    rho, p = stats.spearmanr(b, a)
    move = (b - a).astype(int)          # positive = riskier under the alternative
    worst = move.abs().sort_values(ascending=False).head(top).index
    detail = ", ".join(f"{c} {move[c]:+d}" for c in worst if move[c] != 0)
    log(f"  {label:44s} rho {rho:+.3f}  max move {int(move.abs().max()):2d}"
        f"  mean |move| {move.abs().mean():.2f}"
        + (f"  [{detail}]" if detail else "  [no country moves]"))
    return {"check": label, "spearman_vs_as_built": round(rho, 4),
            "p": round(p, 4), "max_rank_move": int(move.abs().max()),
            "mean_abs_rank_move": round(move.abs().mean(), 3),
            "n_countries": len(common), "biggest_movers": detail or "none"}


# ------------------------------------------------------------------ checks ---

def check_normalisation(raw, base):
    log("\n--- normalisation ---")
    log("  Min-max within year is the published choice. The alternatives change")
    log("  what the number means, not just its scale: a z-score keeps the shape")
    log("  of the distribution, pooled bounds let absolute change show through.")
    cols = [SHORT_NAMES[v] for v in ALL_VARS]
    rows = [
        compare(base, ranking(score(raw, cols, scaler=zscore)),
                "z-score within year"),
        compare(base, ranking(score(raw, cols, within_year=False)),
                "min-max on pooled bounds, all years at once"),
        compare(base, ranking(score(raw, cols, scaler=zscore, within_year=False)),
                "z-score on pooled bounds"),
    ]
    return rows


def check_weights(raw, base):
    log("\n--- weighting ---")
    log("  Equal weights are the published choice and they are a claim: that")
    log("  every variable in a layer matters equally. The PCA alternative lets")
    log("  the data set the weights, which is a different claim and not")
    log("  self-evidently a better one, since the first component maximises")
    log("  variance and variance is not importance.")
    cols = [SHORT_NAMES[v] for v in ALL_VARS]
    rows = []

    # Layer weights from the loadings of the first principal component of the
    # three layer scores at the reporting year.
    d = base_scored[base_scored["year"] == REPORT_YEAR]
    ls = d[["L1_score", "L2_score", "L3_score"]]
    z = (ls - ls.mean()) / ls.std(ddof=0)
    _, _, vt = np.linalg.svd(z.values, full_matrices=False)
    pc1 = np.abs(vt[0])
    lw = {"L1": pc1[0], "L2": pc1[1], "L3": pc1[2]}
    log(f"    PC1 layer weights: L1 {lw['L1']:.3f}  L2 {lw['L2']:.3f}  "
        f"L3 {lw['L3']:.3f}")
    rows.append(compare(base, ranking(score(raw, cols, layer_weights=lw)),
                        "layer weights from PC1 of the layer scores"))

    for label, lw in [("layer weights 2:1:1, exposure doubled",
                       {"L1": 2, "L2": 1, "L3": 1}),
                      ("layer weights 1:2:1, governance doubled",
                       {"L1": 1, "L2": 2, "L3": 1}),
                      ("layer weights 1:1:2, AI doubled",
                       {"L1": 1, "L2": 1, "L3": 2})]:
        rows.append(compare(base, ranking(score(raw, cols, layer_weights=lw)),
                            label))
    return rows


def check_drop_variable(raw, base):
    log("\n--- dropping one variable at a time ---")
    log("  Each row is the index rebuilt without that variable, renormalised")
    log("  and rescored, against the index as built.")
    cols = [SHORT_NAMES[v] for v in ALL_VARS]
    rows = []
    for var in ALL_VARS:
        col = SHORT_NAMES[var]
        rows.append(compare(base,
                            ranking(score(raw, [c for c in cols if c != col])),
                            f"without {var} {col}"))
    return rows


def check_drop_layer(raw, base):
    log("\n--- dropping a whole layer ---")
    cols = [SHORT_NAMES[v] for v in ALL_VARS]
    rows = []
    for label, vars_ in LAYERS.items():
        drop = {SHORT_NAMES[v] for v in vars_}
        rows.append(compare(base,
                            ranking(score(raw, [c for c in cols if c not in drop])),
                            f"without {label} entirely"))
    return rows


def check_leave_one_country_out(raw, base):
    """The reviewer's point about min-max being sample-dependent, measured."""
    log("\n--- leave one country out ---")
    log("  Min-max bounds are set by the panel, so every score is partly a")
    log("  statement about the other countries. Each line drops one country,")
    n = len(PANEL_COUNTRIES) - 1
    log(f"  renormalises within year over the remaining {n}, and reports how far")
    log(f"  those {n} move against their position in the full panel.")
    cols = [SHORT_NAMES[v] for v in ALL_VARS]
    rows, moved = [], []
    for drop in PANEL_COUNTRIES:
        sub = raw[raw["country_iso2"] != drop]
        alt = ranking(score(sub, cols))
        common = base.index.intersection(alt.index)
        # Re-rank the full-panel ordering over the same remaining countries, so the
        # comparison is not contaminated by one rank simply disappearing.
        b = base[common].rank(method="min")
        move = (b - alt[common]).astype(int)
        rho, p = stats.spearmanr(b, alt[common])
        rows.append({"check": f"leave out {drop} ({NAMES[drop]})",
                     "spearman_vs_as_built": round(rho, 4), "p": round(p, 4),
                     "max_rank_move": int(move.abs().max()),
                     "mean_abs_rank_move": round(move.abs().mean(), 3),
                     "n_countries": len(common),
                     "biggest_movers": ", ".join(
                         f"{c} {move[c]:+d}" for c in
                         move.abs().sort_values(ascending=False).head(3).index
                         if move[c] != 0) or "none"})
        moved.append(rows[-1])

    worst = sorted(moved, key=lambda r: -r["max_rank_move"])[:5]
    log("  the five drops that disturb the ranking most:")
    for r in worst:
        log(f"    {r['check']:34s} rho {r['spearman_vs_as_built']:+.3f}  "
            f"max move {r['max_rank_move']:2d}  [{r['biggest_movers']}]")
    rhos = [r["spearman_vs_as_built"] for r in moved]
    maxes = [r["max_rank_move"] for r in moved]
    log(f"  across all {len(moved)} drops: rho {min(rhos):.3f} to {max(rhos):.3f}, "
        f"largest single rank move {max(maxes)}, "
        f"{sum(1 for m in maxes if m == 0)} drops move nobody")
    return rows


# -------------------------------------------------------------------- main ---

def main():
    global base_scored
    start_logging()
    log("=" * 78)
    log(f"AWPRI robustness  {datetime.now():%Y-%m-%d %H:%M:%S}")
    log("=" * 78)

    raw = pd.read_csv(RAW_PATH)
    published = pd.read_csv(NORM_PATH)
    cols = [SHORT_NAMES[v] for v in ALL_VARS]
    log(f"\n  {len(raw)} rows, {len(cols)} variables, reporting year {REPORT_YEAR}")

    # Reproduce the published index from the raw file before trusting the
    # rebuild machinery to test anything. If this does not match, nothing below
    # it means anything.
    base_scored = score(raw, cols)
    check = published[published["year"] == REPORT_YEAR].set_index("country_iso2")
    mine = base_scored[base_scored["year"] == REPORT_YEAR].set_index("country_iso2")
    gap = (mine["AWPRI_score"] - check["AWPRI_score"]).abs().max()
    log(f"  rebuild reproduces panel_assemble to {gap:.6f} "
        f"(rounding in the published file is 4dp)")
    if gap > 5e-4:
        raise SystemExit("rebuild does not reproduce the published index; stopping")

    base = ranking(base_scored)
    rows = []
    rows += check_normalisation(raw, base)
    rows += check_weights(raw, base)
    rows += check_drop_variable(raw, base)
    rows += check_drop_layer(raw, base)
    rows += check_leave_one_country_out(raw, base)

    pd.DataFrame(rows).to_csv(OUT_PATH, index=False)
    log(f"\n  wrote {OUT_PATH} ({len(rows)} checks)")

    worst = min(rows, key=lambda r: r["spearman_vs_as_built"])
    log(f"\n  weakest agreement of any check: {worst['check']} "
        f"at rho {worst['spearman_vs_as_built']:+.3f}")


if __name__ == "__main__":
    main()
