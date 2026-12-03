"""
AWPRI — external validation

Tests the index against an instrument that was not used to build it: the World
Animal Protection Animal Protection Index, 2020 edition, collected by
src/collect_wap.py from api.worldanimalprotection.org.

Nothing in the WAP index enters the AWPRI pipeline. That is deliberate and it is
the whole point: an index validated against its own inputs has been checked for
arithmetic, not for whether it measures anything. The published version of this
paper had no external validation at all, and the one variable that looked like
external corroboration, VAR_08 public concern, was a hand-assigned constant
correlated with GDP.

Direction
---------
WAP grades run A (best protection) to G (worst), mapped here A=7 to G=1, so a
HIGH numeric grade means GOOD protection. AWPRI is a risk index, so a HIGH score
means BAD. A valid risk index therefore correlates NEGATIVELY with the WAP
grade. Every correlation below is reported in that convention and the expected
sign is stated in the output, because getting a sign backwards is what produced
the defect this rebuild exists to fix.

Two grades are used. The overall grade covers all animal use including wildlife,
companion animals and research animals. The farm-animal grade is the one AWPRI
should track, since all six Layer 1 variables and the livestock machinery
variable are about farmed animals.

Control
-------
Real GDP per capita, FAOSTAT MK item 22008 element 6185, 2015 prices, logged.
Income predicts both animal protection law and research capacity, so a raw
correlation between a research-based indicator and a protection grade may be
income and nothing else. The partial correlations hold it constant.

Timing
------
The WAP edition is 2020, so the index is read at 2020. This is a concurrent
validation and not a predictive one, and the paper should say so.

What this cannot do
-------------------
n is 40 for the current panel and 25 for the as-submitted index. A partial
correlation on 40 points has wide confidence intervals and no
power to detect interactions. Results that are null here are not evidence of
absence, and a single significant result at p just under .05 should be read as
suggestive. The honest summary is a table with all the coefficients in it, which
is what this script prints.
"""

import os
import sys
import logging
from datetime import datetime
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import (NAMES, FAO_CODES, PANEL_YEARS, PANEL_COUNTRIES,
                          DROP_COUNTRIES)
import faostat_bulk as fb

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL_DIR = os.path.join(BASE_DIR, "data", "final")
PUBLISHED_DIR = os.path.join(BASE_DIR, "data", "published_v1")
WAP_PATH = os.path.join(BASE_DIR, "data", "raw", "wap_api_2020.csv")
OUT_PATH = os.path.join(FINAL_DIR, "external_validation.csv")
LOG_PATH = os.path.join(BASE_DIR, "logs", "external_validation.txt")
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)
lines = []

WAP_YEAR = 2020
GDP_ITEM = 22008
GDP_ELEMENT = 6185      # Value US$ per capita, 2015 prices


def log(msg=""):
    logger.info(msg)
    lines.append(str(msg))


class ValidationError(RuntimeError):
    """An input this script needs is missing or not what it claims to be."""


def spearman(x, y):
    """Spearman rho and its p-value, on complete pairs."""
    ok = x.notna() & y.notna()
    r = stats.spearmanr(x[ok], y[ok])
    return r.statistic, r.pvalue, int(ok.sum())


def partial_spearman(x, y, z):
    """Spearman rho between x and y with z held constant.

    Rank all three, regress x and y on ranked z by least squares, and correlate
    the residuals. The p-value is a t test on n - 3 degrees of freedom, which is
    the standard first-order partial correlation test. With n = 40 that leaves
    37, so the critical |rho| at .05 is about 0.32: anything smaller is not
    separable from zero here however suggestive it looks.
    """
    ok = x.notna() & y.notna() & z.notna()
    n = int(ok.sum())
    if n < 5:
        return np.nan, np.nan, n
    rx, ry, rz = (stats.rankdata(v[ok]) for v in (x, y, z))
    Z = np.column_stack([np.ones(n), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    r = np.corrcoef(ex, ey)[0, 1]
    if abs(r) >= 1:
        return r, 0.0, n
    t = r * np.sqrt((n - 3) / (1 - r ** 2))
    p = 2 * stats.t.sf(abs(t), n - 3)
    return r, p, n


def stars(p):
    if pd.isna(p):
        return "   "
    return "***" if p < .001 else "** " if p < .01 else "*  " if p < .05 else "   "


def load_wap():
    """WAP 2020 grades, numeric, higher = better protection."""
    if not os.path.exists(WAP_PATH):
        raise ValidationError(
            f"{WAP_PATH} is not there. Run src/collect_wap.py first."
        )
    w = pd.read_csv(WAP_PATH).set_index("country_iso2")
    for col in ["overall_numeric", "farm_numeric"]:
        if w[col].isna().any():
            raise ValidationError(f"{col} has missing grades: "
                                  f"{w.index[w[col].isna()].tolist()}")
    absent = [c for c in PANEL_COUNTRIES if c not in w.index]
    if absent:
        raise ValidationError(f"WAP has no grade for {absent}")
    log(f"  WAP 2020: {len(w)} countries, "
        f"overall {w.overall_grade.min()}-{w.overall_grade.max()}, "
        f"farm {w.farm_grade.min()}-{w.farm_grade.max()}")
    return w.loc[PANEL_COUNTRIES]


def load_gdp():
    """Real GDP per capita at WAP_YEAR, logged."""
    s = fb.series("macro", [GDP_ITEM], GDP_ELEMENT, [WAP_YEAR],
                  "GDP per capita", unit="USD")
    g = pd.Series({c: s.get((c, WAP_YEAR)) for c in PANEL_COUNTRIES})
    if g.isna().any():
        raise ValidationError(f"no {WAP_YEAR} GDP per capita for "
                              f"{g.index[g.isna()].tolist()}")
    log(f"  GDP per capita {WAP_YEAR}: "
        f"{g.min():,.0f} to {g.max():,.0f} USD (2015 prices)")
    return np.log(g)


def load_index(path, label, allow_absent=False):
    """One index file, sliced to WAP_YEAR and the panel countries.

    The as-submitted index has fewer countries than the current panel, so it is
    loaded with allow_absent=True. Its missing countries become empty rows and
    every correlation on it is computed on the countries it has, with that n
    written to the output.
    """
    if not os.path.exists(path):
        raise ValidationError(f"{label} not found at {path}")
    df = pd.read_csv(path)
    year = df[df["year"] == WAP_YEAR].set_index("country_iso2")
    absent = [c for c in PANEL_COUNTRIES if c not in year.index]
    if absent and not allow_absent:
        raise ValidationError(f"{label} has no {WAP_YEAR} row for {absent}")
    log(f"  {label}: {df.shape[0]} rows, {df.country_iso2.nunique()} countries, "
        f"{df.year.min()}-{df.year.max()}")
    if absent:
        log(f"    no {WAP_YEAR} row for {len(absent)} panel countries "
            f"({', '.join(absent)}), so it is compared on the other "
            f"{len(PANEL_COUNTRIES) - len(absent)}")
    return year.reindex(PANEL_COUNTRIES)


def validate_columns(idx, cols, wap, lgdp, source):
    """Every column of one index against both WAP grades, raw and partial."""
    rows = []
    for col in cols:
        if col not in idx.columns:
            continue
        x = idx[col].astype(float)
        for grade in ["overall_numeric", "farm_numeric"]:
            y = wap[grade].astype(float)
            r_raw, p_raw, n = spearman(x, y)
            r_par, p_par, _ = partial_spearman(x, y, lgdp)
            rows.append({
                "source": source, "measure": col, "wap_grade": grade, "n": n,
                "rho_raw": round(r_raw, 4), "p_raw": round(p_raw, 4),
                "rho_partial_net_of_lgdp": round(r_par, 4),
                "p_partial": round(p_par, 4),
            })
    return rows


def report(rows, title):
    """Print one block of results with the expected sign spelled out."""
    log(f"\n{title}")
    log("  a valid risk measure should be NEGATIVE against both grades")
    log(f"  {'measure':34s} {'vs overall':>22s}   {'vs farm animals':>22s}")
    log(f"  {'':34s} {'raw':>10s} {'net GDP':>11s}   "
        f"{'raw':>10s} {'net GDP':>11s}")
    df = pd.DataFrame(rows)
    for measure in df["measure"].unique():
        sub = df[df["measure"] == measure].set_index("wap_grade")
        cells = []
        for grade in ["overall_numeric", "farm_numeric"]:
            r = sub.loc[grade]
            cells.append(f"{r.rho_raw:+.3f}{stars(r.p_raw)[0].strip() or ' '}")
            cells.append(f"{r.rho_partial_net_of_lgdp:+.3f}"
                         f"{stars(r.p_partial).strip():<3s}")
        log(f"  {measure:34s} {cells[0]:>10s} {cells[1]:>11s}   "
            f"{cells[2]:>10s} {cells[3]:>11s}")


def validate_trajectory(idx, wap):
    """Does AWPRI movement agree with WAP's own verdict on direction?

    WAP publishes a sentence per country saying whether its score improved,
    stayed the same, or worsened since the 2014 edition. It is coarse and it is
    three categories, but it is an external statement about direction, which is
    exactly what Layer 2 claims to measure and what the reviewer said Layer 2
    does not measure. If AWPRI tracked policy trajectory, countries WAP calls
    worsened should show the larger rises.

    Reported with a Kruskal-Wallis test across the three groups. With 40
    countries split 4 improved, 23 the same and 13 worsened this has little
    power, and the improved group has four members, so the test is shown for
    completeness and the group means carry the interpretation.
    """
    log("\n\nTRAJECTORY: AWPRI change 2014-2020 against WAP's own direction")
    first, last = 2014, WAP_YEAR
    a = idx[0][idx[0]["year"] == first].set_index("country_iso2")["AWPRI_score"]
    b = idx[0][idx[0]["year"] == last].set_index("country_iso2")["AWPRI_score"]
    delta = (b - a).loc[PANEL_COUNTRIES]

    verdict = wap["change_since_2014"].str.extract(
        r"has (improved|stayed the same|worsened)")[0]
    groups = {g: delta[verdict[verdict == g].index] for g in verdict.unique()
              if pd.notna(g)}

    log("  a valid trajectory measure should rank worsened above stayed above "
        "improved")
    for g in ["worsened", "stayed the same", "improved"]:
        if g in groups and len(groups[g]):
            v = groups[g]
            log(f"    WAP says {g:16s} n={len(v):2d}  "
                f"mean dAWPRI {v.mean():+.4f}  median {v.median():+.4f}")
    usable = [v for v in groups.values() if len(v) > 1]
    if len(usable) > 1:
        h = stats.kruskal(*usable)
        log(f"    Kruskal-Wallis across groups with n>1: "
            f"H={h.statistic:.3f}, p={h.pvalue:.4f}")


def main():
    log("=" * 78)
    log(f"AWPRI EXTERNAL VALIDATION — {datetime.now().isoformat()}")
    log(f"Instrument: World Animal Protection API 2020 | "
        f"read at {WAP_YEAR} | n = {len(PANEL_COUNTRIES)} "
        f"(dropped {', '.join(DROP_COUNTRIES) or 'none'})")
    log("=" * 78)

    log("\n--- inputs ---")
    wap = load_wap()
    lgdp = load_gdp()
    rebuilt = load_index(os.path.join(FINAL_DIR, "panel_awpri_normalized.csv"),
                         "rebuilt index")
    published = None
    pub_path = os.path.join(PUBLISHED_DIR, "panel_awpri_normalized.csv")
    if os.path.exists(pub_path):
        published = load_index(pub_path, "as-submitted index",
                               allow_absent=True)
    else:
        log(f"  as-submitted index not archived at {pub_path}; "
            f"the before-and-after comparison is skipped")

    scores = ["AWPRI_score", "L1_score", "L2_score", "L3_score"]
    variables = [c for c in rebuilt.columns
                 if c not in scores + ["country_name", "year"]]

    rows = validate_columns(rebuilt, scores, wap, lgdp, "rebuilt")
    report(rows, "INDEX AND LAYERS — rebuilt")

    var_rows = validate_columns(rebuilt, variables, wap, lgdp, "rebuilt")
    report(var_rows, "INDIVIDUAL VARIABLES — rebuilt")

    all_rows = rows + var_rows
    if published is not None:
        pub_rows = validate_columns(published, scores, wap, lgdp, "as-submitted")
        report(pub_rows, "INDEX AND LAYERS — as submitted to JAAWS")
        all_rows += pub_rows

        pub_vars = [c for c in published.columns
                    if c not in scores + ["country_name", "year"]]
        pub_var_rows = validate_columns(published, pub_vars, wap, lgdp,
                                        "as-submitted")
        report(pub_var_rows, "INDIVIDUAL VARIABLES — as submitted to JAAWS")
        all_rows += pub_var_rows

    validate_trajectory(
        (pd.read_csv(os.path.join(FINAL_DIR, "panel_awpri_normalized.csv")),),
        wap)

    out = pd.DataFrame(all_rows)
    out.to_csv(OUT_PATH, index=False)
    log(f"\n\nWrote {OUT_PATH}  {out.shape}")
    n_val = int(out["n"].max())
    t_crit = stats.t.ppf(0.975, n_val - 3)
    r_crit = t_crit / np.sqrt(t_crit ** 2 + n_val - 3)
    log("Significance: * p<.05, ** p<.01, *** p<.001. "
        f"With n={n_val} the critical partial |rho| at .05 is about {r_crit:.2f}.")

    with open(LOG_PATH, "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (ValidationError, fb.BulkUnavailable) as exc:
        logger.error("VALIDATION ABORTED: %s", exc)
        sys.exit(1)
