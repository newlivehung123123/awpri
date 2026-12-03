"""
AWPRI — event study replacing the published difference-in-differences

Why the published design was withdrawn
--------------------------------------
The manuscript reports a DiD with treatment "high AI governance risk by the 2019
Oxford Insights classification", onset 2017, N = 475. It has three defects and
any one of them is fatal.

First, the treatment sits inside the outcome. The manuscript's own note says so:
ai_governance_risk was one of the five variables making up Layer 3. Splitting
countries on a variable that is one fifth of L3, and one fifteenth of AWPRI, and
then estimating the effect of that split on L3 and on AWPRI, estimates the
split. This is what produced beta = 0.200 with a standard error of 0.000 and t =
2515.9. A t statistic of two and a half thousand is not a strong result, it is an
identity, and the composite estimate of 0.080 is contaminated in the same way to
a smaller degree.

Second, group membership is fixed by information from after treatment begins.
Onset is dated 2017 and the groups come from a 2019 assessment, so a country's
treatment status was determined partly by what happened to it in 2017 and 2018.

Third, the treatment is not an event. Being classified as high risk on a
readiness index is a standing characteristic, not something that happened in
2017. Nothing distinguishes 2017 from 2016 or 2018 for those 14 countries
as a group, so there is no date for a before and an after to sit either side of.

The variable that defined the treatment is one of the three withdrawn in the
rebuild, so the design cannot be reproduced even if one wanted to.

What replaces it
----------------
A treatment has to be external to the index, dated, and binding on a defined set
of countries. Within an animal welfare panel the natural candidates are the EU
instruments that bind member states on a fixed date. The panel window rules out
most of them: it starts in 2010 because FAOSTAT re-estimated food balance sheets
only back to that year, and the laying-hen and sow-housing deadlines fall in 2012
and 2013, leaving two and three pre-treatment years. Parallel trends cannot be
assessed on three points.

Regulation (EU) 2017/625 on official controls, in application from 14 December
2019, is the one instrument that leaves a usable pre-period: nine years before,
six after. It is also the instrument closest to what the review asked about,
since it governs how member states inspect and enforce, animal welfare included.

The estimate is a two-way fixed effects event study with country and year
effects, event-time indicators from k = -9 to k = +5, k = -1 omitted as the
reference, and standard errors clustered by country. The pre-treatment
coefficients are reported individually and are not collapsed into a single
pre-trend interaction, because a single interaction can be flat while the
individual leads are not.

What this cannot establish
--------------------------
The post-period is 2019 to 2024, so three of its six years are the pandemic,
which hit food systems, research output and enforcement capacity differently in
Europe than elsewhere. Anything estimated here is the effect of the regulation
and the pandemic together and cannot be separated into the two. There are 40
clusters and 11 of them treated, which is few enough that cluster-robust
standard errors are anti-conservative. Treatment is not randomly assigned: EU membership is
correlated with income, governance and everything else in the index.

The honest summary is that this is a descriptive event study reported with its
assumptions on display, and the paper should call it that. The phrase
"quasi-experimental evidence" should not appear.

Contamination guard
-------------------
Outcomes are purged of the variables the treatment could mechanically move. An
EU regulation is recorded in FAOLEX, so it moves VAR_03 and VAR_06 directly.
VAR_19, the legal standing of animals, records statutes and constitutions and
not practice. All three are removed from every outcome below and the removal is
asserted in code and is not left to the reader.
"""

import os
import sys
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import NAMES, PANEL_YEARS, PANEL_COUNTRIES
from panel_assemble import (SHORT_NAMES, LAYER1_VARS, LAYER2_VARS, LAYER3_VARS)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NORM_PATH = os.path.join(BASE_DIR, "data", "final", "panel_awpri_normalized.csv")
OUT_PATH = os.path.join(BASE_DIR, "data", "final", "event_study.csv")
LOG_PATH = os.path.join(BASE_DIR, "logs", "panel_did.log")
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

# Regulation (EU) 2017/625 on official controls, in application 14 December 2019.
# Dated to 2019 because it binds from December of that year; dating it to 2020
# instead moves one country-year between the pre and post windows and is run as
# a robustness check below.
EVENT_YEAR = 2019
EVENT_LABEL = "Regulation (EU) 2017/625 on official controls, in application 2019"

# EU member states in the panel throughout the window.
EU_MEMBERS = ["AT", "DE", "DK", "ES", "FR", "IT", "NL", "PL", "RO", "SE"]
# The United Kingdom was a member when the regulation entered application and
# retained it as assimilated law after exit, so it is treated by default. The
# design is also run without it, since its status changes inside the post-period.
EU_LEAVER = "GB"

# The two variables an EU instrument moves by construction, because FAOLEX
# records it and the count is the variable, and the legal standing of animals,
# which changes only when a statute or constitution changes and so records law
# and not practice. Removed from every outcome.
CONTAMINATED = [SHORT_NAMES["VAR_03"], SHORT_NAMES["VAR_06"],
                SHORT_NAMES["VAR_19"]]

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True,
                    handlers=[logging.FileHandler(LOG_PATH, mode="a"),
                              logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)


def log(msg):
    logger.info(msg)


def stars(p):
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""


def build_outcomes(norm):
    """Layer scores and a composite, all with the legislation pair removed.

    Layer 2 loses three of its seven variables (VAR_03, VAR_06 and VAR_19)
    and is the mean of the remaining four. The composite is the mean of the three layers so recomputed, which is
    not the published AWPRI and is not called AWPRI anywhere below.
    """
    l1 = [SHORT_NAMES[v] for v in LAYER1_VARS]
    l2 = [SHORT_NAMES[v] for v in LAYER2_VARS if SHORT_NAMES[v] not in CONTAMINATED]
    l3 = [SHORT_NAMES[v] for v in LAYER3_VARS]
    assert not (set(l1) | set(l2) | set(l3)) & set(CONTAMINATED), \
        "a contaminated variable survived into an outcome"
    expect = len(LAYER2_VARS) - len(CONTAMINATED)
    assert len(l2) == expect, \
        f"expected {expect} surviving Layer 2 variables, got {l2}"

    d = norm[["country_iso2", "year"]].copy()
    d["exposure"] = norm[l1].mean(axis=1)
    d["governance_ex_legislation"] = norm[l2].mean(axis=1)
    d["ai_amplification"] = norm[l3].mean(axis=1)
    d["composite_ex_legislation"] = d[["exposure", "governance_ex_legislation",
                                       "ai_amplification"]].mean(axis=1)
    return d


def event_study(d, outcome, treated, event_year, label):
    """Two-way fixed effects with event-time indicators, k = -1 omitted."""
    df = d.copy()
    df["treated"] = df["country_iso2"].isin(treated).astype(int)
    df["k"] = df["year"] - event_year

    ks = sorted(k for k in df["k"].unique() if k != -1)
    X = pd.get_dummies(df["country_iso2"], prefix="c", drop_first=True,
                       dtype=float)
    X = X.join(pd.get_dummies(df["year"], prefix="y", drop_first=True,
                              dtype=float))
    for k in ks:
        X[f"k{k:+d}"] = df["treated"] * (df["k"] == k).astype(float)
    X = sm.add_constant(X)

    fit = sm.OLS(df[outcome].values, X.values).fit(
        cov_type="cluster", cov_kwds={"groups": df["country_iso2"].values})
    names = list(X.columns)
    rows = []
    for k in ks:
        i = names.index(f"k{k:+d}")
        rows.append({"design": label, "outcome": outcome, "event_time": k,
                     "year": event_year + k,
                     "coef": fit.params[i], "se": fit.bse[i],
                     "p": fit.pvalues[i],
                     "ci_low": fit.conf_int()[i][0],
                     "ci_high": fit.conf_int()[i][1],
                     "period": "pre" if k < 0 else "post"})
    rows.append({"design": label, "outcome": outcome, "event_time": -1,
                 "year": event_year - 1, "coef": 0.0, "se": np.nan, "p": np.nan,
                 "ci_low": np.nan, "ci_high": np.nan, "period": "reference"})

    # Joint test that every pre-treatment lead is zero. This is the parallel
    # trends assumption stated as a hypothesis; failing to reject it is not the
    # same as it being true, and with nine leads and 40 clusters the test has
    # little power.
    leads = [f"k{k:+d}" for k in ks if k < 0]
    R = np.zeros((len(leads), len(names)))
    for r, nm in enumerate(leads):
        R[r, names.index(nm)] = 1
    joint = fit.f_test(R)
    return pd.DataFrame(rows).sort_values("event_time"), fit, joint


def report(tab, fit, joint, outcome):
    log(f"\n  outcome: {outcome}    n = {int(fit.nobs)}    "
        f"clusters = {len(fit.cov_kwds['groups'].__class__ and set(fit.cov_kwds['groups']))}")
    log(f"  {'k':>4s} {'year':>6s} {'coef':>9s} {'se':>8s} {'95% CI':>20s}")
    for _, r in tab.iterrows():
        if r["period"] == "reference":
            log(f"  {int(r['event_time']):+4d} {int(r['year']):6d} "
                f"{'0 (ref)':>9s}")
            continue
        log(f"  {int(r['event_time']):+4d} {int(r['year']):6d} "
            f"{r['coef']:+9.4f} {r['se']:8.4f} "
            f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]{stars(r['p'])}")
    post = tab[tab["period"] == "post"]
    log(f"  mean post-treatment coefficient {post['coef'].mean():+.4f}")
    log(f"  joint test that all nine leads are zero: F = "
        f"{float(np.squeeze(joint.fvalue)):.3f}, p = {float(joint.pvalue):.4f}")


def main():
    log("=" * 78)
    log(f"AWPRI event study  {datetime.now():%Y-%m-%d %H:%M:%S}")
    log("=" * 78)
    log(f"  {EVENT_LABEL}")
    log(f"  treated: {len(EU_MEMBERS)} member states plus {EU_LEAVER}; "
        f"control: the remaining {len(PANEL_COUNTRIES)-len(EU_MEMBERS)-1}")
    log(f"  outcomes exclude {', '.join(CONTAMINATED)}, which an EU instrument")
    log("  moves by construction through the FAOLEX record")

    norm = pd.read_csv(NORM_PATH)
    d = build_outcomes(norm)
    treated = EU_MEMBERS + [EU_LEAVER]

    all_rows = []
    for outcome in ["composite_ex_legislation", "governance_ex_legislation",
                    "exposure", "ai_amplification"]:
        log("\n" + "-" * 78)
        tab, fit, joint = event_study(d, outcome, treated, EVENT_YEAR,
                                      "2017/625, GB treated")
        report(tab, fit, joint, outcome)
        all_rows.append(tab)

    log("\n" + "=" * 78)
    log("ROBUSTNESS")
    log("=" * 78)
    log("  Two things are judgment calls: whether the United Kingdom counts as")
    log("  treated when it left the Union inside the post-period, and whether")
    log("  the regulation is dated to 2019, when it entered application in")
    log("  December, or to 2020, the first full year.")

    for label, tr, yr in [
            ("2017/625, GB dropped", EU_MEMBERS, EVENT_YEAR),
            ("2017/625, dated 2020", treated, 2020)]:
        sub = d[d["country_iso2"].isin(tr + [c for c in PANEL_COUNTRIES
                                             if c not in treated])]
        tab, fit, joint = event_study(sub, "composite_ex_legislation", tr, yr,
                                      label)
        log(f"\n  {label}")
        post = tab[tab["period"] == "post"]
        pre = tab[tab["period"] == "pre"]
        log(f"    mean post coefficient {post['coef'].mean():+.4f}, "
            f"largest lead |coef| {pre['coef'].abs().max():.4f}, "
            f"joint lead test p = {float(joint.pvalue):.4f}")
        all_rows.append(tab)

    out = pd.concat(all_rows, ignore_index=True)
    out.round(6).to_csv(OUT_PATH, index=False)
    log(f"\n  wrote {OUT_PATH} ({len(out)} coefficients)")
    log("\n  The published DiD table should be removed and not updated. Its")
    log("  treatment variable no longer exists in the panel, and the design was")
    log("  invalid for reasons that have nothing to do with which variables the")
    log("  index contains.")


if __name__ == "__main__":
    main()
