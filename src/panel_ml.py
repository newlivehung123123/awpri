"""
AWPRI — multivariate analysis of the rebuilt panel

40 countries, 2010 to 2024, 17 variables in three layers. This replaces the
version written against the published 15-variable dataset, which named eight
columns that no longer exist and, more seriously, ran two analyses that could
not have told anyone anything.

The tautology this file used to contain
---------------------------------------
AWPRI is the mean of three layer scores, each of which is the mean of its
variables. It is therefore an exact linear function of the 17 normalised
columns, with weights 1/18 on each Layer 1 variable, 1/21 on each Layer 2
variable and 1/12 on each Layer 3 variable. Regressing AWPRI on those 17
columns returns R-squared of 0.9999999 and recovers those weights to three
decimal places; the residual is rounding to four decimals in the stored file.

The published pipeline did exactly that twice: once with a random forest,
reported as feature importance, and once as a within-country fixed-effects OLS,
reported as which variables drive risk change. Neither estimated anything. A
variable looked important in those outputs when it sat in a layer with few
variables in it, because that is where the weight is. The four Layer 3
variables carry 1/12 each and the seven Layer 2 variables carry 1/21 each, so
Layer 3 was always going to come top. That is where the manuscript's claim about
a dominant risk driver comes from, and it is a statement about the weighting
scheme and not about animal welfare.

Both are replaced here by decompositions that say in their names what they are.
A decomposition of an identity is a legitimate and useful thing to report. A
regression on an identity is not.

What is kept
------------
The correlation structure among the 17 variables, the principal components,
and the clustering are all descriptions of how the variables covary. Those are
real findings and none of them depends on AWPRI being predictable.

Clustering is run on the three layer scores and not on the 315-column wide
file. With 40 countries the wide file has nearly eight times as many columns as rows and
every pair of points in it is nearly equidistant, so a k-means solution fitted
there is an artefact of the dimension. The published clustering was run that way.

Projection
----------
The published pipeline fitted an ARIMA per country to 13 annual points and
projected to 2030. A run of 13 points does not identify an ARIMA order, and the
quantity being projected is min-max normalised within year, so it is a position
relative to the other 23 countries and not an absolute level: if every
country improved by the same amount the projected series would be flat. What is
reported here is an ordinary least squares trend with prediction intervals,
labelled as an extrapolation of relative position under the assumption that
nothing changes. It is not a forecast of animal welfare and the paper should not
call it one.

Regions
-------
The published grouping used six ad hoc regions with Australia and New Zealand in
an "Oceania" category of its own, which the review flagged. This uses the World
Bank regional classification, in which Australia and New Zealand fall under East
Asia and Pacific. All seven World Bank regions have at least one country in the
40-country panel. The Middle East, North Africa, Afghanistan and Pakistan region
holds Egypt, Iran and Pakistan, and North America and South Asia each hold
fewer than three countries, which the paper should say.
"""

import os
import sys
import json
import logging
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             davies_bouldin_score)
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import NAMES, PANEL_YEARS, PANEL_COUNTRIES
from panel_meta import REGIONS
from panel_assemble import (ALL_VARS, SHORT_NAMES, LAYER1_VARS, LAYER2_VARS,
                            LAYER3_VARS)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_DIR = os.path.join(BASE_DIR, "data", "ml")
FIG_DIR = os.path.join(ML_DIR, "figures")
NORM_PATH = os.path.join(BASE_DIR, "data", "final", "panel_awpri_normalized.csv")
LOG_PATH = os.path.join(BASE_DIR, "logs", "panel_ml.log")
os.makedirs(ML_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

COLS = [SHORT_NAMES[v] for v in ALL_VARS]
LAYERS = {"L1": LAYER1_VARS, "L2": LAYER2_VARS, "L3": LAYER3_VARS}
LAYER_OF = {SHORT_NAMES[v]: lab for lab, vs in LAYERS.items() for v in vs}
LAYER_TITLE = {"L1": "animal-use exposure", "L2": "governance capacity",
               "L3": "AI amplification"}
REPORT_YEAR = 2024
BASE_YEAR = 2010
PROJECT_TO = 2030

# The weight each variable carries in AWPRI by construction: one third to each
# layer, split equally within it. These are the numbers a regression of AWPRI on
# its own components recovers, which is the reason no such regression is run.
WEIGHTS = {SHORT_NAMES[v]: 1.0 / (3 * len(vs))
           for lab, vs in LAYERS.items() for v in vs}



# force=True because importing panel_assemble configures the root logger first,
# which would otherwise make this call a no-op and leave the log file empty.
logging.basicConfig(level=logging.INFO, format="%(message)s", force=True,
                    handlers=[logging.FileHandler(LOG_PATH, mode="a"),
                              logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)


def log(msg):
    logger.info(msg)


def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def tier_name(rank, k):
    """Name the rank-th of k clusters, highest risk first.

    The names have to make sense at whatever k the diagnostics select. Calling
    the lower of two clusters "higher risk" because it happens to be second,
    which is what a fixed list of superlatives does, is a labelling artefact
    that would then appear on the dashboard.
    """
    if k == 2:
        return ["higher risk", "lower risk"][rank]
    if k == 3:
        return ["higher risk", "middle", "lower risk"][rank]
    fixed = ["highest risk", "high risk", "upper middle", "lower middle",
             "low risk", "lowest risk"]
    if k <= len(fixed):
        return (fixed[:k - 1] + [fixed[-1]])[rank]
    return f"risk tier {rank + 1} of {k}"


# ------------------------------------------------------------------- load ----

def load_panel():
    norm = pd.read_csv(NORM_PATH)
    missing = [c for c in COLS if c not in norm.columns]
    if missing:
        raise SystemExit(
            f"{NORM_PATH} does not contain {missing}. This script is written "
            f"against the rebuilt 12-variable panel; run panel_assemble.py "
            f"first."
        )
    if norm[COLS].isna().any().any():
        raise SystemExit("the normalised panel has null cells; not analysing it")
    log(f"  {len(norm)} rows, {norm['country_iso2'].nunique()} countries, "
        f"{norm['year'].min()} to {norm['year'].max()}, {len(COLS)} variables")

    unplaced = [c for c in norm["country_iso2"].unique() if c not in REGIONS]
    if unplaced:
        raise SystemExit(f"no World Bank region recorded for {unplaced}")
    present = sorted(set(REGIONS[c] for c in norm["country_iso2"].unique()))
    log(f"  World Bank regions represented: {len(present)} of 7 "
        f"({', '.join(present)})")
    return norm


# ------------------------------------------------- 1. correlation structure ---

def run_correlations(norm):
    log("\n" + "=" * 74)
    log("1. CORRELATION STRUCTURE")
    log("=" * 74)
    n = int((norm["year"] == REPORT_YEAR).sum())
    n_pairs = len(COLS) * (len(COLS) - 1) // 2
    log(f"  Spearman, {REPORT_YEAR} cross-section, n={n}. Pairs above |0.6| only: with {n_pairs}")
    log(f"  pairs at n={n} some will clear p<.05 by chance, so the table is read")
    log("  for structure and not for individual significance.")

    d = norm[norm["year"] == REPORT_YEAR]
    corr = d[COLS].corr(method="spearman")
    rows = []
    for i, a in enumerate(COLS):
        for b in COLS[i + 1:]:
            r, p = stats.spearmanr(d[a], d[b])
            rows.append({"var_a": a, "var_b": b, "layer_a": LAYER_OF[a],
                         "layer_b": LAYER_OF[b], "spearman": round(r, 4),
                         "p": round(p, 4), "n": len(d)})
    tab = pd.DataFrame(rows).sort_values("spearman", key=abs, ascending=False)
    for _, r in tab[tab["spearman"].abs() > 0.6].iterrows():
        log(f"    {r['var_a']:30s} {r['var_b']:30s} {r['spearman']:+.3f}"
            f"{stars(r['p']):3s}  ({r['layer_a']}-{r['layer_b']})")

    within = tab[tab["layer_a"] == tab["layer_b"]]["spearman"].abs().mean()
    across = tab[tab["layer_a"] != tab["layer_b"]]["spearman"].abs().mean()
    log(f"\n  mean |rho| within a layer {within:.3f}, across layers {across:.3f}")
    log("  Layers are meant to group variables that belong together, so the")
    log("  first number should exceed the second. It is a weak test and the")
    log("  paper should present it as descriptive.")

    corr.to_csv(os.path.join(ML_DIR, "correlations.csv"))
    tab.to_csv(os.path.join(ML_DIR, "correlation_pairs.csv"), index=False)
    return corr


# ------------------------------------------------------------------- 2. PCA ---

def run_pca(norm):
    log("\n" + "=" * 74)
    log("2. PRINCIPAL COMPONENTS")
    log("=" * 74)

    d = norm[norm["year"] == REPORT_YEAR].reset_index(drop=True)
    scaler = StandardScaler()
    X = scaler.fit_transform(d[COLS].values)
    pca = PCA().fit(X)
    scores = pca.transform(X)

    ev = pca.explained_variance_ratio_
    cum = np.cumsum(ev)
    log(f"  {REPORT_YEAR} cross-section, n={len(d)}, {len(COLS)} standardised "
        f"variables")
    for i in range(min(5, len(ev))):
        log(f"    PC{i+1}: {ev[i]*100:5.1f}%  cumulative {cum[i]*100:5.1f}%")
    k85 = int(np.argmax(cum > 0.85)) + 1
    log(f"    {k85} components carry more than 85% of the variance")
    log(f"  With {len(d)} observations on {len(COLS)} variables these proportions are estimated")
    log("  imprecisely and the paper should not read meaning into a difference")
    log("  of two or three percentage points between components.")

    loadings = pd.DataFrame(pca.components_[:4].T, index=COLS,
                            columns=[f"PC{i+1}" for i in range(4)])
    loadings["layer"] = [LAYER_OF[c] for c in COLS]
    log("\n  PC1 loadings, largest first:")
    for var in loadings["PC1"].abs().sort_values(ascending=False).index:
        log(f"    {var:32s} {loadings.loc[var,'PC1']:+.3f}  "
            f"({LAYER_OF[var]} {LAYER_TITLE[LAYER_OF[var]]})")
    log("  A component is not a construct. PC1 is named in the paper only if")
    log("  the variables loading on it share something stateable.")

    loadings.to_csv(os.path.join(ML_DIR, "pca_loadings.csv"))
    out = d[["country_iso2", "country_name"]].copy()
    for i in range(4):
        out[f"PC{i+1}"] = scores[:, i].round(4)
    out["region"] = out["country_iso2"].map(REGIONS)
    out.to_csv(os.path.join(ML_DIR, f"pca_scores_{REPORT_YEAR}.csv"), index=False)

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(scores[:, 0], scores[:, 1], s=42, c="#333", zorder=3)
    for i, c in enumerate(d["country_iso2"]):
        ax.annotate(c, (scores[i, 0], scores[i, 1]), fontsize=8,
                    xytext=(0, 6), textcoords="offset points", ha="center")
    ax.axhline(0, color="gray", lw=.5)
    ax.axvline(0, color="gray", lw=.5)
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% of variance)")
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}% of variance)")
    ax.set_title(f"AWPRI variables, principal components, {REPORT_YEAR}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "pca.png"), dpi=150)
    plt.close(fig)
    return pca, scaler, loadings


# ------------------------------------------------------------ 3. clustering ---

def run_clustering(norm):
    log("\n" + "=" * 74)
    log("3. CLUSTERING ON THE LAYER SCORES")
    log("=" * 74)
    d = norm[norm["year"] == REPORT_YEAR].reset_index(drop=True)
    log(f"  Three dimensions, {len(d)} points. The published version clustered on the")
    log("  wide file, which has more columns than countries.")

    X = d[["L1_score", "L2_score", "L3_score"]].values

    log("\n  k   silhouette  Calinski-Harabasz  Davies-Bouldin")
    diag = {}
    for k in range(2, 8):
        lab = KMeans(n_clusters=k, random_state=42, n_init=50).fit_predict(X)
        diag[k] = (silhouette_score(X, lab), calinski_harabasz_score(X, lab),
                   davies_bouldin_score(X, lab))
        log(f"  {k}   {diag[k][0]:10.4f}  {diag[k][1]:17.2f}  {diag[k][2]:14.3f}")
    best_k = max(diag, key=lambda k: diag[k][0])
    log(f"\n  highest silhouette at k={best_k} ({diag[best_k][0]:.4f})")
    log(f"  Silhouette selects k mechanically. With {len(d)} points a solution at one k")
    log("  is rarely much better than at the next, and the paper should report")
    log("  the whole column and not only the winner.")

    km = KMeans(n_clusters=best_k, random_state=42, n_init=50).fit(X)
    d["cluster"] = km.labels_

    order = (d.groupby("cluster")["AWPRI_score"].mean()
             .sort_values(ascending=False).index.tolist())
    names = {cid: tier_name(i, best_k) for i, cid in enumerate(order)}
    d["risk_archetype"] = d["cluster"].map(names)

    log("")
    for cid in order:
        g = d[d["cluster"] == cid]
        log(f"  {names[cid]:14s} n={len(g)}  AWPRI {g['AWPRI_score'].mean():.3f}"
            f"  L1 {g['L1_score'].mean():.3f}  L2 {g['L2_score'].mean():.3f}"
            f"  L3 {g['L3_score'].mean():.3f}")
        log(f"                 {', '.join(sorted(g['country_iso2']))}")

    out = d[["country_iso2", "country_name", "cluster", "risk_archetype",
             "AWPRI_score", "L1_score", "L2_score", "L3_score"]].copy()
    out["region"] = out["country_iso2"].map(REGIONS)
    out.to_csv(os.path.join(ML_DIR, f"clusters_{REPORT_YEAR}.csv"), index=False)

    with open(os.path.join(ML_DIR, "cluster_diagnostics.json"), "w") as fh:
        json.dump({"k_selected": best_k, "n": len(d),
                   "features": ["L1_score", "L2_score", "L3_score"],
                   "by_k": {str(k): {"silhouette": round(v[0], 4),
                                     "calinski_harabasz": round(v[1], 3),
                                     "davies_bouldin": round(v[2], 4)}
                            for k, v in diag.items()}}, fh, indent=2)
    return d, best_k


# ---------------------------------------------- 4. contribution to the level ---

def run_contributions(norm):
    """What the random forest was doing, done honestly and named correctly."""
    log("\n" + "=" * 74)
    log("4. WHERE THE CROSS-COUNTRY SPREAD COMES FROM")
    log("=" * 74)
    log(f"  AWPRI is a weighted sum of the {len(COLS)} variables, so the covariance")
    log("  of AWPRI with itself decomposes exactly: each variable's share is")
    log("  w_i * cov(x_i, AWPRI) / var(AWPRI), and the shares sum to one. This")
    log("  is arithmetic, not estimation. It says which variables the spread in")
    log("  the index comes from, which is a real and reportable thing, and it")
    log("  does not say that those variables cause anything.")

    d = norm[norm["year"] == REPORT_YEAR]
    y = d["AWPRI_score"]
    vy = y.var(ddof=0)
    rows = []
    for col in COLS:
        w = WEIGHTS[col]
        share = w * np.cov(d[col], y, ddof=0)[0, 1] / vy
        rows.append({"variable": col, "layer": LAYER_OF[col],
                     "construction_weight": round(w, 4),
                     "sd_across_countries": round(d[col].std(ddof=0), 4),
                     "variance_share": round(share, 4)})
    tab = pd.DataFrame(rows).sort_values("variance_share", ascending=False)
    log(f"\n  {REPORT_YEAR}, n={len(d)}, shares sum to "
        f"{tab['variance_share'].sum():.4f}")
    log(f"  {'variable':32s} {'layer':6s} {'weight':>8s} {'sd':>7s} {'share':>8s}")
    for _, r in tab.iterrows():
        log(f"  {r['variable']:32s} {r['layer']:6s} "
            f"{r['construction_weight']:8.4f} {r['sd_across_countries']:7.3f} "
            f"{r['variance_share']:8.4f}")

    lay = tab.groupby("layer")["variance_share"].sum()
    log("\n  by layer:")
    for lab in ["L1", "L2", "L3"]:
        log(f"    {lab} {LAYER_TITLE[lab]:22s} {lay.get(lab, 0):.4f}")
    log("  Each layer takes one third of the weight by construction. A layer")
    log("  whose share exceeds a third does so because its variables spread the")
    log("  countries out more, not because it was weighted more heavily.")

    tab.to_csv(os.path.join(ML_DIR, "variable_contributions.csv"), index=False)
    lay.round(4).to_csv(os.path.join(ML_DIR, f"layer_contributions_{REPORT_YEAR}.csv"))

    fig, ax = plt.subplots(figsize=(9, 6))
    cmap = {"L1": "#4a4a4a", "L2": "#8a8a8a", "L3": "#c4c4c4"}
    t = tab.iloc[::-1]
    ax.barh(range(len(t)), t["variance_share"],
            color=[cmap[l] for l in t["layer"]], edgecolor="white")
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t["variable"], fontsize=8)
    ax.set_xlabel(f"share of the cross-country variance of AWPRI, {REPORT_YEAR}")
    ax.set_title("Decomposition of the index, not an estimated importance")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "variable_contributions.png"), dpi=150)
    plt.close(fig)
    return tab


# ---------------------------------------------- 5. contribution to the change ---

def run_change_decomposition(norm):
    """What the fixed-effects regression was doing, done honestly."""
    log("\n" + "=" * 74)
    log(f"5. WHAT MOVED EACH COUNTRY, {BASE_YEAR} TO {REPORT_YEAR}")
    log("=" * 74)
    log("  Same identity, applied within a country over time. The change in")
    log(f"  AWPRI is the weighted sum of the changes in the {len(COLS)} variables, so")
    log("  the contributions add up to the change exactly. A fixed-effects")
    log("  regression of AWPRI on these variables returns this and calls it an")
    log("  estimate; it is not one.")

    a = norm[norm["year"] == BASE_YEAR].set_index("country_iso2")
    b = norm[norm["year"] == REPORT_YEAR].set_index("country_iso2")
    rows = []
    for c in PANEL_COUNTRIES:
        delta = {col: WEIGHTS[col] * (b.loc[c, col] - a.loc[c, col])
                 for col in COLS}
        total = b.loc[c, "AWPRI_score"] - a.loc[c, "AWPRI_score"]
        check = sum(delta.values())
        top = max(delta, key=lambda k: abs(delta[k]))
        rows.append({"country_iso2": c, "country_name": NAMES[c],
                     "region": REGIONS[c],
                     f"AWPRI_{BASE_YEAR}": round(a.loc[c, "AWPRI_score"], 4),
                     f"AWPRI_{REPORT_YEAR}": round(b.loc[c, "AWPRI_score"], 4),
                     "change": round(total, 4),
                     "sum_of_contributions": round(check, 4),
                     "largest_contributor": top,
                     "largest_contribution": round(delta[top], 4),
                     **{f"d_{k}": round(v, 4) for k, v in delta.items()}})
    tab = pd.DataFrame(rows).sort_values("change", ascending=False)

    gap = (tab["change"] - tab["sum_of_contributions"]).abs().max()
    log(f"\n  contributions reconstruct the change to {gap:.4f} (rounding)")
    log(f"  {'country':16s} {'change':>8s}  largest single contributor")
    for _, r in tab.iterrows():
        log(f"  {r['country_name']:16s} {r['change']:+8.4f}  "
            f"{r['largest_contributor']} ({r['largest_contribution']:+.4f})")

    counts = tab["largest_contributor"].value_counts()
    log("\n  how often each variable is the largest mover:")
    for var, n in counts.items():
        log(f"    {var:32s} {n:2d} of {len(tab)}")
    log("  Within-year normalisation means every change is relative. A country")
    log("  can rise here while improving in absolute terms, if others improved")
    log("  faster. The paper has to say this wherever a change is interpreted.")

    tab.to_csv(os.path.join(ML_DIR, "change_decomposition.csv"), index=False)
    return tab


# ------------------------------------------------------------ 6. projection ---

def run_projection(norm):
    log("\n" + "=" * 74)
    log(f"6. TREND EXTRAPOLATION TO {PROJECT_TO}")
    log("=" * 74)
    log(f"  OLS on year, per country, {len(PANEL_YEARS)} points each, with 95% prediction")
    log("  intervals. This is an extrapolation of relative position on the")
    log("  assumption that nothing changes, and it is reported as one. It is")
    log("  not a forecast of animal welfare and the word forecast is avoided.")

    years = np.array(PANEL_YEARS, dtype=float)
    future = np.arange(REPORT_YEAR + 1, PROJECT_TO + 1, dtype=float)
    rows, sig = [], 0
    for c in PANEL_COUNTRIES:
        s = (norm[norm["country_iso2"] == c].sort_values("year")
             ["AWPRI_score"].values)
        X = sm.add_constant(years)
        fit = sm.OLS(s, X).fit()
        slope, p = fit.params[1], fit.pvalues[1]
        if p < 0.05:
            sig += 1
        pred = fit.get_prediction(sm.add_constant(future))
        mean = pred.predicted_mean
        lo, hi = pred.conf_int(obs=True).T
        for i, yr in enumerate(future):
            rows.append({"country_iso2": c, "country_name": NAMES[c],
                         "region": REGIONS[c], "year": int(yr),
                         "projected": round(float(np.clip(mean[i], 0, 1)), 4),
                         "lower_95": round(float(np.clip(lo[i], 0, 1)), 4),
                         "upper_95": round(float(np.clip(hi[i], 0, 1)), 4),
                         "slope_per_year": round(float(slope), 5),
                         "slope_p": round(float(p), 4),
                         "r_squared": round(float(fit.rsquared), 4),
                         "method": f"OLS linear trend, {PANEL_YEARS[0]}-{PANEL_YEARS[-1]}"})
    proj = pd.DataFrame(rows)

    end = proj[proj["year"] == PROJECT_TO].sort_values("projected",
                                                       ascending=False)
    log(f"\n  {sig} of {len(PANEL_COUNTRIES)} countries have a trend "
        f"significantly different from zero at p<.05")
    log(f"\n  {PROJECT_TO}, highest projected first, with the interval:")
    for _, r in end.iterrows():
        width = r["upper_95"] - r["lower_95"]
        log(f"  {r['country_name']:16s} {r['projected']:.3f}  "
            f"[{r['lower_95']:.3f}, {r['upper_95']:.3f}]  width {width:.3f}"
            f"  slope {r['slope_per_year']:+.5f}{stars(r['slope_p'])}")
    ahead = PROJECT_TO - REPORT_YEAR
    ahead = ("zero one two three four five six seven eight nine".split()[ahead]
             if ahead < 10 else str(ahead))
    log(f"\n  median interval width {(end['upper_95']-end['lower_95']).median():.3f}"
        f" on a scale of 0 to 1. Intervals this wide are the finding: {ahead}")
    log("  years out, the trend does not separate most of these countries.")

    proj.to_csv(os.path.join(ML_DIR, "projection_2030.csv"), index=False)

    fig, ax = plt.subplots(figsize=(11, 7))
    for c in PANEL_COUNTRIES:
        h = norm[norm["country_iso2"] == c].sort_values("year")
        f = proj[proj["country_iso2"] == c]
        ax.plot(h["year"], h["AWPRI_score"], color="#999", lw=.8, alpha=.8)
        ax.plot(f["year"], f["projected"], color="#333", lw=.8, ls="--")
        ax.fill_between(f["year"], f["lower_95"], f["upper_95"],
                        color="#bbb", alpha=.12, lw=0)
        ax.annotate(c, (PROJECT_TO, f["projected"].iloc[-1]), fontsize=7,
                    xytext=(3, 0), textcoords="offset points", va="center")
    ax.axvline(REPORT_YEAR, color="#666", lw=.6)
    ax.set_xlabel("year")
    ax.set_ylabel("AWPRI, relative position within the panel")
    ax.set_title(f"Observed {BASE_YEAR}-{REPORT_YEAR}, "
                 f"linear extrapolation to {PROJECT_TO} with 95% intervals")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "projection_2030.png"), dpi=150)
    plt.close(fig)
    return proj


# -------------------------------------------------------------------- main ---

def main():
    log("=" * 74)
    log(f"AWPRI multivariate analysis  {datetime.now():%Y-%m-%d %H:%M:%S}")
    log("=" * 74)
    norm = load_panel()

    run_correlations(norm)
    run_pca(norm)
    clusters, best_k = run_clustering(norm)
    run_contributions(norm)
    run_change_decomposition(norm)
    run_projection(norm)

    log("\n" + "=" * 74)
    log("written to data/ml/")
    for f in ["correlations.csv", "correlation_pairs.csv", "pca_loadings.csv",
              f"pca_scores_{REPORT_YEAR}.csv", f"clusters_{REPORT_YEAR}.csv",
              "cluster_diagnostics.json", "variable_contributions.csv",
              f"layer_contributions_{REPORT_YEAR}.csv", "change_decomposition.csv",
              "projection_2030.csv"]:
        p = os.path.join(ML_DIR, f)
        log(f"  {f:32s} {os.path.getsize(p):>8,d} bytes")
    log("\n  files the published pipeline wrote and this one does not:")
    log("    feature_importance.csv, rf_model.pkl, panel_regression.csv")
    log("      the two tautologies, replaced by variable_contributions.csv and")
    log("      change_decomposition.csv")
    log("    forecasts_2030.csv, kmeans_model.pkl, model_metadata.pkl")
    log("      replaced by projection_2030.csv and cluster_diagnostics.json")


if __name__ == "__main__":
    main()
