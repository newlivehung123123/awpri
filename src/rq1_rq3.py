"""RQ1 to RQ3 of the approved design, plus the approved-list sensitivity for VAR_19.

Run from anywhere:  python3 src/rq1_rq3.py

Reads the 40-country panel in data/final/ and the 24-country baseline in
data/paper_2024/baseline_24_countries_normalized.csv, which is the normalised
panel of commit b2210ba unchanged. Writes tables to data/paper_2024/ and the
log to logs/rq1_rq3.log.
"""
import os
import sys
import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
from panel_config import PANEL_COUNTRIES, PANEL_YEARS, NAMES  # noqa: E402
from panel_assemble import (SHORT_NAMES, LAYER1_VARS, LAYER2_VARS,  # noqa: E402
                            LAYER3_VARS, ALL_VARS)
from panel_robustness import score  # noqa: E402
import faostat_bulk as fb  # noqa: E402

OUT = os.path.join("data", "paper_2024")
BASE_PATH = os.path.join(OUT, "baseline_24_countries_normalized.csv")
LOG_PATH = os.path.join("logs", "rq1_rq3.log")
os.makedirs(OUT, exist_ok=True)
raw = pd.read_csv("data/final/panel_awpri_raw.csv")
norm = pd.read_csv("data/final/panel_awpri_normalized.csv")
base = pd.read_csv(BASE_PATH)
BASE24 = sorted(base["country_iso2"].unique())
ADDED16 = [c for c in PANEL_COUNTRIES if c not in BASE24]
assert len(BASE24) == 24 and len(ADDED16) == 16 and len(PANEL_COUNTRIES) == 40

OLD12 = ["VAR_01", "VAR_02", "VAR_05", "VAR_07", "VAR_03", "VAR_04", "VAR_06",
         "VAR_09", "VAR_10", "VAR_12", "VAR_13", "VAR_14"]
ADDED = ["VAR_16", "VAR_17", "VAR_18", "VAR_19", "VAR_20"]   # order of Table 2
COLS17 = [SHORT_NAMES[v] for v in ALL_VARS]
assert len(COLS17) == 17
REGIONS = {  # World Bank analytical regions, api.worldbank.org/v2/country, read 2026-12-03
    **{c: "East Asia & Pacific" for c in ["AU", "CN", "KR", "NZ", "TH", "VN",
                                          "JP", "ID", "MY", "PH"]},
    **{c: "Europe & Central Asia" for c in ["DE", "DK", "ES", "FR", "GB", "IT",
                                            "NL", "PL", "SE", "AT", "CH", "RO",
                                            "RU", "TR", "UA"]},
    **{c: "Latin America & Caribbean" for c in ["AR", "BR", "MX", "CL", "CO"]},
    **{c: "Middle East, North Africa, Afghanistan & Pakistan"
       for c in ["EG", "IR", "PK"]},
    "CA": "North America", "US": "North America", "IN": "South Asia",
    **{c: "Sub-Saharan Africa" for c in ["KE", "NG", "ZA", "ET"]},
}
assert set(REGIONS) == set(PANEL_COUNTRIES)

R = {}
lines = []


def log(s=""):
    print(s)
    lines.append(str(s))


def ranks24(scored, year):
    d = scored[(scored.year == year) & scored.country_iso2.isin(BASE24)]
    return d.set_index("country_iso2")["AWPRI_score"].rank(ascending=False,
                                                         method="min")


def spearman(x, y):
    ok = x.notna() & y.notna()
    r = stats.spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue), int(ok.sum())


def partial_spearman(x, y, z):
    ok = x.notna() & y.notna() & z.notna()
    n = int(ok.sum())
    rx, ry, rz = (stats.rankdata(v[ok]) for v in (x, y, z))
    Z = np.column_stack([np.ones(n), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    r = np.corrcoef(ex, ey)[0, 1]
    t = r * np.sqrt((n - 3) / (1 - r ** 2))
    return float(r), float(2 * stats.t.sf(abs(t), n - 3)), n


# ---------------------------------------------------------------- RQ1 -------
def rq1(rawp, tag=""):
    log("=" * 74)
    log(f"RQ1 stepwise rank comparison with the 24-country build {tag}")
    log("=" * 74)
    steps = [("40 countries, 12 old variables", [SHORT_NAMES[v] for v in OLD12])]
    cols = list(steps[0][1])
    for v in ADDED:
        cols = cols + [SHORT_NAMES[v]]
        steps.append((f"+ {v} {SHORT_NAMES[v]}", list(cols)))
    out = []
    prev = {}
    for label, cs in steps:
        sc = score(rawp, cs)
        row = {"step": label, "n_vars": len(cs)}
        for yr in (2022, 2024):
            b = base[base.year == yr].set_index("country_iso2")["AWPRI_score"]
            b = b.rank(ascending=False, method="min")
            r = ranks24(sc, yr)
            rho = stats.spearmanr(b.loc[BASE24], r.loc[BASE24]).statistic
            shift = (b - r).loc[BASE24]          # positive = towards higher risk
            row[f"rho_{yr}"] = round(float(rho), 4)
            row[f"max_abs_shift_{yr}"] = int(shift.abs().max())
            step_shift = (prev.get(yr, b) - r).loc[BASE24]
            big = step_shift[step_shift.abs() >= 3].sort_values()
            row[f"step_movers_{yr}"] = ", ".join(f"{c} {int(v):+d}"
                                                 for c, v in big.items())
            prev[yr] = r
            row[f"_shift_{yr}"] = shift
        out.append(row)
        log(f"  {label:44s} rho 2022 {row['rho_2022']:.3f} (max move "
            f"{row['max_abs_shift_2022']}), 2024 {row['rho_2024']:.3f} (max move "
            f"{row['max_abs_shift_2024']})")
        for yr in (2022, 2024):
            if row[f"step_movers_{yr}"]:
                log(f"      step movers {yr} (3 or more places): "
                    f"{row[f'step_movers_{yr}']}")
    # aquaculture hypothesis
    log("\n  H1 second part, aquaculture and the final rank shift")
    for yr in (2022, 2024):
        shift = out[-1][f"_shift_{yr}"]
        aq = rawp[(rawp.year == yr)].set_index("country_iso2")[
            "aquaculture_per_capita"].loc[BASE24]
        rho, p, n = spearman(aq, shift)
        top = aq.sort_values(ascending=False).head(5).index
        log(f"    {yr}: Spearman(aquaculture per person, shift towards higher "
            f"risk) = {rho:+.3f} (p = {p:.3f}, n = {n})")
        log(f"    {yr}: top five aquaculture per person: "
            + ", ".join(f"{c} {int(shift[c]):+d}" for c in top))
        ss = shift.sort_values(ascending=False)
        log(f"    {yr}: largest moves to higher risk: "
            + ", ".join(f"{c} {int(v):+d}" for c, v in ss.head(5).items()))
        log(f"    {yr}: largest moves to lower risk: "
            + ", ".join(f"{c} {int(v):+d}" for c, v in ss.tail(5).items()))
        # step shift from adding VAR_17 alone
        r1 = ranks24(score(rawp, steps[1][1]), yr)
        r2 = ranks24(score(rawp, steps[2][1]), yr)
        s17 = (r1 - r2).loc[BASE24]
        rho17, p17, _ = spearman(aq, s17)
        log(f"    {yr}: Spearman(aquaculture per person, shift from adding "
            f"VAR_17 alone) = {rho17:+.3f} (p = {p17:.3f})")
        R[f"rq1_aq_rho_{yr}{tag}"] = (rho, p)
        R[f"rq1_aq_step_rho_{yr}{tag}"] = (rho17, p17)
        R[f"rq1_shift_{yr}{tag}"] = shift.to_dict()
    tab = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")}
                        for r in out])
    tab.to_csv(os.path.join(OUT, f"rq1_steps{tag}.csv"), index=False)
    R[f"rq1{tag}"] = tab.to_dict("records")
    return tab


# ---------------------------------------------------------------- RQ2 -------
def rq2(rawp, normp, tag=""):
    log("\n" + "=" * 74)
    log(f"RQ2 distribution, change and clusters {tag}")
    log("=" * 74)
    pooled = score(rawp, COLS17, within_year=False)
    a = pooled[pooled.year == 2010].set_index("country_iso2").loc[PANEL_COUNTRIES]
    b = pooled[pooled.year == 2024].set_index("country_iso2").loc[PANEL_COUNTRIES]
    res = {}
    for col in ["AWPRI_score", "L1_score", "L2_score", "L3_score"]:
        d = b[col] - a[col]
        w = stats.wilcoxon(b[col], a[col])
        res[col] = dict(mean2010=a[col].mean(), mean2024=b[col].mean(),
                        mean_change=d.mean(), median_change=d.median(),
                        n_up=int((d > 0).sum()), n_down=int((d < 0).sum()),
                        W=float(w.statistic), p=float(w.pvalue))
        log(f"  pooled {col:12s} 2010 {a[col].mean():.4f} -> 2024 "
            f"{b[col].mean():.4f}, mean change {d.mean():+.4f}, median "
            f"{d.median():+.4f}, up {res[col]['n_up']}, down "
            f"{res[col]['n_down']}, Wilcoxon W = {w.statistic:.0f}, "
            f"p = {w.pvalue:.4g}")
    dA = res["AWPRI_score"]["mean_change"]
    log("\n  decomposition of the change in the panel mean (pooled bounds)")
    for L in ("L1", "L2", "L3"):
        c = res[f"{L}_score"]["mean_change"] / 3
        log(f"    {L}: contributes {c:+.4f} of {dA:+.4f} "
            f"({100 * c / dA:.1f} percent)")
        res[f"{L}_share"] = c / dA
    # variable contributions to the change in the panel mean
    layers = {"L1": LAYER1_VARS, "L2": LAYER2_VARS, "L3": LAYER3_VARS}
    log("  variable contributions to the change in the panel mean:")
    vc = {}
    for L, vs in layers.items():
        for v in vs:
            col = SHORT_NAMES[v]
            c = (b[col] - a[col]).mean() / (3 * len(vs))
            vc[col] = c
    for col, c in sorted(vc.items(), key=lambda kv: -abs(kv[1])):
        log(f"    {col:32s} {c:+.4f}")
    res["var_contrib"] = vc
    pooled.to_csv(os.path.join(OUT, f"rq2_pooled_scores{tag}.csv"), index=False)

    # within-year distribution, 2024
    n24 = normp[normp.year == 2024].set_index("country_iso2").loc[PANEL_COUNTRIES]
    log(f"\n  within-year composite 2024: mean {n24.AWPRI_score.mean():.4f}, "
        f"sd {n24.AWPRI_score.std():.4f}, min {n24.AWPRI_score.min():.4f} "
        f"({n24.AWPRI_score.idxmin()}), max {n24.AWPRI_score.max():.4f} "
        f"({n24.AWPRI_score.idxmax()})")
    sk = stats.skew(n24.AWPRI_score)
    sw = stats.shapiro(n24.AWPRI_score)
    log(f"  skewness {sk:+.3f}, Shapiro-Wilk W = {sw.statistic:.3f}, "
        f"p = {sw.pvalue:.3f}")
    res["dist2024"] = dict(mean=n24.AWPRI_score.mean(), sd=n24.AWPRI_score.std(),
                           skew=sk, sw_p=sw.pvalue)

    # PCA, 2024 cross-section, standardised
    X = StandardScaler().fit_transform(n24[COLS17].values)
    pca = PCA().fit(X)
    ev = pca.explained_variance_ratio_
    cum = np.cumsum(ev)
    k85 = int(np.argmax(cum > 0.85)) + 1
    kaiser = int((pca.explained_variance_ > 1).sum())
    log(f"\n  PCA 2024, n = 40, 17 standardised variables")
    for i in range(5):
        log(f"    PC{i + 1}: {100 * ev[i]:5.1f} percent, cumulative "
            f"{100 * cum[i]:5.1f}")
    log(f"    {k85} components exceed 85 percent; {kaiser} have eigenvalue > 1")
    load = pd.DataFrame(pca.components_[:3].T, index=COLS17,
                        columns=["PC1", "PC2", "PC3"])
    layer_of = {SHORT_NAMES[v]: L for L, vs in layers.items() for v in vs}
    for pc in ("PC1", "PC2"):
        log(f"    {pc} loadings, largest five:")
        for v in load[pc].abs().sort_values(ascending=False).head(5).index:
            log(f"      {v:32s} {load.loc[v, pc]:+.3f} ({layer_of[v]})")
    load.to_csv(os.path.join(OUT, f"rq2_pca_loadings{tag}.csv"))
    res["pca"] = dict(ev=ev[:5].tolist(), k85=k85, kaiser=kaiser)

    # k-means on the three layer scores, 2024
    Xl = n24[["L1_score", "L2_score", "L3_score"]].values
    sil = {}
    for k in range(2, 8):
        lab = KMeans(n_clusters=k, random_state=42, n_init=50).fit_predict(Xl)
        sil[k] = silhouette_score(Xl, lab)
    best = max(sil, key=sil.get)
    log("\n  k-means on L1, L2, L3 (2024): silhouette "
        + ", ".join(f"k={k} {v:.3f}" for k, v in sil.items())
        + f" -> k = {best}")
    lab = KMeans(n_clusters=best, random_state=42, n_init=50).fit_predict(Xl)
    n24 = n24.copy()
    n24["cluster"] = lab
    order = n24.groupby("cluster").AWPRI_score.mean().sort_values(
        ascending=False).index
    clus = []
    for i, cid in enumerate(order):
        g = n24[n24.cluster == cid]
        log(f"    cluster {i + 1} (n = {len(g)}): AWPRI {g.AWPRI_score.mean():.3f}"
            f", L1 {g.L1_score.mean():.3f}, L2 {g.L2_score.mean():.3f}, "
            f"L3 {g.L3_score.mean():.3f} | {', '.join(sorted(g.index))}")
        clus.append(dict(rank=i + 1, n=len(g), members=sorted(g.index),
                         awpri=g.AWPRI_score.mean(), L1=g.L1_score.mean(),
                         L2=g.L2_score.mean(), L3=g.L3_score.mean()))
    kw = {}
    for col in ["L1_score", "L2_score", "L3_score", "AWPRI_score"]:
        groups = [n24[n24.cluster == c][col].values for c in order]
        h = stats.kruskal(*groups)
        kw[col] = (float(h.statistic), float(h.pvalue))
        log(f"    Kruskal-Wallis {col} across clusters: H = {h.statistic:.2f}, "
            f"p = {h.pvalue:.4g}")
    mw = {}
    for col in ["L1_score", "L2_score", "L3_score"]:
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                x = n24[n24.cluster == order[i]][col]
                y = n24[n24.cluster == order[j]][col]
                u = stats.mannwhitneyu(x, y, alternative="two-sided")
                mw[f"{col} c{i + 1} v c{j + 1}"] = (float(u.statistic),
                                                    float(u.pvalue))
                log(f"    Mann-Whitney {col} cluster {i + 1} v {j + 1}: "
                    f"U = {u.statistic:.1f}, p = {u.pvalue:.4g}")
    n24["region"] = n24.index.map(REGIONS)
    regs = n24.groupby("region")
    h = stats.kruskal(*[g.AWPRI_score.values for _, g in regs])
    log(f"\n  Kruskal-Wallis composite across {regs.ngroups} World Bank regions "
        f"(2024): H = {h.statistic:.2f}, p = {h.pvalue:.4g}")
    for r_, g in regs.AWPRI_score:
        log(f"    {r_:52s} n = {len(g):2d}, median {g.median():.3f}")
    res["clusters"] = dict(silhouette=sil, k=best, clusters=clus, kw=kw, mw=mw,
                           region_kw=(float(h.statistic), float(h.pvalue)),
                           region_n=regs.ngroups)
    n24[["AWPRI_score", "L1_score", "L2_score", "L3_score", "cluster",
         "region"]].to_csv(os.path.join(OUT, f"rq2_clusters_2024{tag}.csv"))
    R[f"rq2{tag}"] = res
    return res


# ---------------------------------------------------------------- RQ3 -------
def rq3(normp, rawp, tag=""):
    log("\n" + "=" * 74)
    log(f"RQ3 agreement with the WAP API 2020 {tag}")
    log("=" * 74)
    wap = pd.read_csv("data/raw/wap_api_2020.csv").set_index(
        "country_iso2").loc[PANEL_COUNTRIES]
    g = fb.series("macro", [22008], 6185, [2020], "GDP per capita", unit="USD")
    lgdp = np.log(pd.Series({c: g.get((c, 2020)) for c in PANEL_COUNTRIES}))
    assert lgdp.notna().all()
    idx = normp[normp.year == 2020].set_index("country_iso2").loc[PANEL_COUNTRIES]
    rows = []
    for subset, members in [("all 40", PANEL_COUNTRIES), ("24 original", BASE24),
                            ("16 added", ADDED16)]:
        for grade in ("overall_numeric", "farm_numeric"):
            for col in ["AWPRI_score", "L1_score", "L2_score", "L3_score"]:
                x, y, z = idx.loc[members, col], wap.loc[members, grade], \
                    lgdp.loc[members]
                r, p, n = spearman(x, y)
                pr, pp, _ = partial_spearman(x, y, z)
                rows.append(dict(subset=subset, grade=grade, score=col, n=n,
                                 rho=round(r, 4), p=round(p, 4),
                                 partial_rho=round(pr, 4),
                                 partial_p=round(pp, 4)))
    # old 12 variables at n = 40 (check against -0.378)
    sc12 = score(rawp, [SHORT_NAMES[v] for v in OLD12])
    s12 = sc12[sc12.year == 2020].set_index("country_iso2").loc[PANEL_COUNTRIES]
    # 16 variables, without VAR_19
    sc16 = score(rawp, [c for c in COLS17 if c != "legal_standing_risk"])
    s16 = sc16[sc16.year == 2020].set_index("country_iso2").loc[PANEL_COUNTRIES]
    for lab, s in [("12 old variables", s12), ("16 variables, no VAR_19", s16)]:
        for grade in ("overall_numeric", "farm_numeric"):
            for col in ["AWPRI_score", "L2_score"]:
                r, p, n = spearman(s[col], wap[grade])
                pr, pp, _ = partial_spearman(s[col], wap[grade], lgdp)
                rows.append(dict(subset=f"all 40, {lab}", grade=grade, score=col,
                                 n=n, rho=round(r, 4), p=round(p, 4),
                                 partial_rho=round(pr, 4),
                                 partial_p=round(pp, 4)))
    tab = pd.DataFrame(rows)
    for _, r in tab.iterrows():
        log(f"  {r.subset:30s} {r.grade:16s} {r.score:12s} n={r.n:2d} rho "
            f"{r.rho:+.3f} (p {r.p:.4f})  partial {r.partial_rho:+.3f} "
            f"(p {r.partial_p:.4f})")
    # overlap of VAR_19 with WAP indicator 1
    ind = pd.read_csv("data/raw/wap_api_2020_indicators.csv")
    i1 = ind[ind.position == 1].set_index("country_iso2").loc[PANEL_COUNTRIES]
    assert (i1.label_published.str.contains("Sentience")).all()
    ls = rawp[rawp.year == 2020].set_index("country_iso2").loc[
        PANEL_COUNTRIES, "legal_standing_risk"]
    r, p, n = spearman(ls, i1["numeric"])
    log(f"\n  legal standing score (0-2, 2020) v WAP indicator 1 (sentience "
        f"recognised in legislation): rho {r:+.3f}, p {p:.4g}, n {n}")
    log("  crosstab legal standing x indicator 1 grade:")
    ct = pd.crosstab(ls, i1["grade"])
    for line in ct.to_string().splitlines():
        log("    " + line)
    tab.to_csv(os.path.join(OUT, f"rq3_wap{tag}.csv"), index=False)
    R[f"rq3{tag}"] = tab.to_dict("records")
    R[f"rq3_var19_ind1{tag}"] = (r, p, n)
    return tab


rq1(raw)
rq2(raw, norm)
rq3(norm, raw)

# ------------------------------------------- approved-list sensitivity ----
log("\n" + "#" * 74)
log("SENSITIVITY: VAR_19 on the approved list")
log("#" * 74)
l2 = pd.read_csv("data/processed/panel_layer2.csv")
alt = raw.merge(l2[["country_iso2", "year", "var19_approved_list"]],
                on=["country_iso2", "year"], how="left")
assert alt.var19_approved_list.notna().all()
diff = (alt.legal_standing_risk != alt.var19_approved_list)
log(f"  country-years that differ: {int(diff.sum())} "
    f"({sorted(alt[diff].country_iso2.unique())})")
alt["legal_standing_risk"] = alt["var19_approved_list"]
alt = alt.drop(columns="var19_approved_list")
alt_norm = score(alt, COLS17)
rq1(alt, tag="_approved")
rq2(alt, alt_norm, tag="_approved")
rq3(alt_norm, alt, tag="_approved")

with open(LOG_PATH, "w") as fh:
    fh.write("\n".join(lines) + "\n")
with open(os.path.join(OUT, "rq1_rq3.json"), "w") as fh:
    json.dump(R, fh, indent=1, default=lambda o: o.tolist()
              if hasattr(o, "tolist") else str(o))
