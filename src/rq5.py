"""
RQ5. Effect of releasing a national AI strategy on three research intensities.

Estimator: Callaway and Sant'Anna (2021) staggered difference-in-differences,
written out by hand.

  ATT(g, t) = [mean over cohort g of (Y_t - Y_{g-1})]
            - [mean over controls of (Y_t - Y_{g-1})]

  Base period is g-1 for every t (universal base), so event time -1 is zero
  by construction and the leads measure level gaps relative to the year
  before release.

  Controls (not yet treated):
    t >= g    countries with release year G > t, or never treated
    t <  g-1  countries with G > g, or never treated (untreated at t and g-1)

  Event-time curve: ATT(e) = sum_g n_g ATT(g, g+e) / sum_g n_g
  Overall effect: cohort aggregation of Callaway and Sant'Anna, namely the
  average of the post-release ATT(g, t) within each cohort, then averaged
  across cohorts with cohort-size weights.

Inference: country-level weighted bootstrap. In every draw each country gets
an independent Exp(1) weight, and every mean above becomes a weighted mean.
Every release cohort therefore stays in every draw, and all years of one
country move together, so the bootstrap is clustered by country.

Run from anywhere:  python3 src/rq5.py

Release years are the hand coding in data/raw/ai_strategy_release_years.csv,
with the document, date and source URL of every strategy. Tables go to
data/paper_2024/ and the log to logs/rq5.log.

Outcomes are raw values from data/processed/panel_layer3.csv, untransformed
and not normalised:
  VAR_12  AI research intensity, percent of national scholarly output
  VAR_13  precision agriculture research intensity, per 10,000 works
  VAR_14  animal welfare research intensity, per 10,000 works
"""
import os, sys, json
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE_DIR)
PANEL = os.path.join("data", "processed", "panel_layer3.csv")
RELEASE_YEARS = os.path.join("data", "raw", "ai_strategy_release_years.csv")
OUT = os.path.join("data", "paper_2024")
LOG_PATH = os.path.join("logs", "rq5.log")
B = 4999
SEED = 20261203
YEARS = list(range(2010, 2025))
LEAD_MIN, LAG_MAX = -7, 7

OUTCOMES = {
    "VAR_12": "VAR_12_ai_research_intensity_pct",
    "VAR_13": "VAR_13_precision_agriculture_intensity_per_10k",
    "VAR_14": "VAR_14_animal_welfare_research_intensity_per_10k",
}

panel = pd.read_csv(PANEL)
rel = pd.read_csv(RELEASE_YEARS, dtype=str).fillna("")
COUNTRIES = sorted(panel.country_iso2.unique())
assert len(COUNTRIES) == 40 and set(COUNTRIES) == set(rel.country)


def years_checked():
    return {r.country: (int(r.checked_year) if r.checked_year else np.inf)
            for r in rel.itertuples()}


def years_ai_index():
    return {r.country: (int(r.ai_index_year)
                        if r.ai_index_status == "released" else np.inf)
            for r in rel.itertuples()}


def spec(base=None, change=None, drop=(), log=False, control="notyet"):
    g = dict(base or years_checked())
    g.update(change or {})
    for c in drop:
        g.pop(c)
    return {"G": g, "log": log, "control": control}


SPECS = {
    "main": spec(),
    "ai_index_years": spec(base=years_ai_index()),
    "JP_2017": spec(change={"JP": 2017}),
    "PL_2021": spec(change={"PL": 2021}),
    "MX_AR_never": spec(change={"MX": np.inf, "AR": np.inf}),
    "IN_dropped": spec(drop=("IN",)),
    "never_treated_controls": spec(control="never"),
    "log1p_outcomes": spec(log=True),
}


def build(Gmap, col, log):
    cs = sorted(Gmap)
    wide = (panel[panel.country_iso2.isin(cs)]
            .pivot(index="country_iso2", columns="year", values=col)
            .loc[cs, YEARS])
    Y = wide.to_numpy(float)
    assert not np.isnan(Y).any(), col
    if log:
        Y = np.log1p(Y)
    G = np.array([Gmap[c] for c in cs], float)
    return cs, Y, G


def att_gt(Y, G, control, W):
    """All ATT(g, t). W is (B, N) country weights; row 0 of the result is the
    point estimate when W[0] is all ones."""
    yi = {y: k for k, y in enumerate(YEARS)}
    cohorts = sorted({int(g) for g in G if np.isfinite(g)})
    rows, est = [], []
    for g in cohorts:
        if g - 1 < YEARS[0]:
            continue
        T = np.where(G == g)[0]
        for t in YEARS:
            if t == g - 1:
                continue
            if control == "never":
                C = np.where(~np.isfinite(G))[0]
            elif t >= g:
                C = np.where(G > t)[0]
            else:
                C = np.where(G > g)[0]
            if len(C) == 0:
                continue
            dY = Y[:, yi[t]] - Y[:, yi[g - 1]]
            wt, wc = W[:, T], W[:, C]
            a = (wt @ dY[T]) / wt.sum(1) - (wc @ dY[C]) / wc.sum(1)
            rows.append({"g": g, "t": t, "e": t - g, "n_treated": len(T),
                         "n_control": len(C)})
            est.append(a)
    return pd.DataFrame(rows), np.array(est)          # est: (n_gt, B)


def aggregate(info, est, G, W):
    cohorts = sorted(info.g.unique())
    ng = {g: W[:, np.where(G == g)[0]].sum(1) for g in cohorts}   # (B,)
    out = {}
    for e in range(LEAD_MIN, LAG_MAX + 1):
        if e == -1:
            continue
        k = info.index[info.e == e]
        if len(k) == 0:
            continue
        w = np.array([ng[info.g[i]] for i in k])               # (k, B)
        out[f"e{e}"] = (w * est[k]).sum(0) / w.sum(0)
    # cohort aggregation of post-release effects
    theta, wsum = 0, 0
    for g in cohorts:
        k = info.index[(info.g == g) & (info.e >= 0)]
        tg = est[k].mean(0)
        out[f"cohort_{g}"] = tg
        theta = theta + ng[g] * tg
        wsum = wsum + ng[g]
    out["overall"] = theta / wsum
    return out


def summarise(name, agg):
    pt = {k: v[0] for k, v in agg.items()}
    bs = {k: v[1:] for k, v in agg.items()}
    se = {k: bs[k].std(ddof=1) for k in agg}
    rows = []
    from math import erf, sqrt
    for k in agg:
        z = pt[k] / se[k] if se[k] > 0 else np.nan
        p = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2)))) if np.isfinite(z) else np.nan
        rows.append({"term": k, "est": pt[k], "se": se[k],
                     "lo95": pt[k] - 1.96 * se[k], "hi95": pt[k] + 1.96 * se[k],
                     "p": p})
    df = pd.DataFrame(rows)
    # joint pre-test, leads -7 to -2
    leads = [f"e{e}" for e in range(LEAD_MIN, -1)]
    leads = [k for k in leads if k in agg]
    th = np.array([pt[k] for k in leads])
    D = np.array([bs[k] for k in leads])
    V = np.cov(D)
    wald = float(th @ np.linalg.solve(V, th))
    from scipy.stats import chi2
    p_pre = float(chi2.sf(wald, len(leads)))
    # sup-t critical value for a uniform band over all event times
    ev = [k for k in agg if k.startswith("e")]
    sup = np.max(np.abs(np.array([(bs[k] - pt[k]) / se[k] for k in ev])), 0)
    crit = float(np.quantile(sup, 0.95))
    ml_b = D.mean(0)
    ml_se = float(ml_b.std(ddof=1))
    ml_p = float(chi2.sf((th.mean() / ml_se) ** 2, 1))
    return df, {"wald_pre": wald, "df_pre": len(leads), "p_pre": p_pre,
                "mean_lead": float(th.mean()), "mean_lead_se": ml_se,
                "mean_lead_p": ml_p, "uniform_crit": crit}


rng = np.random.default_rng(SEED)
results, tests, gtall = [], [], []
log = []
for sname, sp in SPECS.items():
    cs = sorted(sp["G"])
    Wb = rng.exponential(1.0, size=(B, len(cs)))
    W = np.vstack([np.ones(len(cs)), Wb])
    for oname, col in OUTCOMES.items():
        cs, Y, G = build(sp["G"], col, sp["log"])
        info, est = att_gt(Y, G, sp["control"], W)
        agg = aggregate(info, est, G, W)
        df, tst = summarise(sname, agg)
        df.insert(0, "outcome", oname)
        df.insert(0, "spec", sname)
        results.append(df)
        tests.append({"spec": sname, "outcome": oname, **tst,
                      "n_countries": len(cs),
                      "n_never": int((~np.isfinite(G)).sum())})
        gi = info.copy()
        gi["att"] = est[:, 0]
        gi["se"] = est[:, 1:].std(1, ddof=1)
        gi.insert(0, "outcome", oname)
        gi.insert(0, "spec", sname)
        gtall.append(gi)

res = pd.concat(results, ignore_index=True)
tst = pd.DataFrame(tests)
gt = pd.concat(gtall, ignore_index=True)
res.to_csv(f"{OUT}/rq5_event_and_overall.csv", index=False)
tst.to_csv(f"{OUT}/rq5_pretests.csv", index=False)
gt.to_csv(f"{OUT}/rq5_att_gt.csv", index=False)

# ---- hand check of one ATT(g, t) against plain arithmetic ----------------
Gm = SPECS["main"]["G"]
cs, Y, G = build(Gm, OUTCOMES["VAR_12"], False)
i = {c: k for k, c in enumerate(cs)}
y = {yr: k for k, yr in enumerate(YEARS)}
th = Y[i["TH"], y[2022]] - Y[i["TH"], y[2021]]
ctrl = [c for c in cs if Gm[c] > 2022]
cm = np.mean([Y[i[c], y[2022]] - Y[i[c], y[2021]] for c in ctrl])
row = gt[(gt.spec == "main") & (gt.outcome == "VAR_12") & (gt.g == 2022)
         & (gt.t == 2022)]
assert abs(row.att.iloc[0] - (th - cm)) < 1e-12
log.append(f"hand check ATT(2022, 2022) VAR_12 TH vs {ctrl}: "
           f"{th - cm:.6f} matches {row.att.iloc[0]:.6f}")

# ---- report ------------------------------------------------------------
pd.set_option("display.width", 200)
coh = pd.Series({c: Gm[c] for c in cs}).replace(np.inf, "never")
log.append("cohorts (checked years): "
           + "; ".join(f"{k}: {', '.join(sorted(v.index))}"
                       for k, v in coh.groupby(coh.astype(str))))
for sname in SPECS:
    log.append("\n" + "=" * 78 + f"\nSPEC {sname}")
    for o in OUTCOMES:
        r = res[(res.spec == sname) & (res.outcome == o)].set_index("term")
        t = tst[(tst.spec == sname) & (tst.outcome == o)].iloc[0]
        ov = r.loc["overall"]
        log.append(f"  {o}: overall ATT {ov.est:+.4f} (se {ov.se:.4f}, "
                   f"p {ov.p:.3f}) | pre-test chi2({t.df_pre}) "
                   f"{t.wald_pre:.2f}, p {t.p_pre:.4f}, mean lead "
                   f"{t.mean_lead:+.4f} (p {t.mean_lead_p:.3f}) | n {t.n_countries}, never "
                   f"{t.n_never}")
        if sname == "main":
            ev = r[r.index.str.startswith("e")]
            for k, v in ev.iterrows():
                log.append(f"      {k:>4} {v.est:+.4f}  se {v.se:.4f}  "
                           f"p {v.p:.3f}")
            for k, v in r[r.index.str.startswith("cohort")].iterrows():
                log.append(f"      {k} {v.est:+.4f}  se {v.se:.4f}  "
                           f"p {v.p:.3f}")
            log.append(f"      uniform 95% band critical value "
                       f"{t.uniform_crit:.2f}")

# baseline levels, 2016, released by 2024 vs never treated
base = panel[panel.year == 2016].set_index("country_iso2")
tr = [c for c in cs if np.isfinite(Gm[c])]
nv = [c for c in cs if not np.isfinite(Gm[c])]
for o, col in OUTCOMES.items():
    log.append(f"2016 mean {o}: released by 2024 {base.loc[tr, col].mean():.3f}"
               f", never treated {base.loc[nv, col].mean():.3f}")
# growth 2010 to 2016, before any release
for o, col in OUTCOMES.items():
    a = panel.pivot(index="country_iso2", columns="year", values=col)
    gr = a[2016] - a[2010]
    log.append(f"change 2010 to 2016 {o}: released by 2024 "
               f"{gr[tr].mean():+.3f}, never treated {gr[nv].mean():+.3f}")

txt = "\n".join(log)
print(txt)
open(LOG_PATH, "w").write(txt + "\n")
