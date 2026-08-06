"""Build every figure in the manuscript from the rebuilt 24-country panel.

Reads only data/final and data/ml. Writes PNGs to data/final/figures.
Greyscale throughout, serif type, to match the journal's figure conventions.

Figure numbering follows the revised manuscript:

    1   AWPRI rankings, 2022
    2   Spearman correlation matrix, 12 variables, 2022
    3   Layer decomposition by country, 2022
    4   Cluster diagnostics by k
    5   Temporal trajectories, 2010-2022
    6   OLS trend slopes with 95% confidence intervals
    7   Event study around Regulation (EU) 2017/625
    8   Principal component analysis, 12 variables, 2022
    9   Projection to 2030 with 95% prediction intervals
    10  Variance-share decomposition, 2022
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import panel_config as cfg

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "final"
ML = ROOT / "data" / "ml"
OUT = FINAL / "figures"

YEAR = 2022

VARS = [
    "farmed_animals_per_capita",
    "aquatic_share_of_flesh",
    "meat_supply_kg",
    "animal_protein_share",
    "welfare_legislation_stock_risk",
    "rule_of_law_risk",
    "welfare_legislation_flow_risk",
    "civic_space_risk",
    "civil_liberties_risk",
    "ai_research_intensity",
    "precision_ag_intensity",
    "animal_welfare_research_risk",
]

SHORT = {
    "farmed_animals_per_capita": "animals_pc",
    "aquatic_share_of_flesh": "aquatic_sh",
    "meat_supply_kg": "meat_kg",
    "animal_protein_share": "protein_sh",
    "welfare_legislation_stock_risk": "law_stock",
    "rule_of_law_risk": "rule_of_law",
    "welfare_legislation_flow_risk": "law_flow",
    "civic_space_risk": "civic_sp",
    "civil_liberties_risk": "civ_lib",
    "ai_research_intensity": "ai_res",
    "precision_ag_intensity": "prec_ag",
    "animal_welfare_research_risk": "aw_res",
}

LAYER_OF = {v: ("L1" if i < 4 else "L2" if i < 9 else "L3") for i, v in enumerate(VARS)}


def _declutter(values: list[float], gap: float) -> list[float]:
    """Nudge end-of-line labels apart so none overlaps its neighbour.

    Takes the y positions in plotting order, returns adjusted positions that
    keep the original ordering and leave at least `gap` between neighbours.
    """
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = list(values)
    for k in range(1, len(order)):
        lo, hi = order[k - 1], order[k]
        if out[hi] - out[lo] < gap:
            out[hi] = out[lo] + gap
    return out


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.edgecolor": "black",
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "legend.frameon": True,
            "legend.framealpha": 1.0,
            "legend.edgecolor": "black",
        }
    )


def _load() -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = pd.read_csv(FINAL / "panel_awpri_normalized.csv")
    cross = panel[panel["year"] == YEAR].reset_index(drop=True)
    return panel, cross


def _slopes(panel: pd.DataFrame) -> pd.DataFrame:
    """Country-level OLS of the composite on year, with standard errors."""
    rows = []
    for iso, g in panel.groupby("country_iso2"):
        g = g.sort_values("year")
        res = stats.linregress(g["year"], g["AWPRI_score"])
        rows.append(
            {
                "country_iso2": iso,
                "country_name": g["country_name"].iloc[0],
                "slope": res.slope,
                "stderr": res.stderr,
                "p": res.pvalue,
                "r2": res.rvalue**2,
                "score_2022": g[g["year"] == YEAR]["AWPRI_score"].iloc[0],
            }
        )
    out = pd.DataFrame(rows)
    out["significant"] = out["p"] < 0.05
    return out.sort_values("slope", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- figure 1

def fig1_rankings(cross: pd.DataFrame) -> None:
    d = cross.sort_values("AWPRI_score", ascending=True)
    mean = cross["AWPRI_score"].mean()

    fig, ax = plt.subplots(figsize=(7.0, 6.4))
    ax.barh(d["country_name"], d["AWPRI_score"], color="0.35", edgecolor="black", linewidth=0.5, height=0.72)
    ax.axvline(mean, color="black", linestyle="--", linewidth=1.1)
    ax.text(mean + 0.008, -0.85, f"sample mean {mean:.4f}", fontsize=8.5, va="bottom")
    ax.set_xlabel("AWPRI score (2022)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-1.2, len(d) - 0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(OUT / "fig01_rankings.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2

def fig2_correlations(cross: pd.DataFrame) -> None:
    m = cross[VARS].corr(method="spearman")
    labels = [SHORT[v] for v in VARS]

    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    im = ax.imshow(m.values, cmap="RdGy_r", vmin=-1, vmax=1)

    for i in range(len(VARS)):
        for j in range(len(VARS)):
            if i == j:
                continue
            r = m.values[i, j]
            if abs(r) >= 0.40:
                ax.text(
                    j, i, f"{r:.2f}",
                    ha="center", va="center", fontsize=7.5,
                    color="white" if abs(r) > 0.72 else "black",
                )

    for b in (3.5, 8.5):
        ax.axhline(b, color="black", linewidth=1.6)
        ax.axvline(b, color="black", linewidth=1.6)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    for x, name in ((1.5, "L1"), (6.0, "L2"), (10.5, "L3")):
        ax.text(x, -1.3, name, ha="center", fontsize=11, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, shrink=0.72, pad=0.02)
    cb.set_label("Spearman ρ")
    cb.outline.set_linewidth(0.8)
    fig.savefig(OUT / "fig02_correlations.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 3

def fig3_layers(cross: pd.DataFrame) -> None:
    d = cross.sort_values("AWPRI_score", ascending=False).reset_index(drop=True)
    x = np.arange(len(d))
    w = 0.26
    shades = {"L1_score": "0.15", "L2_score": "0.50", "L3_score": "0.80"}
    names = {"L1_score": "L1 Animal-Use Exposure",
             "L2_score": "L2 Governance Capacity",
             "L3_score": "L3 AI Amplification"}

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    for k, col in enumerate(["L1_score", "L2_score", "L3_score"]):
        ax.bar(x + (k - 1) * w, d[col], width=w, color=shades[col],
               edgecolor="black", linewidth=0.4, label=names[col])
        ax.axhline(cross[col].mean(), color=shades[col], linestyle="--", linewidth=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(d["country_name"], rotation=55, ha="right", fontsize=8.5)
    ax.set_ylabel("Layer score (2022)")
    ax.set_ylim(0, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.5, loc="upper right")
    fig.savefig(OUT / "fig03_layers.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 4

def fig4_clusters(cross: pd.DataFrame) -> None:
    diag = json.loads((ML / "cluster_diagnostics.json").read_text())
    ks = sorted(int(k) for k in diag["by_k"])
    sil = [diag["by_k"][str(k)]["silhouette"] for k in ks]
    X = cross[["L1_score", "L2_score", "L3_score"]].values
    wcss = [KMeans(n_clusters=k, n_init=25, random_state=0).fit(X).inertia_ for k in ks]
    kbest = diag["k_selected"]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    axes[0].plot(ks, wcss, marker="o", color="black", linewidth=1.2, markersize=5)
    axes[0].set_title("(A) Within-cluster sum of squares")
    axes[0].set_xlabel("Number of clusters, k")
    axes[0].set_ylabel("WCSS")

    axes[1].plot(ks, sil, marker="o", color="black", linewidth=1.2, markersize=5)
    axes[1].set_title("(B) Silhouette coefficient")
    axes[1].set_xlabel("Number of clusters, k")
    axes[1].set_ylabel("Silhouette")

    for ax in axes:
        ax.axvline(kbest, color="black", linestyle="--", linewidth=1.0)
        ax.set_xticks(ks)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].annotate(f"k = {kbest} selected", xy=(kbest, max(sil)),
                     xytext=(kbest + 0.35, max(sil) - 0.012), fontsize=9)
    fig.savefig(OUT / "fig04_clusters.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 5

def fig5_trajectories(panel: pd.DataFrame, slopes: pd.DataFrame) -> None:
    """One panel per country, ordered by trend slope.

    Twenty-four series drawn on one pair of axes could not be read. Each
    country is given its own frame instead, and the panel median is repeated
    in every frame so the frames can be compared against a common reference.
    """
    order = slopes.sort_values("slope", ascending=False).reset_index(drop=True)
    med = panel.groupby("year")["AWPRI_score"].median()

    # Six rows of four, drawn at the width the manuscript places it at, so the
    # panel type is not shrunk on the page.
    nrow, ncol = 6, 4
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.9, 8.4),
                             sharex=True, sharey=True)
    for ax, (_, r) in zip(axes.ravel(), order.iterrows()):
        g = panel[panel["country_iso2"] == r["country_iso2"]].sort_values("year")
        ax.plot(med.index, med.values, color="0.80", linewidth=1.1)
        ax.plot(g["year"], g["AWPRI_score"], color="0.05", linewidth=1.6)
        if r["significant"]:
            fit = stats.linregress(g["year"], g["AWPRI_score"])
            ax.plot(g["year"], fit.intercept + fit.slope * g["year"],
                    color="0.05", linewidth=0.9, linestyle="--")
        ax.set_title(r["country_name"], fontsize=9, pad=3.0)
        # A slope that rounds to zero is printed unsigned, so the panel does
        # not carry a "+0.000" or a "−0.000".
        label = ("0.000" if abs(r["slope"]) < 0.0005
                 else f"{r['slope']:+.3f}".replace("-", "−"))
        ax.text(0.06, 0.07, label + ("*" if r["significant"] else ""),
                transform=ax.transAxes, fontsize=7.5)
        ax.set_xlim(2010, 2022)
        ax.set_ylim(0.15, 0.80)
        ax.set_xticks([2010, 2016, 2022])
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    for ax in axes[:, 0]:
        ax.set_ylabel("AWPRI score", fontsize=9)
    for ax in axes[-1, :]:
        ax.set_xlabel("Year", fontsize=9)
    fig.tight_layout(h_pad=0.9, w_pad=0.6)
    fig.savefig(OUT / "fig05_trajectories.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 6

def fig6_slopes(slopes: pd.DataFrame) -> None:
    d = slopes.sort_values("slope", ascending=True).reset_index(drop=True)
    colors = ["0.20" if s else "0.72" for s in d["significant"]]
    ci = 1.96 * d["stderr"]

    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ax.barh(d["country_name"], d["slope"], xerr=ci, color=colors,
            edgecolor="black", linewidth=0.5, height=0.70,
            error_kw={"ecolor": "black", "elinewidth": 0.8, "capsize": 2.2})
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("OLS slope of AWPRI on year, 2010–2022 (per year)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8.5)

    handles = [
        plt.Rectangle((0, 0), 1, 1, fc="0.20", ec="black", lw=0.5),
        plt.Rectangle((0, 0), 1, 1, fc="0.72", ec="black", lw=0.5),
    ]
    ax.legend(handles, ["p < 0.05", "not significant"], fontsize=8.5, loc="lower right")
    fig.savefig(OUT / "fig06_slopes.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 7

def fig7_event_study() -> None:
    e = pd.read_csv(FINAL / "event_study.csv")
    d = e[(e["design"] == "2017/625, GB treated")
          & (e["outcome"] == "composite_ex_legislation")].sort_values("event_time")

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    post = d[d["period"] != "reference"]
    ax.errorbar(post["event_time"], post["coef"],
                yerr=[post["coef"] - post["ci_low"], post["ci_high"] - post["coef"]],
                fmt="o", color="black", markersize=5, linewidth=1.0, capsize=3)
    ax.plot([-1], [0], "o", color="white", markeredgecolor="black", markersize=6, zorder=5)
    ax.axhline(0, color="black", linewidth=0.9)
    ax.axvline(-0.5, color="black", linestyle=":", linewidth=1.2)
    ax.text(-0.35, ax.get_ylim()[1] * 0.86,
            "Regulation (EU) 2017/625\napplies, 14 Dec 2019", fontsize=8, va="top")
    ax.set_xticks(range(-9, 4))
    ax.set_xlabel("Event time (years relative to 2018, the reference year)")
    ax.set_ylabel("Coefficient on event time × treated")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "fig07_event_study.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 8

def fig8_pca(cross: pd.DataFrame) -> None:
    X = StandardScaler().fit_transform(cross[VARS].values)
    p = PCA().fit(X)
    scores = p.transform(X)
    ev = p.explained_variance_ratio_ * 100
    cum = np.cumsum(ev)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    axes[0].bar(range(1, len(ev) + 1), ev, color="0.45", edgecolor="black", linewidth=0.5)
    axes[0].plot(range(1, len(ev) + 1), cum, "o--", color="black", markersize=4, linewidth=1.0)
    axes[0].axhline(90, color="0.4", linestyle=":", linewidth=1.0)
    axes[0].set_title("(A) Scree plot")
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Variance explained (%)")
    axes[0].set_xticks(range(1, len(ev) + 1))
    axes[0].spines[["top", "right"]].set_visible(False)

    clusters = pd.read_csv(ML / "clusters_2022.csv")[["country_iso2", "risk_archetype"]]
    d = cross[["country_iso2", "country_name"]].merge(clusters, on="country_iso2", how="left")
    shade = {"higher risk": "0.15", "lower risk": "0.78"}
    for arch in ("higher risk", "lower risk"):
        m = (d["risk_archetype"] == arch).values
        axes[1].scatter(scores[m, 0], scores[m, 1], s=48, c=shade[arch],
                        edgecolors="black", linewidths=0.6, label=arch, zorder=3)

    scale = 3.1
    for i, v in enumerate(VARS):
        axes[1].arrow(0, 0, p.components_[0, i] * scale, p.components_[1, i] * scale,
                      color="black", width=0.006, head_width=0.09, length_includes_head=True, zorder=4)
        axes[1].text(p.components_[0, i] * scale * 1.14, p.components_[1, i] * scale * 1.14,
                     SHORT[v], fontsize=7, ha="center", va="center", zorder=5)
    axes[1].axhline(0, color="0.6", linewidth=0.7)
    axes[1].axvline(0, color="0.6", linewidth=0.7)
    axes[1].set_title("(B) PC1–PC2 biplot, country scores and variable loadings")
    axes[1].set_xlabel(f"PC1 ({ev[0]:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({ev[1]:.1f}%)")
    axes[1].legend(fontsize=8.5, loc="upper left")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "fig08_pca.png")
    plt.close(fig)
    return ev, cum


# ---------------------------------------------------------------- figure 9

def fig9_projection(panel: pd.DataFrame) -> None:
    """The observed 2022 score against the 2030 projection, one row per country.

    Twenty-four projected paths with their prediction bands overlapped into a
    single grey mass. The quantities the projection actually reports are the
    2030 point and its interval, and those are drawn directly here.
    """
    proj = pd.read_csv(ML / "projection_2030.csv")
    obs = panel[panel["year"] == YEAR][["country_iso2", "AWPRI_score"]]
    d = (proj[proj["year"] == 2030]
         .merge(obs, on="country_iso2")
         .sort_values("projected")
         .reset_index(drop=True))

    fig, ax = plt.subplots(figsize=(6.8, 7.4))
    for i, r in d.iterrows():
        sig = r["slope_p"] < 0.05
        ax.plot([r["lower_95"], r["upper_95"]], [i, i], color="0.80",
                linewidth=4.5, solid_capstyle="butt", zorder=1)
        ax.plot([r["AWPRI_score"], r["projected"]], [i, i], color="0.40",
                linewidth=0.9, zorder=2)
        ax.plot(r["AWPRI_score"], i, marker="o", markersize=5.0, zorder=3,
                markerfacecolor="white", markeredgecolor="0.15",
                markeredgewidth=1.0)
        ax.plot(r["projected"], i, marker="o", markersize=5.8, zorder=3,
                color="0.05" if sig else "0.58")

    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d["country_name"], fontsize=8.5)
    ax.set_ylim(-1.6, len(d) - 0.3)
    ax.set_xlabel("AWPRI score")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="0.90", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="none", markersize=5.0,
                   markerfacecolor="white", markeredgecolor="0.15"),
        plt.Line2D([], [], marker="o", linestyle="none", markersize=5.8,
                   color="0.05"),
        plt.Line2D([], [], marker="o", linestyle="none", markersize=5.8,
                   color="0.58"),
        plt.Line2D([], [], color="0.80", linewidth=4.5),
    ]
    ax.legend(handles,
              ["observed 2022", "projected 2030, slope p < 0.05",
               "projected 2030, slope p ≥ 0.05", "95% prediction interval"],
              fontsize=8, loc="lower right", frameon=False, handletextpad=0.6)
    fig.savefig(OUT / "fig09_projection.png")
    plt.close(fig)


# --------------------------------------------------------------- figure 10

def fig10_variance_shares() -> None:
    v = pd.read_csv(ML / "variable_contributions.csv").sort_values("variance_share")
    labels = [f"{SHORT.get(n, n)}  ({l})" for n, l in zip(v["variable"], v["layer"])]
    shade = {"L1": "0.78", "L2": "0.42", "L3": "0.12"}
    colors = [shade[l] for l in v["layer"]]

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.barh(labels, v["variance_share"], color=colors, edgecolor="black", linewidth=0.5, height=0.70)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("Share of cross-country variance in the AWPRI composite, 2022")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8.5)
    for i, s in enumerate(v["variance_share"]):
        ax.text(s + (0.004 if s >= 0 else -0.004), i, f"{s:+.4f}",
                va="center", ha="left" if s >= 0 else "right", fontsize=7.6)
    ax.set_xlim(-0.12, 0.20)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=shade[l], ec="black", lw=0.5) for l in ("L1", "L2", "L3")]
    ax.legend(handles, ["L1 Animal-Use Exposure", "L2 Governance Capacity", "L3 AI Amplification"],
              fontsize=8.5, loc="lower right")
    fig.savefig(OUT / "fig10_variance_shares.png")
    plt.close(fig)


def main() -> None:
    _style()
    OUT.mkdir(parents=True, exist_ok=True)
    panel, cross = _load()
    slopes = _slopes(panel)
    slopes.to_csv(FINAL / "country_trends.csv", index=False)

    fig1_rankings(cross)
    fig2_correlations(cross)
    fig3_layers(cross)
    fig4_clusters(cross)
    fig5_trajectories(panel, slopes)
    fig6_slopes(slopes)
    fig7_event_study()
    ev, cum = fig8_pca(cross)
    fig9_projection(panel)
    fig10_variance_shares()

    n90 = int(np.argmax(cum >= 90) + 1)
    print(f"PC1 {ev[0]:.1f}%  PC2 {ev[1]:.1f}%  components to 90%: {n90} ({cum[n90-1]:.1f}%)")
    print(f"significant slopes: {int(slopes['significant'].sum())} of {len(slopes)}")
    for f in sorted(OUT.glob('*.png')):
        print(" ", f.name)


if __name__ == "__main__":
    main()
