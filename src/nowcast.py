"""
AWPRI — the country profile the dashboard and the paper both read from

Given a country and a year this returns everything said about that country in
one place: its index value, where it sits in the panel, which variables put it
there, and what an extrapolation of its own trend implies for 2030.

What changed, and why
---------------------
The version this replaces did three things the review was right to object to.

It reported a confidence interval around the index value, computed as 1.96
times the country's own standard deviation over the panel window. AWPRI is an
arithmetic function of 12 observed quantities; there is no estimator and
therefore no sampling distribution to put an interval around. What that number
actually described was how much the country had moved since 2010, which is a
different thing entirely and is now reported under its own name. The 2030
figures do carry an interval, because those come from a fitted trend and the
interval is the trend's own prediction interval.

It ranked "key risk drivers" by how far each variable sat above the panel mean,
unweighted. Layer 2 holds five variables and Layer 3 holds three, so a Layer 3
variable moves the index by 0.111 per unit and a Layer 2 variable by 0.067. An
unweighted ranking therefore over-states Layer 2 and under-states Layer 3, and
the published claim that one variable was the "dominant risk driver" came out
of exactly this arithmetic. Drivers are now weighted, and the weighted
contributions sum to the country's distance from the panel mean exactly, which
the code asserts.

It carried its own copies of the variable labels and layer names, which is how
the dashboard came to describe a different index from the manuscript. Labels,
layers, weights, welfare pathways and regions now come from panel_meta.

Usage:
    from src.nowcast import Nowcaster
    nc = Nowcaster()
    print(nc.nowcast("VN"))
"""

import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import NAMES, PANEL_YEARS
from panel_meta import (COLS, LABELS, LAYER_OF, LAYER_NAME, LAYER_COLS,
                        SUPPORT_OF, PATHWAY_OF, WEIGHT_OF, REGIONS)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NORM_PATH = os.path.join(BASE_DIR, "data", "final", "panel_awpri_normalized.csv")
RAW_PATH = os.path.join(BASE_DIR, "data", "final", "panel_awpri_raw.csv")
ML_DIR = os.path.join(BASE_DIR, "data", "ml")
CLUSTER_PATH = os.path.join(ML_DIR, f"clusters_{PANEL_YEARS[-1]}.csv")
DIAG_PATH = os.path.join(ML_DIR, "cluster_diagnostics.json")
PROJECTION_PATH = os.path.join(ML_DIR, "projection_2030.csv")
CONTRIB_PATH = os.path.join(ML_DIR, "variable_contributions.csv")

# What the k-means labels are allowed to be called. The clustering picks k by
# silhouette and panel_ml names the groups from their rank, so these are the
# names that can arrive; anything else means panel_ml changed and this did not.
TIER_STYLE = {
    "higher risk":  ("#c0392b", "the higher-risk group"),
    "lower risk":   ("#2e7d32", "the lower-risk group"),
    "middle":       ("#f39c12", "the middle group"),
    "highest risk": ("#8e2b20", "the highest-risk group"),
    "high risk":    ("#c0392b", "the high-risk group"),
    "upper middle": ("#e67e22", "the upper-middle group"),
    "lower middle": ("#f1c40f", "the lower-middle group"),
    "low risk":     ("#43a047", "the low-risk group"),
    "lowest risk":  ("#1b5e20", "the lowest-risk group"),
}

# The index value is a position in the panel, not an absolute quantity, and the
# wording has to say so or a reader takes 0.7 to mean 70 per cent of some
# maximum harm. Thirds of the within-year distribution, named as thirds.
def panel_third(v):
    return ("upper third of the panel" if v > 2 / 3 else
            "middle third of the panel" if v > 1 / 3 else
            "lower third of the panel")


class Nowcaster:
    def __init__(self):
        self.norm = pd.read_csv(NORM_PATH)
        self.raw = pd.read_csv(RAW_PATH)
        self.clusters = pd.read_csv(CLUSTER_PATH)
        self.projection = pd.read_csv(PROJECTION_PATH)
        self.contrib = pd.read_csv(CONTRIB_PATH)
        with open(DIAG_PATH) as fh:
            self.diagnostics = json.load(fh)

        missing = [c for c in COLS if c not in self.norm.columns]
        if missing:
            raise SystemExit(
                f"the normalised panel is missing {missing}; it was built by an "
                f"older version of panel_assemble and nothing downstream will be "
                f"right until it is rebuilt"
            )
        self.latest_year = int(self.norm["year"].max())
        self.countries = sorted(self.norm["country_iso2"].unique())

    # ── the pieces ───────────────────────────────────────────────────────────

    def _decompose(self, row, year_df):
        """Split a country's distance from the panel mean across the 12.

        contribution_i = w_i * (x_i - mean_i), and because AWPRI is exactly the
        weighted sum of the 12, these sum to AWPRI - mean(AWPRI) with no
        residual. That identity is what makes it safe to call these drivers.
        """
        out = {}
        for col in COLS:
            mean = float(year_df[col].mean())
            value = float(row[col])
            out[col] = {
                "value": round(value, 4),
                "panel_mean": round(mean, 4),
                "weight": round(WEIGHT_OF[col], 4),
                "contribution": round(WEIGHT_OF[col] * (value - mean), 4),
                "raw": self._raw_value(row["country_iso2"], int(row["year"]), col),
                "label": LABELS[col],
                "layer": LAYER_OF[col],
                "layer_name": LAYER_NAME[LAYER_OF[col]],
                "pathway": PATHWAY_OF[col],
                "pathway_support": SUPPORT_OF[col],
                "position": panel_third(value),
            }
        total = sum(WEIGHT_OF[c] * (float(row[c]) - float(year_df[c].mean()))
                    for c in COLS)
        gap = float(row["AWPRI_score"]) - float(year_df["AWPRI_score"].mean())
        # The panel is stored at four decimal places, so the identity closes to
        # rounding and not exactly. Anything past 5e-4 is a real disagreement
        # between the weights here and the ones the assembly used.
        if abs(total - gap) > 5e-4:
            raise SystemExit(
                f"decomposition does not close for {row['country_iso2']}: the "
                f"12 contributions sum to {total:.6f} and the gap from the "
                f"panel mean is {gap:.6f}"
            )
        return out

    def _raw_value(self, iso2, year, col):
        """The variable in its own units, for the tooltip that says what it is."""
        hit = self.raw[(self.raw["country_iso2"] == iso2) &
                       (self.raw["year"] == year)]
        if hit.empty or col not in hit.columns:
            return None
        v = hit.iloc[0][col]
        return None if pd.isna(v) else round(float(v), 4)

    def _projection(self, iso2):
        rows = self.projection[self.projection["country_iso2"] == iso2]
        if rows.empty:
            return None
        end = rows[rows["year"] == rows["year"].max()].iloc[0]
        significant = float(end["slope_p"]) < 0.05
        return {
            "year": int(end["year"]),
            "projected": round(float(end["projected"]), 4),
            "lower_95": round(float(end["lower_95"]), 4),
            "upper_95": round(float(end["upper_95"]), 4),
            "slope_per_year": round(float(end["slope_per_year"]), 5),
            "slope_p": round(float(end["slope_p"]), 4),
            "r_squared": round(float(end["r_squared"]), 4),
            "method": str(end["method"]),
            "distinguishable_from_flat": significant,
            "reading": (
                "the fitted trend is distinguishable from no trend at the five "
                "per cent level" if significant else
                "the fitted trend is not distinguishable from no trend, so the "
                "the interval and not the central line is the result"
            ),
        }

    def _observed_range(self, iso2):
        """How far the country has actually moved over the panel window.

        This is what the published version mislabelled a confidence interval.
        """
        hist = self.norm[self.norm["country_iso2"] == iso2].sort_values("year")
        s = hist["AWPRI_score"].astype(float)
        return {
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "first_year": int(hist["year"].min()),
            "last_year": int(hist["year"].max()),
            "change": round(float(s.iloc[-1] - s.iloc[0]), 4),
        }

    # ── the profile ──────────────────────────────────────────────────────────

    def nowcast(self, iso2, year=None):
        iso2 = iso2.upper()
        year = self.latest_year if year is None else int(year)

        hit = self.norm[(self.norm["country_iso2"] == iso2) &
                        (self.norm["year"] == year)]
        if hit.empty:
            return {"error": f"no row for {iso2} in {year}; the panel covers "
                             f"{len(self.countries)} countries over "
                             f"{min(PANEL_YEARS)}-{max(PANEL_YEARS)}"}
        row = hit.iloc[0]

        year_df = self.norm[self.norm["year"] == year].sort_values(
            "AWPRI_score", ascending=False).reset_index(drop=True)
        n = len(year_df)
        rank = int(year_df.index[year_df["country_iso2"] == iso2][0]) + 1

        region = REGIONS[iso2]
        peers = [c for c, r in REGIONS.items() if r == region]
        region_df = year_df[year_df["country_iso2"].isin(peers)]

        variables = self._decompose(row, year_df)
        ordered = sorted(variables.items(),
                         key=lambda kv: kv[1]["contribution"], reverse=True)
        raises = [v for v in ordered if v[1]["contribution"] > 0][:3]
        lowers = [v for v in reversed(ordered) if v[1]["contribution"] < 0][:3]

        layers = {}
        for lab, cols in LAYER_COLS.items():
            score = float(row[f"{lab}_score"])
            # A country sitting at 1.0 on a variable is the worst in the panel
            # that year and cannot register further deterioration on it. China
            # is at the ceiling on four of the five governance variables, which
            # is a real limit on what the index can say about it.
            ceiling = [c for c in cols if float(row[c]) >= 0.9999]
            layers[lab] = {
                "name": LAYER_NAME[lab],
                "score": round(score, 4),
                "panel_mean": round(float(year_df[f"{lab}_score"].mean()), 4),
                "contribution": round(sum(variables[c]["contribution"]
                                          for c in cols), 4),
                "n_variables": len(cols),
                "at_panel_ceiling": ceiling,
            }

        cluster = self.clusters[self.clusters["country_iso2"] == iso2]
        archetype = (str(cluster.iloc[0]["risk_archetype"])
                     if not cluster.empty else None)
        if archetype is not None and archetype not in TIER_STYLE:
            raise SystemExit(
                f"panel_ml labelled a cluster '{archetype}', which this module "
                f"has no styling for; the two have drifted apart again"
            )
        colour, phrase = TIER_STYLE.get(archetype, ("#9e9e9e", "unclassified"))

        hist = self.norm[self.norm["country_iso2"] == iso2].sort_values("year")

        return {
            "country_iso2": iso2,
            "country_name": NAMES.get(iso2, iso2),
            "year": year,
            "region": region,
            "awpri_score": round(float(row["AWPRI_score"]), 4),
            "rank": rank,
            "n_countries": n,
            "rank_reading": f"{rank} of {n} on exposure and governance risk, "
                            f"highest first",
            "panel_mean": round(float(year_df["AWPRI_score"].mean()), 4),
            "region_mean": round(float(region_df["AWPRI_score"].mean()), 4),
            "n_in_region": len(region_df),
            "observed_range": self._observed_range(iso2),
            "layer_scores": layers,
            "cluster": {
                "archetype": archetype,
                "phrase": phrase,
                "colour": colour,
                "k": self.diagnostics["k_selected"],
                "basis": "k-means on the three layer scores in "
                         f"{self.latest_year}, k chosen by silhouette",
            },
            "variables": variables,
            "raises_score": [
                {"variable": c, "label": d["label"], "layer": d["layer"],
                 "contribution": d["contribution"]} for c, d in raises
            ],
            "lowers_score": [
                {"variable": c, "label": d["label"], "layer": d["layer"],
                 "contribution": d["contribution"]} for c, d in lowers
            ],
            "trajectory": {int(r["year"]): round(float(r["AWPRI_score"]), 4)
                           for _, r in hist.iterrows()},
            "projection": self._projection(iso2),
            "caveat": (
                "AWPRI is a composite of animal-use exposure and governance "
                "capacity. A high value means many animals are used under weak "
                "governance, not that a country's welfare outcomes have been "
                "measured. Values are min-max positions within the panel year, "
                "so they move when the panel changes and are not comparable to "
                "an absolute scale."
            ),
        }

    def compare(self, iso2_list, year=None):
        rows = []
        for iso2 in iso2_list:
            r = self.nowcast(iso2, year)
            if "error" in r:
                continue
            rows.append({
                "country": r["country_name"],
                "iso2": r["country_iso2"],
                "region": r["region"],
                "AWPRI": r["awpri_score"],
                "rank": r["rank"],
                "group": r["cluster"]["archetype"],
                "L1": r["layer_scores"]["L1"]["score"],
                "L2": r["layer_scores"]["L2"]["score"],
                "L3": r["layer_scores"]["L3"]["score"],
                "2030": r["projection"]["projected"] if r["projection"] else None,
            })
        return pd.DataFrame(rows)

    def table(self, year=None):
        """The whole panel for one year, which is what the site's table needs."""
        return self.compare(self.countries, year).sort_values(
            "AWPRI", ascending=False).reset_index(drop=True)


def main():
    nc = Nowcaster()
    print(f"{len(nc.countries)} countries, {min(PANEL_YEARS)}-{max(PANEL_YEARS)}, "
          f"latest {nc.latest_year}\n")

    r = nc.nowcast("VN")
    print(f"{r['country_name']}  {r['awpri_score']}  "
          f"rank {r['rank']}/{r['n_countries']}  "
          f"panel mean {r['panel_mean']}  {r['cluster']['phrase']}")
    o = r["observed_range"]
    print(f"observed {o['first_year']}-{o['last_year']}: {o['min']} to "
          f"{o['max']}, net {o['change']:+.4f}")
    for lab, d in r["layer_scores"].items():
        print(f"  {lab} {d['name']:22s} {d['score']:.4f} "
              f"(panel {d['panel_mean']:.4f}, contributes "
              f"{d['contribution']:+.4f})")

    print("\nraises the score above the panel mean")
    for d in r["raises_score"]:
        print(f"  +{d['contribution']:.4f}  {d['label']} [{d['layer']}]")
    print("lowers it")
    for d in r["lowers_score"]:
        print(f"  {d['contribution']:+.4f}  {d['label']} [{d['layer']}]")

    p = r["projection"]
    print(f"\n{p['year']}: {p['projected']} [{p['lower_95']}, {p['upper_95']}]  "
          f"slope {p['slope_per_year']:+.5f}/yr p={p['slope_p']:.3f}")
    print(f"  {p['reading']}")

    print("\n" + nc.compare(["CN", "VN", "GB", "SE"]).to_string(index=False))
    print("\nfull panel")
    print(nc.table().to_string(index=False))


if __name__ == "__main__":
    main()
