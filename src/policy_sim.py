"""
AWPRI — the scenario calculator

What this does, and what it deliberately does not do
----------------------------------------------------
It answers one question exactly: if a country's value on some variable were X
instead of what it is, what would the index be? That is arithmetic on a
published formula, and it is verifiable line by line.

It does not estimate what any policy would achieve. The version this replaces
did claim that, through a table of multipliers: adopting an AI governance
framework multiplied one variable by 0.50, strengthening rule of law multiplied
another by 0.70, and each policy carried a cost of "Medium" and a feasibility of
"High". None of those numbers came from anywhere. They were not estimated, cited
or bounded, and a reader had no way of telling that from the dashboard, which
displayed them beside real data. Nothing in this study identifies the effect of
a policy on any of the 12 variables, so nothing here asserts one.

What replaces the multipliers is benchmarking against the panel itself. A
scenario says "move this country to the level the 75th percentile of
the panel already has", or "to the level of the best performer in its own
region". Those are observed quantities. The size of the move is then compared
with the distribution of moves countries have actually made on that variable
between 2010 and 2022, which is the closest thing to a feasibility statement
this data can support: not whether a policy would work, but whether a change of
that size has ever happened.

Why the whole panel is rebuilt for every scenario
-------------------------------------------------
The index is min-max normalised within each year, so a country's position
depends on the range the panel spans. Moving one country can move the bounds,
which moves everybody. The old simulator ignored this and edited the country's
normalised value in place, which silently assumed the country was neither the
minimum nor the maximum on any variable it touched. Here the scenario is
applied to the raw value, the year is renormalised from scratch through the same
function panel_assemble uses, and the result reports how far the other
23 countries moved as well. When that number is not zero it is not a
bug; it is the sample dependence the review asked about, visible in the one
place a reader is most likely to notice it.

Usage:
    from src.policy_sim import ScenarioCalculator
    sc = ScenarioCalculator()
    print(sc.run("VN", ["legislation_to_p75"]))
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import NAMES
from panel_assemble import SHORT_NAMES, INVERT_VARS
from panel_meta import (COLS, LABELS, LAYER_OF, LAYER_NAME, LAYER_COLS,
                        WEIGHT_OF, UNIT_OF, REGIONS)
from panel_robustness import score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "final", "panel_awpri_raw.csv")
NORM_PATH = os.path.join(BASE_DIR, "data", "final", "panel_awpri_normalized.csv")

REPORT_YEAR = 2022
INVERT_COLS = {SHORT_NAMES[v] for v in INVERT_VARS}

LEG_STOCK = SHORT_NAMES["VAR_03"]
LEG_FLOW = SHORT_NAMES["VAR_06"]
RULE_OF_LAW = SHORT_NAMES["VAR_04"]
CIVIC = SHORT_NAMES["VAR_09"]
LIBERTIES = SHORT_NAMES["VAR_10"]
AW_RESEARCH = SHORT_NAMES["VAR_14"]
MEAT = SHORT_NAMES["VAR_05"]
PROTEIN = SHORT_NAMES["VAR_07"]

GOVERNANCE = LAYER_COLS["L2"]

# Every scenario is a benchmark that exists in the data. `target` names where the
# country is being moved to; `columns` says which variables move. Nothing here
# asserts that any instrument produces the move.
SCENARIOS = {
    "legislation_to_p75": {
        "label": "Welfare legislation stock at the panel's upper quartile",
        "columns": [LEG_STOCK],
        "target": ("percentile", 75),
        "means": "The country's cumulative stock of binding animal welfare "
                 "instruments, per 1,000 indexed FAOLEX records, reaches the "
                 "level that three-quarters of the panel already stands at or "
                 "below.",
    },
    "legislation_flow_to_p75": {
        "label": "Five-year legislative flow at the panel's upper quartile",
        "columns": [LEG_FLOW],
        "target": ("percentile", 75),
        "means": "The country enacts new binding instruments over five years at "
                 "the rate the panel's upper quartile already manages. The flow "
                 "variable is a rate and the stock variable is an accumulation, "
                 "so this benchmark states a pace of legislating and does not "
                 "state a quantity of accumulated law.",
    },
    "legislation_to_panel_best": {
        "label": "Welfare legislation stock at the panel maximum",
        "columns": [LEG_STOCK],
        "target": ("best_in_panel", None),
        "means": "The country matches whichever country holds the densest stock "
                 "of binding instruments in the panel that year. This benchmark "
                 "is the upper bound on what the legislation variable can "
                 "contribute.",
    },
    "governance_to_regional_best": {
        "label": "Governance conditions at the regional best",
        "columns": [RULE_OF_LAW, CIVIC, LIBERTIES],
        "target": ("best_in_region", None),
        "means": "Rule of law, civic space and civil liberties reach the "
                 "strongest level observed in the country's own World Bank "
                 "region that year. Rule of law, civic space and civil "
                 "liberties are conditions under which welfare law is enforced "
                 "and contested, and are not welfare measures in themselves. "
                 "The codebook records that pathway as indirect.",
    },
    "governance_layer_to_panel_best": {
        "label": "Whole governance layer at the panel best",
        "columns": GOVERNANCE,
        "target": ("best_in_panel", None),
        "means": "All five governance variables reach the strongest value any "
                 "country in the panel reaches. That combination is the "
                 "arithmetic ceiling of the layer, and is included to show how "
                 "much of the index the governance layer can account for. The "
                 "combination is not offered as a policy proposal.",
    },
    "welfare_research_to_p75": {
        "label": "Animal welfare research base at the panel's upper quartile",
        "columns": [AW_RESEARCH],
        "target": ("percentile", 75),
        "means": "Animal welfare publications per capita reach the panel's "
                 "upper quartile. The codebook records this pathway as assumed, "
                 "because the index treats a larger welfare research base as "
                 "offsetting agricultural automation and this study does not "
                 "establish that the research base has that effect.",
    },
    "consumption_to_p25": {
        "label": "Meat supply and animal protein share down to the panel's "
                 "75th percentile",
        "columns": [MEAT, PROTEIN],
        "target": ("percentile", 25),
        "means": "Meat supply per person and the animal share of protein "
                 "supply fall to the level that three-quarters of the panel "
                 "already stands at or below, which leaves the country better "
                 "placed than a quarter of the panel and no further. This "
                 "benchmark is the smallest of the exposure benchmarks, and it "
                 "applies only to countries currently above that level. FAO "
                 "Food Balance Sheets measure supply and not consumption, so "
                 "the benchmark states what enters the food system.",
    },
    "exposure_to_p25": {
        "label": "Whole exposure layer down to the panel's 75th percentile",
        "columns": LAYER_COLS["L1"],
        "target": ("percentile", 25),
        "means": "All four exposure variables fall to the level that "
                 "three-quarters of the panel already stands at or below, "
                 "meaning fewer animals slaughtered per person, less meat and "
                 "less animal protein in supply, and a smaller aquatic share of "
                 "flesh supply. The country is then better placed than a "
                 "quarter of the panel on exposure, and is not in the lower "
                 "quartile of the panel.",
    },
}


class ScenarioCalculator:
    def __init__(self):
        self.raw = pd.read_csv(RAW_PATH)
        self.published = pd.read_csv(NORM_PATH)
        self.countries = sorted(self.raw["country_iso2"].unique())

        # Rebuild the published index from raw before doing anything, so a
        # scenario is never compared against a baseline this file computed a
        # different way from the one the paper reports.
        self.base = score(self.raw, COLS)
        gap = self._max_gap(self.base, self.published)
        if gap > 5e-4:
            raise SystemExit(
                f"the rebuild does not reproduce the published index (largest "
                f"difference {gap:.6f}); every scenario below would be measured "
                f"against the wrong baseline"
            )
        self.moves = self._observed_moves()

    @staticmethod
    def _max_gap(a, b):
        m = a.merge(b, on=["country_iso2", "year"], suffixes=("_new", "_old"))
        return float((m["AWPRI_score_new"] - m["AWPRI_score_old"]).abs().max())

    def _observed_moves(self):
        """Every within-country change on every variable, 2010 to 2022.

        The distribution of these is what a scenario's required move is compared
        against. Changes are taken on the normalised scale so they are in the
        same units as the move being asked for.
        """
        n = self.base.sort_values(["country_iso2", "year"])
        out = {}
        for col in COLS:
            deltas = []
            for _, g in n.groupby("country_iso2"):
                s = g[col].to_numpy(dtype=float)
                # Every ordered pair of years, so a 13-year move counts as
                # well as a one-year move; the scenario is not on a fixed clock.
                for i in range(len(s)):
                    for j in range(i + 1, len(s)):
                        deltas.append(s[j] - s[i])
            out[col] = np.array(deltas, dtype=float)
        return out

    # ── turning a benchmark into a raw target ────────────────────────────────

    def _raw_target(self, iso2, year, col, target):
        """Where the benchmark sits, in the variable's own units.

        Benchmarks are stated on the normalised risk scale, because that is the
        scale on which "lower is better" is true for every variable. They are
        converted back to raw units here so the year can be renormalised
        honestly, which is the whole point of doing it this way.
        """
        year_raw = self.raw[self.raw["year"] == year]
        norm_year = self.base[self.base["year"] == year]
        kind, arg = target

        if kind == "percentile":
            # arg is the percentile of the panel to move to, stated so that a
            # higher number is a better position. On the risk scale that is the
            # (100 - arg)th percentile.
            want = float(np.percentile(norm_year[col].to_numpy(float),
                                       100 - arg))
            # Stated as a position, not as a percentile of the raw variable.
            # "panel 25th percentile" was ambiguous and read as the opposite of
            # what it does: for meat supply it is the 25th percentile of
            # performance, which is the 75th percentile of supply.
            benchmark = f"better than {arg}% of the panel"
        elif kind == "best_in_panel":
            want = float(norm_year[col].min())
            who = norm_year.loc[norm_year[col].idxmin(), "country_iso2"]
            benchmark = f"panel best ({NAMES.get(who, who)})"
        elif kind == "best_in_region":
            peers = [c for c in self.countries
                     if REGIONS[c] == REGIONS[iso2] and c != iso2]
            sub = norm_year[norm_year["country_iso2"].isin(peers)]
            if sub.empty:
                return None, None, None
            want = float(sub[col].min())
            who = sub.loc[sub[col].idxmin(), "country_iso2"]
            benchmark = f"regional best ({NAMES.get(who, who)})"
        else:
            raise ValueError(f"unknown benchmark {kind}")

        here = float(norm_year.loc[norm_year["country_iso2"] == iso2,
                                   col].iloc[0])
        if want >= here:
            # The country is already at or past the benchmark. Nothing moves,
            # and saying so is more useful than quietly moving it backwards.
            return None, benchmark, here

        lo, hi = float(year_raw[col].min()), float(year_raw[col].max())
        if hi == lo:
            return None, benchmark, here
        # Undo the normalisation, and the inversion where there is one.
        frac = (1 - want) if col in INVERT_COLS else want
        return lo + frac * (hi - lo), benchmark, here

    # ── the calculation ──────────────────────────────────────────────────────

    def run(self, iso2, scenario_ids, year=REPORT_YEAR):
        iso2 = iso2.upper()
        if iso2 not in self.countries:
            return {"error": f"{iso2} is not in the panel"}
        unknown = [s for s in scenario_ids if s not in SCENARIOS]
        if unknown:
            return {"error": f"unknown scenario {unknown}; available: "
                             f"{sorted(SCENARIOS)}"}

        raw = self.raw.copy()
        mask = (raw["country_iso2"] == iso2) & (raw["year"] == year)
        applied, skipped = [], []

        for sid in scenario_ids:
            spec = SCENARIOS[sid]
            for col in spec["columns"]:
                target_raw, benchmark, here = self._raw_target(
                    iso2, year, col, spec["target"])
                if target_raw is None:
                    skipped.append({
                        "scenario": sid, "variable": col, "label": LABELS[col],
                        "benchmark": benchmark,
                        "reason": "already at or better than the benchmark",
                    })
                    continue
                before_raw = float(raw.loc[mask, col].iloc[0])
                raw.loc[mask, col] = target_raw
                applied.append({
                    "scenario": sid, "variable": col, "label": LABELS[col],
                    "layer": LAYER_OF[col],
                    "benchmark": benchmark,
                    "raw_before": round(before_raw, 4),
                    "raw_after": round(target_raw, 4),
                    "unit": UNIT_OF[col],
                    "normalised_before": round(here, 4),
                })

        after = score(raw, COLS)
        base_year = self.base[self.base["year"] == year].set_index("country_iso2")
        new_year = after[after["year"] == year].set_index("country_iso2")

        for a in applied:
            col = a["variable"]
            a["normalised_after"] = round(float(new_year.loc[iso2, col]), 4)
            move = a["normalised_after"] - a["normalised_before"]
            a["normalised_move"] = round(move, 4)
            a["index_effect"] = round(WEIGHT_OF[col] * move, 4)
            d = self.moves[col]
            # Share of observed within-country moves at least this large in the
            # same direction. Small means nobody in the panel has done it.
            comparable = (d <= move).mean() if move < 0 else (d >= move).mean()
            a["observed_moves_at_least_this_large"] = round(float(comparable), 4)
            a["largest_observed_move"] = round(
                float(d.min() if move < 0 else d.max()), 4)

        base_rank = base_year["AWPRI_score"].rank(ascending=False,
                                                  method="min")
        new_rank = new_year["AWPRI_score"].rank(ascending=False, method="min")

        others = [c for c in self.countries if c != iso2]
        spill = (new_year.loc[others, "AWPRI_score"] -
                 base_year.loc[others, "AWPRI_score"]).abs()

        layers = {}
        for lab in LAYER_COLS:
            b = float(base_year.loc[iso2, f"{lab}_score"])
            n_ = float(new_year.loc[iso2, f"{lab}_score"])
            layers[lab] = {"name": LAYER_NAME[lab], "before": round(b, 4),
                           "after": round(n_, 4), "change": round(n_ - b, 4)}

        before = float(base_year.loc[iso2, "AWPRI_score"])
        after_v = float(new_year.loc[iso2, "AWPRI_score"])

        return {
            "country_iso2": iso2,
            "country_name": NAMES.get(iso2, iso2),
            "region": REGIONS[iso2],
            "year": year,
            "scenarios": [{"id": s, "label": SCENARIOS[s]["label"],
                           "means": SCENARIOS[s]["means"]}
                          for s in scenario_ids],
            "awpri_before": round(before, 4),
            "awpri_after": round(after_v, 4),
            "awpri_change": round(after_v - before, 4),
            "rank_before": int(base_rank.loc[iso2]),
            "rank_after": int(new_rank.loc[iso2]),
            "layers": layers,
            "variables_moved": applied,
            "variables_skipped": skipped,
            "spillover": {
                "largest_other_country_move": round(float(spill.max()), 4),
                "countries_moved": int((spill > 5e-4).sum()),
                "note": "Min-max bounds are set by the panel, so moving one "
                        "country can move the scale for the rest. A non-zero "
                        "figure here is the index's sample dependence, not an "
                        "effect of the scenario on those countries.",
            },
            "caveat": (
                "This is arithmetic on the index, not a forecast. It shows what "
                "AWPRI would read if the country's measured values matched the "
                "stated benchmark. It does not say that any policy would move "
                "them there, how long that would take, or what would happen to "
                "the animals. The observed-move figures say only how often a "
                "change of that size appears anywhere in the 2010-2022 panel."
            ),
        }

    def catalogue(self):
        rows = []
        for sid, s in SCENARIOS.items():
            kind, arg = s["target"]
            rows.append({
                "id": sid,
                "label": s["label"],
                "moves": ", ".join(LABELS[c] for c in s["columns"]),
                "layer": ", ".join(sorted({LAYER_OF[c] for c in s["columns"]})),
                "benchmark": f"{kind} {arg}" if arg else kind,
            })
        return pd.DataFrame(rows)


def main():
    sc = ScenarioCalculator()
    print("scenarios\n")
    print(sc.catalogue().to_string(index=False))

    for iso2, ids in [("VN", ["legislation_to_p75"]),
                      ("CN", ["governance_layer_to_panel_best"]),
                      ("US", ["exposure_to_p25", "welfare_research_to_p75"])]:
        r = sc.run(iso2, ids)
        print(f"\n{'=' * 74}\n{r['country_name']}  "
              f"{', '.join(s['id'] for s in r['scenarios'])}")
        print(f"AWPRI {r['awpri_before']} -> {r['awpri_after']} "
              f"({r['awpri_change']:+.4f}), rank {r['rank_before']} -> "
              f"{r['rank_after']} of {len(sc.countries)}")
        for lab, d in r["layers"].items():
            if abs(d["change"]) > 1e-4:
                print(f"  {lab} {d['name']:22s} {d['before']:.4f} -> "
                      f"{d['after']:.4f} ({d['change']:+.4f})")
        for a in r["variables_moved"]:
            print(f"  {a['label']}")
            print(f"    to {a['benchmark']}: {a['raw_before']} -> "
                  f"{a['raw_after']} {a['unit']}")
            print(f"    normalised {a['normalised_before']:.4f} -> "
                  f"{a['normalised_after']:.4f}, index effect "
                  f"{a['index_effect']:+.4f}")
            print(f"    {a['observed_moves_at_least_this_large']:.1%} of "
                  f"observed country moves on this variable are at least this "
                  f"large; the largest ever seen is "
                  f"{a['largest_observed_move']:+.4f}")
        for s in r["variables_skipped"]:
            print(f"  {s['label']}: {s['reason']} ({s['benchmark']})")
        sp = r["spillover"]
        print(f"  other countries: {sp['countries_moved']} moved, largest "
              f"{sp['largest_other_country_move']:.4f}")


if __name__ == "__main__":
    main()
