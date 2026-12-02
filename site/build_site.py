"""
AWPRI static-site builder

Builds awpri.aiinsocietyhub.com from the pipeline's own outputs, in the design
system of aiinsocietyhub.com / gaid.aiinsocietyhub.com (EOS/NYX monochrome,
Cormorant Garamond + Source Serif 4, glass panels. Values copied verbatim from
the gaid site, not approximated).

Nothing about the index is defined here. Labels, layers, weights, welfare
pathways, sources, regions and the scenario catalogue are all imported from the
pipeline, because the previous build kept its own copies and those copies
drifted. The dashboard ended up describing 15 variables across three
differently-named layers while the manuscript described something else.
Anything this file states about the index that is not imported is a bug.

Reads:
  data/final/panel_awpri_normalized.csv   the index
  data/final/panel_awpri_raw.csv          variables in their own units
  data/final/codebook.csv                 what each variable is
  data/final/robustness_summary.csv       46 alternative constructions
  data/final/external_validation.csv      against the WAP Animal Protection Index
  data/final/event_study.csv              the EU official-controls event study
  data/ml/projection_2030.csv             OLS trend with prediction intervals
  data/ml/clusters_<latest year>.csv      k-means groups
  data/ml/variable_contributions.csv      variance shares
  data/ml/layer_contributions_<latest year>.csv
  data/ml/change_decomposition.csv        first to latest year, per variable
  data/ml/pca_loadings.csv
  data/ml/cluster_diagnostics.json

Run:  python3 build_site.py
Output: ../awpri-site-2024-edition/  (upload the CONTENTS to the subdomain root)

The 2022 edition, which stays live while the JAAWS manuscript is under review,
was built into ../awpri-site-upload/. This build never writes there, and stops
if DIST is pointed at it.
"""

import json
import math
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parent
DIST = PIPELINE.parent / "awpri-site-2024-edition"
if DIST.name == "awpri-site-upload":
    raise SystemExit("DIST points at the live 2022 edition upload folder, which "
                     "build() deletes before writing. Not building.")
BUILD = str(int(time.time()))

sys.path.insert(0, str(PIPELINE / "src"))
from panel_config import ISO2_TO_ISO3, PANEL_COUNTRIES, PANEL_YEARS  # noqa: E402
from panel_meta import (COLS, LABELS, LAYER_COLS, LAYER_NAME,   # noqa: E402
                        LAYERS as LAYER_SPEC, PATHWAY_OF, REGIONS,
                        SOURCE_OF, SUPPORT_OF, UNIT_OF, VARIABLES,
                        WEIGHT_OF, WITHDRAWN)
from panel_assemble import SHORT_NAMES, INVERT_VARS             # noqa: E402
from policy_sim import SCENARIOS, ScenarioCalculator            # noqa: E402
from panel_did import EU_MEMBERS                                # noqa: E402

BASE_URL = "https://awpri.aiinsocietyhub.com"
MAIN_SITE = "https://aiinsocietyhub.com"
PAPER_DOI = "https://doi.org/10.48550/arXiv.2603.22356"
SITE_TITLE = "Animal Welfare and Policy Risk Index (AWPRI)"
KEYWORDS = ("Animal Welfare, Policy Risk, AWPRI, animal welfare index, "
            "animal use exposure, animal welfare governance, AI and animal "
            "welfare, animal welfare ranking")

# Short labels for the layer legend and chips. The full names come from the
# codebook; these are the abbreviations that fit in a swatch.
LAYERS = {k: v for k, v in LAYER_NAME.items()}
LAYER_VARS = LAYER_COLS
VARS = {c: (LABELS[c], next(k for k, v in LAYER_COLS.items() if c in v))
        for c in COLS}
INVERT_COLS = sorted(SHORT_NAMES[v] for v in INVERT_VARS)

# House style: counted quantities below 10 are written out in words, 10 and
# above stay numeric. Statistics, years, scale coordinates, layer and variable
# labels and table cells keep their numerals and never go through this.
_WORDS = ("zero", "one", "two", "three", "four", "five",
          "six", "seven", "eight", "nine")
_ORDINALS = ("zeroth", "first", "second", "third", "fourth", "fifth",
             "sixth", "seventh", "eighth", "ninth")


def num(n):
    """Spell out a counted quantity below 10; leave 10 and above numeric."""
    n = int(n)
    return _WORDS[n] if 0 <= n < 10 else f"{n:,}"


def Num(n):
    """num() with a capital, for the start of a sentence."""
    w = num(n)
    return w[0].upper() + w[1:]


def ordinal(n):
    """Ordinal position, in words below 10th and numeric at 10th and above."""
    n = int(n)
    if 0 <= n < 10:
        return _ORDINALS[n]
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


N_COUNTRIES = len(PANEL_COUNTRIES)
N_VARS = len(COLS)

# The 2022 edition, kept unchanged in data/published_2022_edition/, and the
# release each variable's source was read from for this build.
ED22_LAST = 2022


def release_of(col: str) -> str:
    """The source release behind one variable in this build, in words."""
    src = SOURCE_OF[col]
    if "Food Balance" in src:
        return "FAOSTAT Food Balance Sheets, released 23 November 2026"
    if "FAOLEX" in src:
        return "FAOLEX, downloaded 2 December 2026"
    if "OpenAlex" in src:
        return "OpenAlex, retrieved 2 December 2026"
    if "QCL" in src:
        return f"FAOSTAT production and population, as in the {ED22_LAST} edition"
    if "V-Dem v15" in src:
        return f"V-Dem version 15, as in the {ED22_LAST} edition"
    raise SystemExit(f"no release recorded for {col} ({src})")


# The country and benchmark the calculator opens on. The opening panel walks
# the reader through this exact case with live numbers, so the two must agree.
# assets/sim.js selects the same country; _assert_sim_defaults checks that.
SIM_OPEN_ISO2 = "VN"
SIM_OPEN_SCENARIO = "legislation_to_p75"


# ── layout (identical head/header/footer structure to the gaid build) ────────
def panel(title: str, inner: str, anchor: str | None = None) -> str:
    id_attr = f' id="{anchor}"' if anchor else ""
    return (f'<div class="glass-panel"{id_attr}><h2>{title}</h2>'
            f'<div class="divider"></div>{inner}</div>')


# Stroke icons for the bookmark rail (same visual language as the gaid rail).
# Each one sits beside the section name it belongs to, so it carries no meaning
# of its own and a screen reader announcing it would only repeat the label.
_I = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" '
      'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" '
      'focusable="false">{}</svg>')
ICONS = {
    "info":    _I.format('<circle cx="12" cy="12" r="9"/><line x1="12" y1="11" x2="12" y2="16"/>'
                         '<circle cx="12" cy="7.6" r="0.6" fill="currentColor"/>'),
    "lines":   _I.format('<line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="12" x2="14" y2="12"/>'
                         '<line x1="4" y1="17" x2="18" y2="17"/>'),
    "scatter": _I.format('<path d="M4 4v16h16"/><circle cx="9" cy="14" r="1.7"/>'
                         '<circle cx="13.5" cy="8.5" r="1.7"/><circle cx="17.5" cy="13" r="1.7"/>'),
    "globe":   _I.format('<circle cx="12" cy="12" r="9"/><path d="M3 12h18"/>'
                         '<path d="M12 3c3.2 3.6 3.2 14.4 0 18"/><path d="M12 3c-3.2 3.6-3.2 14.4 0 18"/>'),
    "trend":   _I.format('<path d="M3 17l5-6 4 3 6-8"/><path d="M3 21h18" opacity="0.4"/>'),
    "table":   _I.format('<rect x="4" y="5" width="16" height="14" rx="2"/>'
                         '<line x1="4" y1="10" x2="20" y2="10"/><line x1="10" y1="5" x2="10" y2="19"/>'),
    "gear":    _I.format('<circle cx="12" cy="12" r="3.2"/><path d="M12 3v3M12 18v3M3 12h3M18 12h3'
                         'M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M18.4 5.6l-2.1 2.1M7.7 16.3l-2.1 2.1"/>'),
    "radar":   _I.format('<polygon points="12,3 20,8.5 17,19 7,19 4,8.5"/>'
                         '<polygon points="12,8 16,10.7 14.5,15.5 9.5,15.5 8,10.7" opacity="0.5"/>'),
}


def toc(items: list[tuple[str, str, str]]) -> str:
    """The left bookmark rail (cloned from the gaid evaluations page).
    items = [(anchor, label, icon_key)]"""
    links = "".join(
        f'<a href="#{a}" title="{label}">{ICONS[icon]}<span>{label}</span></a>'
        for a, label, icon in items)
    return (f'<nav class="toc" id="page-toc" aria-label="Page contents">\n'
            f'  <button class="toc-toggle chip" aria-expanded="false">&#9776;&nbsp;Contents</button>\n'
            f'  <div class="toc-list">\n    <span class="toc-title">On this page</span>\n'
            f'    {links}\n  </div>\n</nav>')


def chart_figure(container_id: str, alt: str, caption: str, *,
                 caption_id: str = "", extra: str = "") -> str:
    """A d3 chart with a text alternative and a caption marked up as one.

    Every chart on this site is drawn into an empty container, so there is no
    image element carrying alt text for a crawler or a screen reader to read.
    The container states in words what the chart shows, and the sentence that
    already sat underneath each chart becomes the figure's caption instead of a
    loose paragraph that happens to follow it.
    """
    cid = f' id="{caption_id}"' if caption_id else ""
    return (f'<figure class="chart-figure">'
            f'<div id="{container_id}" role="img" aria-label="{alt}"></div>{extra}'
            f'<figcaption class="note"{cid}>{caption}</figcaption></figure>')


def jsonld(*blocks: dict) -> str:
    """Structured data for the search engines, one script element per block.

    Search results show a title, a description and, where a page declares what
    it holds, the fields of the thing itself. Nothing here is written by hand
    twice. Every value comes from the same panel the pages are built from.
    """
    return "".join(
        '<script type="application/ld+json">'
        + json.dumps(b, ensure_ascii=False, separators=(",", ":"))
        + "</script>\n" for b in blocks)


def _crumbs(*trail: tuple[str, str]) -> dict:
    return {"@context": "https://schema.org", "@type": "BreadcrumbList",
            "itemListElement": [
                {"@type": "ListItem", "position": i + 1, "name": name,
                 "item": url} for i, (name, url) in enumerate(trail)]}


PUBLISHER = {"@type": "Organization", "name": "AI in Society",
             "url": f"{MAIN_SITE}/"}
CREATOR = {"@type": "Person", "name": "Jason Hung",
           "affiliation": {"@type": "Organization", "name": "AI in Society"}}


def layout(title: str, description: str, body: str, *, canonical: str = "",
           active: str = "", body_attrs: str = "", ld: str = "") -> str:
    nav = "".join(
        f'<li><a href="{href}"{" class=\"active\"" if key == active else ""}>{label}</a></li>'
        for key, href, label in [("home", "/", "Dashboard"),
                                 ("rankings", "/rankings/", "Rankings"),
                                 ("forecasts", "/forecasts/", "Trends"),
                                 ("simulator", "/simulator/", "Calculator"),
                                 ("methodology", "/methodology/", "Methodology")])
    return f"""<!DOCTYPE html>
<html lang="en" class="eos">
<head>
<!-- Google tag (gtag.js) -->
<script async src="https://www.googletagmanager.com/gtag/js?id=G-ZJ38JRD4BZ"></script>
<script>
  window.dataLayer = window.dataLayer || [];
  function gtag(){{dataLayer.push(arguments);}}
  gtag('js', new Date());

  gtag('config', 'G-ZJ38JRD4BZ');
</script>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="/favicon.ico" sizes="any">
<link rel="icon" type="image/png" sizes="32x32" href="/assets/favicon-32x32.png?v={BUILD}">
<link rel="icon" type="image/png" sizes="16x16" href="/assets/favicon-16x16.png?v={BUILD}">
<link rel="apple-touch-icon" sizes="180x180" href="/assets/apple-touch-icon.png?v={BUILD}">
<link rel="manifest" href="/site.webmanifest?v={BUILD}">
<meta name="theme-color" content="#F0EBE0">
<title>{title}</title>
<meta name="description" content="{description}">
<meta name="keywords" content="{KEYWORDS}">
<link rel="canonical" href="{canonical}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{description}">
<meta property="og:type" content="website">
<meta property="og:url" content="{canonical}">
<meta property="og:site_name" content="Explore the societal impacts of AI">
<meta property="og:image" content="{BASE_URL}/assets/og-image.png?v={BUILD}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="Animal Welfare and Policy Risk Index">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{title}">
<meta name="twitter:description" content="{description}">
<meta name="twitter:image" content="{BASE_URL}/assets/og-image.png?v={BUILD}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;0,500;0,600;1,300;1,400;1,500;1,600&family=Source+Serif+4:ital,opsz,wght@0,8..60,300;0,8..60,400;0,8..60,500;0,8..60,600;1,8..60,300;1,8..60,400;1,8..60,500;1,8..60,600&display=swap" rel="stylesheet">
<link rel="stylesheet" href="/assets/style.css?v={BUILD}">
<script src="/assets/theme.js?v={BUILD}"></script>
{ld}</head>
<body{body_attrs}>
<header class="site">
  <div class="utility">
    <a class="ubar" href="{MAIN_SITE}/">Subscribe</a>
    <div class="uright">
      <span class="ubar">Global Edition</span>
      <button id="theme-toggle" title="Toggle theme">Νύξ</button>
    </div>
  </div>
  <div class="brandwrap">
    <a class="brand" href="{MAIN_SITE}/">AI <span class="brand-mid">IN</span> SOCIETY</a>
  </div>
  <nav class="top"><ul>{nav}
    <li><a href="{MAIN_SITE}/">Back to Main Site</a></li></ul></nav>
</header>
<main class="wrap">
{body}
<script src="/assets/tip.js?v={BUILD}"></script>
<script src="/assets/toc.js?v={BUILD}"></script>
</main>
<footer class="site"><div class="wrap">
  <p>Animal Welfare and Policy Risk Index (AWPRI) ·
  Working paper: <a href="{PAPER_DOI}">arXiv:2603.22356</a> ·
  part of <a href="{MAIN_SITE}/">AI in Society</a>.</p>
</div></footer>
</body>
</html>"""


def page_title_block(title: str, lede: str, byline: str | None = None) -> str:
    byline_html = f'\n  <p class="author-line">{byline}</p>' if byline else ""
    return f"""
<div class="page-title">
  <h1>{title}</h1>{byline_html}
  <p class="lede">{lede}</p>
</div>"""


# ── radar (one axis per variable: country shape + dashed panel-mean overlay) ─
def radar_svg(scores: list[float], avg: list[float], names: list[str],
              *, alt: str = "Variable risk radar") -> str:
    cx, cy, R = 150, 140, 100
    n = len(scores)

    def pt(i, r):
        a = -math.pi / 2 + 2 * math.pi * i / n
        return cx + r * math.cos(a), cy + r * math.sin(a)

    rings = "".join(
        '<polygon points="{}" class="radar-grid"/>'.format(
            " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, R * f) for i in range(n))))
        for f in (0.33, 0.66, 1.0))
    axes = "".join(
        f'<line x1="{cx}" y1="{cy}" x2="{pt(i, R)[0]:.1f}" y2="{pt(i, R)[1]:.1f}" class="radar-grid"/>'
        for i in range(n))
    labels = "".join(
        f'<text x="{pt(i, R + 13)[0]:.1f}" y="{pt(i, R + 13)[1] + 4:.1f}" font-size="11" '
        f'text-anchor="middle" class="radar-label">{i + 1}</text>'
        for i in range(n))
    shape = " ".join(f"{x:.1f},{y:.1f}" for x, y in
                     (pt(i, R * scores[i]) for i in range(n)))
    avg_shape = " ".join(f"{x:.1f},{y:.1f}" for x, y in
                         (pt(i, R * avg[i]) for i in range(n)))
    # invisible hover targets on every axis endpoint AND on the country's
    # vertex, so pointing at an edge names the variable and gives the numbers
    hover_pts = "".join(
        f'<circle class="radar-pt" cx="{pt(i, R * max(scores[i], 0.18))[0]:.1f}" '
        f'cy="{pt(i, R * max(scores[i], 0.18))[1]:.1f}" r="9" data-n="{i + 1}" '
        f'data-label="{names[i]}" data-score="{scores[i]:.3f}" data-avg="{avg[i]:.3f}"/>'
        f'<circle class="radar-pt" cx="{pt(i, R)[0]:.1f}" cy="{pt(i, R)[1]:.1f}" r="10" '
        f'data-n="{i + 1}" data-label="{names[i]}" data-score="{scores[i]:.3f}" '
        f'data-avg="{avg[i]:.3f}"/>'
        for i in range(n))
    return (f'<svg viewBox="0 0 300 285" width="300" height="285" role="img" '
            f'aria-label="{alt}"><title>{alt}</title>{rings}{axes}'
            f'<polygon points="{shape}" class="radar-shape"/>'
            f'<polygon points="{avg_shape}" class="radar-shape-avg"/>{labels}{hover_pts}</svg>')


# ── data ─────────────────────────────────────────────────────────────────────
def load_data():
    p = PIPELINE
    d = {
        "norm": pd.read_csv(p / "data/final/panel_awpri_normalized.csv"),
        "raw": pd.read_csv(p / "data/final/panel_awpri_raw.csv"),
        "codebook": pd.read_csv(p / "data/final/codebook.csv"),
        "robustness": pd.read_csv(p / "data/final/robustness_summary.csv"),
        "validation": pd.read_csv(p / "data/final/external_validation.csv"),
        "event_study": pd.read_csv(p / "data/final/event_study.csv"),
        "projection": pd.read_csv(p / "data/ml/projection_2030.csv"),
        "clusters": pd.read_csv(p / f"data/ml/clusters_{PANEL_YEARS[-1]}.csv"),
        "contrib": pd.read_csv(p / "data/ml/variable_contributions.csv"),
        "layer_contrib": pd.read_csv(
            p / f"data/ml/layer_contributions_{PANEL_YEARS[-1]}.csv"),
        "change": pd.read_csv(p / "data/ml/change_decomposition.csv"),
        "pca": pd.read_csv(p / "data/ml/pca_loadings.csv"),
        "norm_2022": pd.read_csv(
            p / "data/published_2022_edition/panel_awpri_normalized.csv"),
        "raw_2022": pd.read_csv(
            p / "data/published_2022_edition/panel_awpri_raw.csv"),
    }
    d["diagnostics"] = json.loads(
        (p / "data/ml/cluster_diagnostics.json").read_text())
    missing = [c for c in COLS if c not in d["norm"].columns]
    if missing:
        raise SystemExit(
            f"the normalised panel is missing {missing}. It was built by an "
            f"older panel_assemble; rebuild the pipeline before the site."
        )
    return d


def scenario_payload(norm, raw, latest):
    """Everything the browser needs to run a scenario without a server.

    The scenario benchmarks (a panel percentile, the best value in the panel or
    in a region) are worked out here in Python, where policy_sim already has
    them tested, and shipped as raw target values. The browser then substitutes
    the raw value, renormalises the year and averages. That renormalisation is
    not optional, because moving one country can move the min-max bounds for
    every other country, and a calculator that edits a normalised score in place
    conceals that movement.
    """
    sc = ScenarioCalculator()
    targets = {}
    for iso2 in PANEL_COUNTRIES:
        per_country = {}
        for sid, spec in SCENARIOS.items():
            moves = {}
            for col in spec["columns"]:
                target_raw, benchmark, here = sc._raw_target(
                    iso2, latest, col, spec["target"])
                if target_raw is None:
                    continue
                moves[col] = {"to": round(float(target_raw), 6),
                              "benchmark": benchmark}
            per_country[sid] = moves
        targets[iso2] = per_country

    # The distribution of within-country moves each variable has actually made,
    # downsampled to a percentile grid so the browser can say how unusual a
    # requested move would be without shipping every pair of years.
    grid = {}
    for col in COLS:
        d = sorted(sc.moves[col].tolist())
        n = len(d)
        grid[col] = [round(d[min(n - 1, int(round(q / 100 * (n - 1))))], 5)
                     for q in range(0, 101)]

    year_raw = raw[raw["year"] == latest]
    raw_now = {r["country_iso2"]: {c: float(r[c]) for c in COLS}
               for _, r in year_raw.iterrows()}
    return {
        "targets": targets,
        "move_grid": grid,
        "raw": raw_now,
        "invert": INVERT_COLS,
        "catalogue": {sid: {"label": s["label"], "means": s["means"],
                            "columns": s["columns"]}
                      for sid, s in SCENARIOS.items()},
    }


def prep(d):
    norm, raw = d["norm"], d["raw"]
    years = sorted(int(y) for y in norm["year"].unique())
    latest, first = years[-1], years[0]
    names = dict(norm[["country_iso2", "country_name"]].drop_duplicates().values)
    archetypes = dict(d["clusters"][["country_iso2", "risk_archetype"]].values)

    panel = {}
    for _, r in norm.iterrows():
        iso3 = ISO2_TO_ISO3[r["country_iso2"]]
        panel.setdefault(iso3, {})[int(r["year"])] = {
            "A": round(float(r["AWPRI_score"]), 4),
            "L1": round(float(r["L1_score"]), 4),
            "L2": round(float(r["L2_score"]), 4),
            "L3": round(float(r["L3_score"]), 4),
            "v": {c: round(float(r[c]), 4) for c in COLS},
        }

    ranks = {}
    for y in years:
        ydf = norm[norm["year"] == y].sort_values("AWPRI_score", ascending=False)
        ranks[y] = {ISO2_TO_ISO3[i2]: rank + 1
                    for rank, i2 in enumerate(ydf["country_iso2"])}

    gmeans = {y: {c: round(float(norm[norm["year"] == y][c].mean()), 4)
                  for c in COLS}
              for y in years}

    proj = {}
    for i2, g in d["projection"].groupby("country_iso2"):
        g = g.sort_values("year")
        last = g.iloc[-1]
        proj[ISO2_TO_ISO3[i2]] = {
            "years": [int(v) for v in g["year"]],
            "f": [round(float(v), 4) for v in g["projected"]],
            "lo": [round(float(v), 4) for v in g["lower_95"]],
            "hi": [round(float(v), 4) for v in g["upper_95"]],
            "slope": round(float(last["slope_per_year"]), 5),
            "p": round(float(last["slope_p"]), 4),
            "r2": round(float(last["r_squared"]), 4),
            "flat": bool(float(last["slope_p"]) >= 0.05),
        }

    countries = []
    for i2 in sorted(names):
        iso3 = ISO2_TO_ISO3[i2]
        countries.append({
            "iso2": i2, "iso3": iso3, "name": names[i2],
            "region": REGIONS[i2], "archetype": archetypes.get(i2, "unclassified"),
            "rank": ranks[latest][iso3],
            "awpri": panel[iso3][latest]["A"],
        })

    raw_all = {}
    for _, r in raw.iterrows():
        iso3 = ISO2_TO_ISO3[r["country_iso2"]]
        raw_all.setdefault(iso3, {})[int(r["year"])] = {
            c: (None if pd.isna(r[c]) else round(float(r[c]), 4)) for c in COLS}

    shares = {r["variable"]: round(float(r["variance_share"]), 4)
              for _, r in d["contrib"].iterrows()}
    layer_shares = {r["layer"]: round(float(r["variance_share"]), 4)
                    for _, r in d["layer_contrib"].iterrows()}

    va = d["validation"]
    wap = va[(va["source"] == "rebuilt") & (va["measure"] == "AWPRI_score")
             & (va["wap_grade"] == "overall_numeric")].iloc[0]

    meta = {
        "site": SITE_TITLE,
        "wap_rho": round(float(wap["rho_raw"]), 3),
        "wap_p": round(float(wap["p_raw"]), 3),
        "latest_year": latest, "first_year": first, "years": years,
        "n_countries": N_COUNTRIES, "n_vars": N_VARS,
        "layers": LAYERS,
        "layer_vars": LAYER_VARS,
        "vars": {c: {"label": LABELS[c], "layer": VARS[c][1],
                     "unit": UNIT_OF[c], "weight": round(WEIGHT_OF[c], 4),
                     "support": SUPPORT_OF[c], "share": shares.get(c),
                     "pathway": PATHWAY_OF[c]}
                 for c in COLS},
        "layer_shares": layer_shares,
        "iso2": {ISO2_TO_ISO3[i2]: i2 for i2 in PANEL_COUNTRIES},
        "countries": countries,
        "ranks": ranks,
        "global_means": gmeans,
        "k": d["diagnostics"]["k_selected"],
        "flat": {i3: p["flat"] for i3, p in proj.items()},
    }
    return meta, panel, proj, raw_all


# ── pages ────────────────────────────────────────────────────────────────────
LEDE_HOME = (f"The AWPRI compares the volume of animal "
             f"use a country carries against the governance capacity standing over "
             f"that use. Layer 1 measures animal-use exposure, Layer 2 measures the "
             f"stock of binding welfare law and the institutional conditions under "
             f"which welfare law is enforced, and Layer 3 measures how national "
             f"research effort divides between automating animal agriculture and "
             f"studying animal welfare. The index covers {N_VARS} indicators "
             f"over {N_COUNTRIES} countries and the years {PANEL_YEARS[0]} to "
             f"{PANEL_YEARS[-1]}, with "
             f"every value traceable to a named public source.")


def layer_legend():
    return ('<div class="eval-legend">'
            + "".join(f'<span class="eval-key"><span class="eval-swatch" '
                      f'style="background:rgba(var(--ink-rgb),{a})"></span>'
                      f'{k}. {LAYERS[k]} ({num(len(LAYER_VARS[k]))} variables)</span>'
                      for k, a in [("L1", 0.85), ("L2", 0.52), ("L3", 0.26)])
            + '</div>')


def dataset_ld(meta, *, country=None) -> dict:
    """The panel declared as a dataset, for the whole panel or for one country.

    Search engines index a dataset by what it measures, where and when, so the
    variables, the countries and the years are stated from the panel itself.
    A country page declares the same dataset narrowed to that country, which is
    what the page actually shows.
    """
    first, latest = meta["first_year"], meta["latest_year"]
    scope = country["name"] if country else f"{N_COUNTRIES} countries"
    url = (f"{BASE_URL}/countries/{country['iso3']}.html" if country
           else f"{BASE_URL}/")
    ld = {
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": (f"AWPRI, {country['name']}" if country
                 else "Animal Welfare and Policy Risk Index (AWPRI)"),
        "description": (
            f"Animal-use exposure, animal welfare governance capacity and AI "
            f"amplification for {scope}, {first} to {latest}, on {N_VARS} "
            f"indicators drawn from FAOSTAT, FAOLEX, V-Dem and OpenAlex. Scores "
            f"run from 0 to 1 and a higher score means greater risk."),
        "url": url,
        "identifier": PAPER_DOI,
        "license": "https://opensource.org/licenses/MIT",
        "isAccessibleForFree": True,
        "creator": CREATOR,
        "publisher": PUBLISHER,
        "temporalCoverage": f"{first}/{latest}",
        "keywords": [k.strip() for k in KEYWORDS.split(",")],
        "measurementTechnique": (
            "Min-max normalisation within year, equal weights within each of "
            "three layers, the composite being the mean of the layer scores."),
        "variableMeasured": [
            {"@type": "PropertyValue", "name": LABELS[c],
             "unitText": UNIT_OF[c], "measurementTechnique": SOURCE_OF[c]}
            for c in COLS],
        "distribution": [
            {"@type": "DataDownload", "encodingFormat": "application/json",
             "contentUrl": f"{BASE_URL}/data/panel.json",
             "name": "Normalised panel, all countries and years"},
            {"@type": "DataDownload", "encodingFormat": "application/json",
             "contentUrl": f"{BASE_URL}/data/meta.json",
             "name": "Codebook, layers, weights and country metadata"},
        ],
        "citation": PAPER_DOI,
    }
    ld["spatialCoverage"] = (
        {"@type": "Place", "name": country["name"]} if country
        else [{"@type": "Place", "name": c["name"]} for c in meta["countries"]])
    return ld


def build_home(meta, panel_data):
    latest = meta["latest_year"]
    rail = toc([("world-map", "World Map", "globe"),
                ("layer-breakdown", "Layer Score Breakdown", "lines"),
                ("risk-trajectory", f"Change since {meta['first_year']}", "trend"),
                ("top-rankings", f"Highest Risk, {latest}", "table")])

    map_panel = panel("World Map", f"""
    <div id="map-controls">
      <label><span>Index</span> <select id="index-select"></select></label>
      <label><span>Year</span> <input id="year-slider" type="range" min="0" max="0" value="0">
        <b id="year-label"></b></label>
    </div>
    {chart_figure(
        "choropleth",
        f"World map of the {N_COUNTRIES} countries scored on the Animal Welfare "
        f"and Policy Risk Index in {latest}, shaded from light to dark, where a "
        f"darker country carries a higher risk score.",
        f"""Point at a country to see the profile
    card, and click the country to open the full country page. On a touch screen, one
    tap shows the card and a second tap opens the page. A darker shade means a higher
    score. Every variable is coded so that a higher number means more animals exposed,
    weaker welfare law, worse institutional conditions for enforcing welfare law, or
    research effort tilted further towards automating animal agriculture. Scores are
    relative to the other {N_COUNTRIES - 1} countries in the
    same year, so they say where a country sits in this panel, not how much welfare
    harm occurs in absolute terms.""",
        extra='<div id="legend"></div>')}""", "world-map")

    layer_panel = panel("Layer Score Breakdown", f"""{layer_legend()}
    {chart_figure(
        "layerchart",
        f"Grouped bar chart of the three layer scores, animal-use exposure, "
        f"governance capacity and AI amplification, for each of the "
        f"{N_COUNTRIES} countries in {latest}, ordered by overall AWPRI score.",
        """Each country's three layer scores in the
    selected year, ordered by overall AWPRI. Each layer is the mean of its own
    variables, and the composite is the mean of the three layers, so a variable in
    the three-variable layer carries more weight than one in the five-variable layer.
    The exact weights are on the <a href="/methodology/#weights">methodology
    page</a>.""")}""", "layer-breakdown")

    trend_panel = panel(f"Change since {meta['first_year']}", chart_figure(
        "trendchart",
        f"Diverging bar chart of the change in each country's AWPRI score "
        f"between {meta['first_year']} and {latest}, with a filled bar for "
        f"risk worsening and an outlined bar for risk improving.",
        "", caption_id="trend-note"), "risk-trajectory")

    top = sorted(meta["countries"], key=lambda c: -c["awpri"])[:10]
    rows = "".join(
        f'<tr data-iso3="{c["iso3"]}"><td class="rank num">#{i + 1}</td>'
        f'<td><a href="/countries/{c["iso3"]}.html">{c["name"]}</a></td>'
        f'<td class="num">{c["awpri"]:.3f}</td><td>{c["archetype"]}</td></tr>'
        for i, c in enumerate(top))
    rank_panel = panel(f"Highest AWPRI Scores, {latest}", f"""
    <div class="table-scroll">
    <table class="data"><thead><tr><th class="num">Rank</th><th>Country</th>
    <th class="num">AWPRI</th><th>Group</th></tr></thead>
    <tbody>{rows}</tbody></table></div>
    <a class="cta-link" href="/rankings/">Full rankings with all three layers →</a>""",
                       "top-rankings")

    body = (page_title_block(SITE_TITLE, LEDE_HOME) + rail
            + map_panel + layer_panel + trend_panel + rank_panel
            + f'<script src="https://cdn.jsdelivr.net/npm/d3@7"></script>'
              f'<script src="/assets/app.js?v={BUILD}"></script>'
              f'<script src="/assets/profile.js?v={BUILD}"></script>')
    return layout(f"{SITE_TITLE} | AI in Society",
                  f"AWPRI measures animal-use exposure, animal welfare governance "
                  f"capacity and AI amplification across {N_COUNTRIES} countries "
                  f"({meta['first_year']}–{latest}) on {N_VARS} public indicators.",
                  body, canonical=f"{BASE_URL}/", active="home",
                  ld=jsonld(
                      dataset_ld(meta),
                      {"@context": "https://schema.org", "@type": "WebSite",
                       "name": SITE_TITLE, "alternateName": "AWPRI",
                       "url": f"{BASE_URL}/", "inLanguage": "en",
                       "publisher": PUBLISHER}))


def build_rankings(meta):
    latest = meta["latest_year"]
    layer_key = " · ".join(f"L{i} is {LAYERS[f'L{i}']}" for i in (1, 2, 3))
    inner = f"""
    <div id="map-controls" style="margin-bottom:1rem">
      <label><span>Year</span> <select id="rank-year"></select></label>
      <a class="cta-link" id="rank-download" href="#" style="margin-top:0"
         download="awpri_rankings_{latest}.csv">Download this table (CSV)</a>
    </div>
    <div class="table-scroll">
    <table class="data" id="rank-table"><thead><tr>
    <th class="num">Rank</th><th>Country</th><th class="num">AWPRI</th>
    <th class="num">L1</th><th class="num">L2</th><th class="num">L3</th>
    <th>Group</th><th class="num">2030 trend</th></tr></thead>
    <tbody></tbody></table>
    </div>
    <p class="note" style="margin-top:0.8rem">A higher score means heavier animal use,
    weaker welfare governance, or research tilted further towards automation. In the
    table, {layer_key}, and the composite is the mean of the three layer scores. The
    groups are k-means clusters of the {latest} cross-section on the three layer
    scores, with k = {meta["k"]} chosen by the silhouette criterion. The groups state
    which countries resemble each other and state nothing further. The 2030 column is
    the ordinary least squares trend through {meta["first_year"]}–{latest} extended to
    2030. Where the slope is not distinguishable from zero at the five per cent level
    the entry is marked <i>flat</i>, because in those countries the projection is the
    country's own average and carries no information about direction. Click a column
    header to sort the table, and click a country to see the profile card.</p>"""
    body = (page_title_block(SITE_TITLE,
                             f"Country rankings on the AWPRI, {meta['first_year']}–{latest}. "
                             f"All {N_COUNTRIES} panel countries.")
            + toc([("rankings", "Rankings Table", "table")])
            + f'<div class="glass-panel" id="rankings"><h2 id="rank-title">Rankings, {latest}</h2>'
              f'<div class="divider"></div>{inner}</div>'
            + f'<script src="https://cdn.jsdelivr.net/npm/d3@7"></script>'
              f'<script src="/assets/rankings.js?v={BUILD}"></script>'
              f'<script src="/assets/profile.js?v={BUILD}"></script>')
    return layout(f"Rankings | {SITE_TITLE} | AI in Society",
                  f"Full country rankings on the Animal Welfare and Policy Risk Index, "
                  f"{meta['first_year']}–{latest}, with layer scores and 2030 trends.",
                  body, canonical=f"{BASE_URL}/rankings/", active="rankings",
                  ld=jsonld(
                      _crumbs((SITE_TITLE, f"{BASE_URL}/"),
                              ("Rankings", f"{BASE_URL}/rankings/")),
                      {"@context": "https://schema.org", "@type": "ItemList",
                       "name": f"AWPRI country rankings, {latest}",
                       "description": (
                           f"The {N_COUNTRIES} panel countries ordered by their "
                           f"Animal Welfare and Policy Risk Index score in "
                           f"{latest}, where a higher score means greater risk."),
                       "numberOfItems": N_COUNTRIES,
                       "itemListOrder": "https://schema.org/ItemListOrderDescending",
                       "itemListElement": [
                           {"@type": "ListItem", "position": c["rank"],
                            "name": c["name"],
                            "url": f"{BASE_URL}/countries/{c['iso3']}.html"}
                           for c in sorted(meta["countries"],
                                           key=lambda c: c["rank"])]}))


def build_country(c, meta, panel_data, fc_data):
    latest = meta["latest_year"]
    iso3 = c["iso3"]
    d = panel_data[iso3][latest]
    hist = [panel_data[iso3][y]["A"] for y in meta["years"]]
    obs_lo, obs_hi = min(hist), max(hist)

    # The published site printed max(0.03, sd * 1.96) here and called it a 95 per
    # cent confidence interval on the score. There is no such interval to report:
    # the composite is arithmetic on 12 observed quantities, not an estimate
    # of anything, so it has no sampling distribution. What that number actually
    # described was how much the country had moved since 2010, which is worth
    # showing under its own name.
    fc = fc_data.get(iso3)
    if fc and 2030 in fc["years"]:
        i30 = fc["years"].index(2030)
        fc30 = ("flat" if fc["flat"]
                else f'{fc["f"][i30]:.3f}')
    else:
        fc30 = "–"

    chips = "".join(
        f'<div class="tone-card score-chip">{lab}<b>{val}</b></div>'
        for lab, val in [
            (f"AWPRI {latest}", f'{d["A"]:.3f}'),
            ("Rank", f'#{c["rank"]} / {N_COUNTRIES}'),
            (f'L1 · {LAYERS["L1"]}', f'{d["L1"]:.3f}'),
            (f'L2 · {LAYERS["L2"]}', f'{d["L2"]:.3f}'),
            (f'L3 · {LAYERS["L3"]}', f'{d["L3"]:.3f}'),
            (f'Range {meta["first_year"]}–{latest}', f"{obs_lo:.3f}–{obs_hi:.3f}"),
        ])

    var_keys = list(VARS)
    scores = [d["v"][v] for v in var_keys]
    avg = [meta["global_means"][latest][v] for v in var_keys]
    radar = radar_svg(scores, avg, [VARS[v][0] for v in var_keys],
                      alt=f"Radar chart of {c['name']}'s score on each of the "
                          f"{N_VARS} AWPRI variables in {latest}, drawn against "
                          f"the {N_COUNTRIES}-country mean.")
    axis_key = "".join(f'<li><b>{i + 1}</b>{VARS[v][0]}</li>'
                       for i, v in enumerate(var_keys))
    profile_panel = panel("Risk Profile", f"""
    <div class="scores">{chips}</div>
    <div class="radar-wrap">{radar}
    <p class="card-body" style="max-width:340px">Variable scores in {latest}. The solid
    shape is {c["name"]} and the dashed shape is the {N_COUNTRIES}-country mean. A
    higher score means heavier exposure, weaker governance or a stronger tilt towards
    automation. The range chip above gives the highest and the lowest composite score
    this country has recorded across {meta["first_year"]}–{latest}, which describes the
    country's own history and is not a confidence interval. Point at any vertex to see
    the variable's name and scores. The numbered key is below the chart.</p></div>
    <ol class="radar-key">{axis_key}</ol>""", "profile")

    groups = []
    for lay, lname in LAYERS.items():
        rows = ""
        for v in LAYER_VARS[lay]:
            sc = d["v"][v]
            gm = meta["global_means"][latest][v]
            m = meta["vars"][v]
            third = ("upper third" if sc > 2 / 3 else
                     "middle third" if sc > 1 / 3 else "lower third")
            rows += (f'<div class="pc-row"><span class="pc-label">{m["label"]}'
                     f'<small style="display:block;opacity:.6">panel mean {gm:.3f} · '
                     f'{third} of the panel · weight {m["weight"]:.4f} · '
                     f'{m["support"]} welfare pathway</small></span>'
                     f'<span class="pc-bar"><span style="width:{sc * 100:.1f}%"></span></span>'
                     f'<span class="pc-val">{sc:.3f}</span></div>')
        groups.append(f'<details class="mcat"{" open" if lay == "L1" else ""}>'
                      f'<summary>{lay}. {lname} '
                      f'<small>({num(len(LAYER_VARS[lay]))} variables)</small></summary>'
                      f'<div class="var-rows" style="padding:0.4rem 1.4rem 1rem">{rows}</div></details>')
    vars_panel = panel("Variable Breakdown", "".join(groups) + f"""
    <p class="note" style="margin-top:0.8rem">Each bar is this country's score on the
    0 to 1 scale, which is the country's position between the lowest and the highest
    value any of the {N_COUNTRIES} countries recorded in {latest}. A score of 1 means
    that no country in the panel stood further along that variable in that year, and
    does not mean that the underlying quantity reached any absolute maximum. The
    <b>welfare pathway</b> states how the variable connects to animal welfare. A
    <i>direct</i> variable counts animals or counts the law that covers animals. An
    <i>indirect</i> variable measures a condition under which welfare law is enforced
    or contested. An <i>assumed</i> variable is a proxy whose link to welfare outcomes
    this project asserts and has not demonstrated. The full statement for each variable
    is in the <a href="/methodology/#codebook">codebook</a>.</p>""",
                       "variables")

    # Weighted deviation decomposition. Each variable's contribution is its
    # construction weight times its distance from the panel mean that year, and
    # the 12 contributions add up exactly to the country's distance from the
    # panel's mean composite. The published site ranked raw deviations instead,
    # which put variables from different layers on the same footing even though
    # a Layer 3 variable carries 0.111 of the composite and a Layer 2 variable
    # 0.067, so the ranking was not a ranking of what moved the score.
    gm_year = meta["global_means"][latest]
    contrib = sorted(((v, meta["vars"][v]["weight"] * (d["v"][v] - gm_year[v]))
                      for v in var_keys), key=lambda t: t[1])
    total = sum(x for _, x in contrib)
    mean_awpri = sum(cc["awpri"] for cc in meta["countries"]) / N_COUNTRIES
    pulls = [t for t in contrib if t[1] < 0][:3]
    pushes = [t for t in contrib if t[1] > 0][-3:][::-1]

    def _items(rows, sign):
        return "".join(
            f'<li><b>{meta["vars"][v]["label"]}</b><small>score {d["v"][v]:.3f} '
            f'vs panel mean {gm_year[v]:.3f} · weight {meta["vars"][v]["weight"]:.4f} · '
            f'{sign}{abs(x):.4f} of the composite · {VARS[v][1]}. {LAYERS[VARS[v][1]]}'
            f'</small></li>' for v, x in rows) or "<li><small>none</small></li>"

    ds_panel = panel("What Moves This Country's Score", f"""
    <div class="split-cards">
      <div class="tone-card"><h3 class="card-title">Pushing the score up</h3>
      <ul>{_items(pushes, "+")}</ul></div>
      <div class="tone-card"><h3 class="card-title">Pulling the score down</h3>
      <ul>{_items(pulls, "−")}</ul></div>
    </div>
    <p class="note" style="margin-top:0.8rem">Each figure is the variable's weight in
    the index multiplied by its distance from the {N_COUNTRIES}-country mean in
    {latest}. Added up over all {N_VARS} variables they come to
    {total:+.4f}, which is exactly {c["name"]}'s distance from the panel's mean
    composite of {mean_awpri:.3f}. Because the weights differ between layers, a
    variable can be further from the mean than another and still move the score
    less. These figures are accounting terms and not causal estimates. The figures
    state which components of the index this country's score is made of, and do not
    state what would happen to animals if the underlying quantity changed.</p>""",
                       "drivers")

    # The chart container cannot be called "trajectory" as well as the panel it
    # sits in. Two elements shared that id, so d3.select("#trajectory") matched
    # the panel and drew the chart underneath its own caption.
    traj_panel = panel("Historical Trajectory and 2030 Trend", chart_figure(
        "traj-chart",
        f"Line chart of {c['name']}'s AWPRI score in each year from "
        f"{meta['first_year']} to {latest}, with an ordinary least squares "
        f"trend extended to 2030 and a 95 per cent prediction interval.",
        f"""The solid line is the observed AWPRI
    score, plotted at one point per year. The dashed line is an ordinary least squares
    trend fitted to those {len(meta["years"])} points and extended to 2030. The shaded
    band is the 95 per cent prediction interval around that fitted line, and is not an
    interval on the index itself. Where the slope is not distinguishable from zero
    the projection carries no information about direction and the chart says so.
    Point anywhere on the chart for year-by-year values."""), "trajectory")

    rail = toc([("profile", "Risk Profile", "radar"),
                ("variables", "Variable Breakdown", "lines"),
                ("drivers", "What Moves the Score", "scatter"),
                ("trajectory", "Trajectory and 2030 Trend", "trend")])

    tb = page_title_block(
        c["name"],
        f'Ranked <b>#{c["rank"]}</b> of {N_COUNTRIES} on the AWPRI, with a score of '
        f'<b>{d["A"]:.3f}</b> in {latest}. A higher score means heavier animal use, '
        f'weaker welfare governance, or research tilted further towards automation.',
        f'{c["region"]} · {c["archetype"]} group · {N_VARS} indicators, '
        f'{meta["first_year"]}–{latest}')
    body = (tb + rail + profile_panel + vars_panel + ds_panel + traj_panel
            + f'<script src="https://cdn.jsdelivr.net/npm/d3@7"></script>'
              f'<script src="/assets/country.js?v={BUILD}"></script>')
    return layout(f"{c['name']}, animal welfare and policy risk profile | AWPRI | AI in Society",
                  f"AWPRI profile of {c['name']}: score {d['A']:.3f}, rank "
                  f"#{c['rank']} of {N_COUNTRIES} in {latest}, with all {N_VARS} "
                  f"indicator scores and the trend to 2030.",
                  body, canonical=f"{BASE_URL}/countries/{iso3}.html",
                  body_attrs=f' data-iso3="{iso3}"',
                  ld=jsonld(
                      dataset_ld(meta, country=c),
                      _crumbs((SITE_TITLE, f"{BASE_URL}/"),
                              ("Rankings", f"{BASE_URL}/rankings/"),
                              (c["name"], f"{BASE_URL}/countries/{iso3}.html"))))


def build_forecasts(meta):
    latest = meta["latest_year"]
    flat = [c["name"] for c in meta["countries"] if meta["flat"].get(c["iso3"])]
    overlay = panel("Multi-Country Trend Overlay", f"""
    <div id="map-controls" style="margin-bottom:0.4rem">
      <label><span>Add country</span> <select id="fc-add">
        <option value="">Choose a country…</option></select></label>
    </div>
    <div class="eval-chips" id="fc-selected"></div>
    <div class="eval-chips"><button class="chip on" id="fc-ci">Prediction intervals</button></div>
    {chart_figure(
        "fc-overlay",
        f"Line chart overlaying the AWPRI trend of the selected countries from "
        f"{meta['first_year']} to 2030, with 95 per cent prediction intervals.",
        "", caption_id="fc-note")}""", "overlay")
    dumbbell = panel("2030 Projected Position", chart_figure(
        "fc-dumbbell",
        f"Dumbbell chart pairing each country's observed {latest} AWPRI score "
        f"with the value its fitted trend reaches in 2030, ordered by the 2030 "
        f"value.",
        f"""Each country carries two markers. The
    hollow circle is the observed {latest} AWPRI score and the filled diamond is the
    trend line evaluated at 2030, with a dotted connector between the two markers
    showing the direction of travel. Countries whose
    slope is not distinguishable from zero at the five per cent level are drawn
    faint, because for those countries the fitted line is flat and the diamond only
    repeats the country's own average. Of the {N_COUNTRIES} countries,
    {Num(len(flat))} are drawn faint, namely {", ".join(flat) if flat else "none"}.
    Countries are ordered
    by the 2030 value. Point at any row for the exact numbers."""), "dumbbell")
    body = (page_title_block(SITE_TITLE,
                             f"Ordinary least squares trends through the "
                             f"{meta['first_year']}–{latest} AWPRI, extended to 2030 "
                             f"with 95 per cent prediction intervals. Each country is "
                             f"observed in {len(meta['years'])} years, which is too "
                             f"short a series for a fitted ARIMA to be identified, so "
                             f"none is used.")
            + toc([("overlay", "Trend Overlay", "trend"),
                   ("dumbbell", "2030 Projected Position", "scatter")])
            + overlay + dumbbell
            + f'<script src="https://cdn.jsdelivr.net/npm/d3@7"></script>'
              f'<script src="/assets/forecasts.js?v={BUILD}"></script>'
              f'<script src="/assets/profile.js?v={BUILD}"></script>')
    return layout(f"Trends to 2030 | {SITE_TITLE} | AI in Society",
                  f"Linear trends in animal welfare and policy risk to 2030 for "
                  f"{N_COUNTRIES} countries, with prediction intervals and the "
                  f"countries whose trend is flat.",
                  body, canonical=f"{BASE_URL}/forecasts/", active="forecasts",
                  ld=jsonld(_crumbs((SITE_TITLE, f"{BASE_URL}/"),
                                    ("Trends to 2030", f"{BASE_URL}/forecasts/"))))


def _benchmark_rule(target, latest):
    """The benchmark stated as the rule the code applies, not as a slogan.

    Percentiles are given as positions on the risk scale, because that is the
    scale the pipeline works on and the one on which lower is better for every
    variable. Stating them in raw units instead is what let the two exposure
    benchmarks carry labels that said the opposite of what they did.
    """
    kind, arg = target
    if kind == "percentile":
        return (f"the {100 - arg}th percentile of the risk scale in {latest}, "
                f"which leaves the country better placed than {arg}% of the "
                f"{N_COUNTRIES} countries on that variable and no further")
    if kind == "best_in_panel":
        return (f"the lowest risk value any of the {N_COUNTRIES} countries "
                f"recorded in {latest}")
    if kind == "best_in_region":
        return (f"the lowest risk value recorded in {latest} by another country "
                f"in the same World Bank region")
    raise ValueError(kind)


def _assert_sim_defaults():
    """The opening paragraph describes the page's own default state by name.

    assets/sim.js picks the country the calculator opens on, and this module
    picks the benchmark chip and writes the worked example. If either side is
    changed alone the paragraph would describe a state the reader never sees,
    so the build stops here instead of shipping the disagreement.
    """
    js = (Path(__file__).parent / "assets" / "sim.js").read_text()
    if f'sel.value = "{SIM_OPEN_ISO2}"' not in js:
        raise SystemExit(
            f"assets/sim.js no longer opens on {SIM_OPEN_ISO2}. The worked "
            f"example in build_simulator describes that country by name. "
            f"Update SIM_OPEN_ISO2 to match sim.js, or the other way round.")
    if SIM_OPEN_SCENARIO not in SCENARIOS:
        raise SystemExit(
            f"{SIM_OPEN_SCENARIO} is not in SCENARIOS. The calculator's "
            f"opening chip and its worked example both name it.")


def build_simulator(meta):
    latest, first = meta["latest_year"], meta["first_year"]
    n_obs = N_COUNTRIES * len(meta["years"])

    # The worked example in the opening panel is the state the page opens in,
    # so it is run here against the same calculator the browser uses. Writing
    # the numbers by hand would let the paragraph and the page disagree the
    # first time the panel is rebuilt.
    _assert_sim_defaults()
    _sc = ScenarioCalculator()
    ex = _sc.run(SIM_OPEN_ISO2, [SIM_OPEN_SCENARIO], latest)
    ex_var = ex["variables_moved"][0]
    ex_l2 = ex["layers"][ex_var["layer"]]
    # run() rounds the raw values to four places while the browser is sent six,
    # and the two disagree in the third decimal on this variable. The paragraph
    # quotes what the table below it shows, so it takes the same six.
    ex_to = round(float(_sc._raw_target(
        SIM_OPEN_ISO2, latest, ex_var["variable"],
        SCENARIOS[SIM_OPEN_SCENARIO]["target"])[0]), 6)
    ex_from = round(float(ex_var["raw_before"]), 6)
    # Where the example country stands on that variable, counted from the
    # bottom of the panel, so the paragraph can place the opening figure
    # without a claim written by hand.
    _col = _sc.raw[_sc.raw["year"] == latest].sort_values(ex_var["variable"])
    ex_place = list(_col["country_iso2"]).index(SIM_OPEN_ISO2) + 1

    # Which variable each benchmark moves, and how far. The reader's first
    # question is which of the 12 variables a benchmark touches, so the answer
    # is a table built from the same SCENARIOS the chips are built from.
    def _short_level(target):
        kind, arg = target
        if kind == "percentile":
            return (f"better placed than {arg} per cent of the panel on that "
                    f"variable in {latest}, and no further")
        if kind == "best_in_panel":
            return f"the best value any country in the panel recorded in {latest}"
        if kind == "best_in_region":
            return (f"the best value recorded in {latest} within the country's "
                    f"own World Bank region")
        raise ValueError(kind)

    bench_rows = "".join(
        f'<tr><td>{s["label"]}</td>'
        f'<td>{"<br>".join(LABELS[c] for c in s["columns"])}</td>'
        f'<td>{_short_level(s["target"])}</td></tr>'
        for s in SCENARIOS.values())

    about = panel("What This Page Is For", f"""
    <p class="card-body"><b>The question this page answers.</b>
    {ex["country_name"]} scores {ex["awpri_before"]:.3f} on the AWPRI in {latest}, the
    {ordinal(ex["rank_before"])} highest risk score of the {N_COUNTRIES} countries in the
    panel. A reader who sees that number asks what is holding it up, and what would have
    to be different for it to fall. This page answers that question, for any country in
    the panel. Choose a country, choose one or more of the
    {num(len(SCENARIOS))} changes listed in the table below, and the page reports what the
    country's score would read, how far the score moved, which of the three layers the
    movement came out of, where the country would then rank, and how often any country in
    the panel has managed a change of that size since {first}.</p>

    <p class="card-body"><b>What a change on this page is, and what it is not.</b> All
    {N_COUNTRIES} countries are scored on the same {N_VARS} variables, in every year,
    before and after. No variable is removed from the index and no variable is put into
    it, and no variable is swapped for another variable. What a change does is take the
    selected country's own figure on the variables named below and set that figure to a
    level a country in this panel actually reached in {latest}. The index is then rebuilt
    from the same {N_VARS} variables it is always built from. Everything the page reports
    is the difference between the index computed on the country's observed figures and the
    index computed on that one altered figure.</p>

    <p class="card-body"><b>Which variables each change moves.</b> The left-hand column
    names the change, the middle column names the variables that change moves, and every
    variable not named in the middle column keeps the country's observed value.</p>

    <div class="table-scroll"><table class="data">
    <thead><tr><th>The change</th><th>Variables it moves</th>
    <th>Where it moves them to</th></tr></thead>
    <tbody>{bench_rows}</tbody></table></div>
    <p class="note" style="margin-top:0.8rem">Every level in the right-hand column is one
    that a country in this panel actually recorded in {latest}, so nothing put into the
    index is invented. The full rule behind each change, and the raw units it is stated
    in, are in <a href="#benchmark-details">What Each Benchmark Is</a> below.</p>

    <p class="card-body"><b>A worked example, which is the state this page opens in.</b>
    {ex["country_name"]} holds {ex_from:.3f} binding animal welfare instruments per 1,000
    indexed FAOLEX records in {latest}, the {ordinal(ex_place)} smallest stock of welfare
    law in the panel. Three-quarters of the panel stands at {ex_to:.3f} or below. Raising
    {ex["country_name"]}'s own figure on that one variable to {ex_to:.3f}, and rebuilding
    {latest} around it, takes {ex["country_name"]}'s Layer {ex_var["layer"][1:]} score
    from {ex_l2["before"]:.3f} to {ex_l2["after"]:.3f} and its overall score from
    {ex["awpri_before"]:.3f} to {ex["awpri_after"]:.3f}. The stock of welfare law is
    therefore carrying about {abs(ex["awpri_before"] - ex["awpri_after"]):.3f} of
    {ex["country_name"]}'s score, on a scale that runs from 0 to 1. Run the same exercise
    across the {num(len(SCENARIOS))} changes and the page shows which part of a country's
    risk score is the largest, and which part is closest to a level other countries have
    already reached.</p>

    <p class="card-body"><b>Why a country you did not select can still move.</b> Each
    variable is placed on the 0 to 1 scale by the lowest and the highest value present in
    the panel that year, so changing one country's figure can move that scale for
    everyone. The whole {latest} panel is therefore rebuilt, through the same code that
    produces the published index. All computation runs in the reader's own browser and no
    data is sent anywhere.</p>

    <p class="card-body"><b>This page has three limits</b>, and each limit is stated here
    so that no figure below is read for more than the figure is worth. The page does not
    estimate what a policy would achieve, because nothing in this study identifies the
    effect of a law or a programme on any of the {N_VARS} variables. The page does not
    forecast, because the arithmetic is contained entirely within {latest}. The page does
    not claim that a change is achievable. What the page reports is how often a change of
    that size has been observed between {first} and {latest}, which is a weaker statement
    than achievability.</p>

    <p class="card-body"><b>What the {N_VARS} variables are.</b> The <b>AWPRI</b> scores
    {N_COUNTRIES} countries from {first} to {latest} on three layers. Layer 1 records the
    number of farmed animals slaughtered per person, the quantity of meat supplied per
    person, the share of dietary protein drawn from animals, and the aquatic share of
    flesh supply. Layer 2 records the cumulative stock and the five-year flow of binding
    animal welfare instruments, together with rule of law, civic space and civil
    liberties, which are the institutional conditions under which animal welfare law is
    enforced and contested. Layer 3 records how a country's research output divides
    between artificial intelligence and precision agriculture on one side and animal
    welfare science on the other. Scores run from 0 to 1 and
    <b>a higher score means greater risk</b>. The AWPRI does not measure the welfare of
    animals. The AWPRI measures animal-use exposure against governance capacity, and the
    <a href="/methodology/">methodology page</a> sets out that distinction in full before
    any number is given.</p>""", "about")

    chips = "".join(
        f'<button class="chip{" on" if sid == SIM_OPEN_SCENARIO else ""}" '
        f'data-sid="{sid}" title="{s["means"]}">{s["label"]}</button>'
        for sid, s in SCENARIOS.items())
    design = panel("Choose a Country and a Change", f"""
    <div id="map-controls" style="margin-bottom:0.9rem">
      <label><span>Country</span> <select id="sim-country"></select></label>
    </div>
    <div class="eval-chips" id="policy-chips">{chips}</div>
    <p class="note" style="margin:0 0 1rem">Select a change to apply it, and select the
    same change again to remove it. More than one change can be active at once, and every
    figure below is recomputed on each selection. What each active change does to the
    selected country is printed underneath, and all {num(len(SCENARIOS))} changes are
    defined in <a href="#benchmark-details">What Each Benchmark Is</a>.</p>
    <div id="sim-selected"></div>
    <div id="sim-summary"></div>
    <p class="note" id="sim-readme" style="margin-top:0.4rem"></p>""", "simulate")

    chart = panel("The Full Panel After the Substitution", f"""
    <p class="card-body" style="margin-bottom:0.9rem">All {N_COUNTRIES} countries in
    {latest}, ordered by their observed score. The selected country is the only country
    whose inputs were changed. Any other country that moves does so because the 0 to 1
    scale is set by the lowest and the highest value present in the panel, so changing one
    country can change the scale for every country.</p>
    {chart_figure(
        "sim-chart",
        f"Dumbbell chart of all {N_COUNTRIES} countries in {latest}, pairing "
        f"each country's observed AWPRI score with its score after the "
        f"selected country's inputs are changed and the year is rebuilt.",
        "", caption_id="sim-note")}""", "trajectory")

    impacts = panel("Effect on the Layer Scores and on Each Variable Moved", f"""
    <p class="card-body" style="margin-bottom:0.9rem">The composite score is the mean of
    the three layer scores. A substitution that touches Layer 2 alone therefore moves the
    composite by one third of the change in Layer 2.</p>
    <div id="sim-layers" class="var-rows"></div>
    <p class="note" style="margin:0.8rem 0 1.4rem">The three figures on each row are the
    observed {latest} score, the score after the substitution, and the difference between
    the two. A negative difference means the composite score falls, which on this scale
    means lower risk.</p>
    <div id="sim-vars"></div>""", "impacts")

    steps = ""
    for t, c in [
        ("Step 1. Start from the raw values",
         f"""<p class="card-body">The panel holds {N_VARS} variables in their own units
         for {N_COUNTRIES} countries, such as head of animal slaughtered per person,
         kilograms of meat supplied per person, binding instruments per 1,000 indexed
         FAOLEX records, and publications per capita. The calculator starts from those raw
         values for {latest} and not from the normalised scores, which is what makes Step
         3 possible.</p>"""),
        ("Step 2. Substitute the benchmark",
         f"""<p class="card-body">A benchmark is a value that some country in the panel
         actually recorded. Each benchmark is derived on the normalised risk scale,
         because the normalised scale is the one on which a lower value means lower risk
         for every variable, and the benchmark is then converted back into the variable's
         own units so that the substituted figure is a real quantity. Where the selected
         country already stands at or beyond the benchmark, the variable is left unchanged
         and reported as already met. The calculator never moves a country backwards in
         order to meet a target.</p>"""),
        ("Step 3. Renormalise the whole year",
         f"""<p class="card-body">Every variable is rescaled to the interval [0, 1] by
         min-max normalisation <b>within {latest}</b> across all {N_COUNTRIES} countries,
         and the six protective variables are then inverted so that a higher value always
         means greater risk. This step carries the substantive consequence. Because the
         bounds are the panel's own minimum and maximum, changing one country can change
         the scale for every country, and a calculator that edited a normalised score in
         place would conceal that consequence. The panel is therefore rebuilt in full, and
         the number of other countries whose score moved is reported on every
         run.</p>"""),
        ("Step 4. Average the layers and check against the published index",
         f"""<p class="card-body">Each layer score is the mean of the variables belonging
         to that layer, and the composite score is the mean of the three layer scores, so
         a Layer 1 variable carries {1/12:.4f} of the composite, a Layer 2 variable
         {1/15:.4f}, and a Layer 3 variable {1/9:.4f}. Before any figure is displayed, the
         baseline that this page computes is compared against the published panel. Where
         the two disagree by more than 0.0005, the page states the discrepancy at the top
         instead of showing figures that differ from the rankings table without
         warning.</p>"""),
        ("How unusual a move of that size would be",
         f"""<p class="card-body">The final column of the variable table compares the
         requested move against every within-country change on that variable observed
         between {first} and {latest}, taken over all ordered pairs of years so that a
         {latest - first}-year change is counted alongside a one-year change. A reading of 0.0 per cent
         means that no country in this panel has ever moved that far on that variable.
         That share is the closest statement about feasibility the data supports. The
         share does not report whether a policy would work. The share reports whether a
         change of that size has ever occurred.</p>"""),
    ]:
        steps += (f'<details class="mcat"><summary>{t}</summary>'
                  f'<div style="padding:0 1.4rem 1rem">{c}</div></details>')
    method = panel("How the Number Is Worked Out", steps + f"""
    <p class="note" style="margin-top:1rem">The substitution, the renormalisation and the
    averaging are the same three operations, performed in the same order, that
    <code>panel_assemble.py</code> performs when building the published index. The
    benchmarks are computed by <code>policy_sim.py</code> in the pipeline and are sent to
    this page as raw target values. The full construction, the codebook for all {N_VARS}
    variables, the weights and the {n_obs} observed country-years are set out on the
    <a href="/methodology/">methodology page</a>.</p>""", "method")

    rows = ""
    for sid, s in SCENARIOS.items():
        cols = ", ".join(meta["vars"][v]["label"] for v in s["columns"])
        layers = sorted({meta["vars"][v]["layer"] for v in s["columns"]})
        rows += (f'<details class="mcat"><summary>{s["label"]}</summary>'
                 f'<div style="padding:0 1.4rem 1rem" class="card-body">'
                 f'{s["means"]}<br><br>'
                 f'The target value is {_benchmark_rule(s["target"], latest)}.<br>'
                 f'The variables moved are {cols} '
                 f'({", ".join(layers)}).<br>'
                 f'All remaining variables are left unchanged.</div></details>')
    details_p = panel("What Each Benchmark Is", f"""
    <p class="card-body" style="margin-bottom:1rem">There are {num(len(SCENARIOS))} benchmarks, and each
    benchmark is a level that exists in the observed data. Three benchmarks are panel
    percentiles, two are the lowest-risk value that any country in the panel reaches, one
    is the lowest-risk value reached within the country's own World Bank region, and two
    move an entire layer at once in order to show the arithmetic limit of that layer. No
    benchmark is a policy proposal.</p>{rows}
    <p class="note" style="margin-top:1rem">The word <i>best</i> always means the lowest
    risk on the normalised scale. For a protective variable such as rule of law the
    lowest-risk position is that variable's highest raw value, and for an exposure
    variable such as meat supply the lowest-risk position is that variable's lowest raw
    value. The conversion is performed in the pipeline so that the substituted figure
    shown in the table stands in the variable's own units.</p>""", "benchmark-details")

    if not (meta["wap_rho"] < 0 and meta["wap_p"] < 0.05):
        raise SystemExit("The composite is no longer significantly and negatively "
                         "associated with the WAP overall grade, and the simulator "
                         "page says it is. Rewrite that sentence before building.")
    wap_rho = f"{meta['wap_rho']:.3f}".replace("-", "\u2212")
    limits = panel("What These Numbers Cannot Tell You", f"""
    <ul class="prose" style="max-width:none">
    <li><b>No causal claim is made.</b> This page performs arithmetic on a published
    formula. The page reports what the AWPRI would read if an input value were different,
    and reports nothing about what would bring that value about or what would follow for
    animals.</li>
    <li><b>The score is relative and not absolute.</b> Min-max normalisation is performed
    within year and within this panel, so a value of 1 means that no country in the panel
    scored higher in that year, and does not mean that the underlying quantity reached a
    ceiling. The same substitution performed in a panel of different countries would
    return a different figure.</li>
    <li><b>A layer score moving is not a country changing.</b> When other countries shift
    in the chart, nothing has occurred in those countries. The scale beneath those
    countries has moved.</li>
    <li><b>Layer 3 rests on an assumed pathway.</b> The codebook grades all three Layer 3
    variables as <i>assumed</i>, which is to say that the AWPRI treats research effort in
    artificial intelligence and precision agriculture as bearing on welfare harm, and this
    study does not establish that the effort does bear on welfare harm. Benchmarks that
    touch Layer 3 should be read on that footing.</li>
    <li><b>The AWPRI is not validated against welfare outcomes.</b> No harmonised
    cross-national series of on-farm welfare outcomes exists for these countries and
    years. The composite score correlates negatively with the overall grade of World
    Animal Protection's Animal Protection Index (Spearman ρ = {wap_rho}, p =
    {meta['wap_p']:.3f}). The letter grades of the Animal Protection Index are converted
    to numbers so that a better grade is a higher number, and a negative correlation is
    therefore the direction expected of a risk index. The
    <a href="/methodology/#validation">methodology page</a> explains why the negative
    correlation does not show that the AWPRI tracks welfare outcomes.</li>
    </ul>""", "limits")

    body = (page_title_block(SITE_TITLE,
                             "The AWPRI compares the volume of animal use a country "
                             "carries against the governance capacity standing over "
                             "that use.")
            + toc([("about", "What This Page Is For", "info"),
                   ("simulate", "Choose a Country and a Change", "gear"),
                   ("trajectory", "The Full Panel", "trend"),
                   ("impacts", "Effect on the Layers", "lines"),
                   ("method", "How the Number Is Worked Out", "table"),
                   ("benchmark-details", "What Each Benchmark Is", "lines"),
                   ("limits", "What the Numbers Cannot Tell You", "scatter")])
            + about + design + chart + impacts + method + details_p + limits
            + f'<script src="https://cdn.jsdelivr.net/npm/d3@7"></script>'
              f'<script src="/assets/sim.js?v={BUILD}"></script>')
    return layout(f"Benchmark Calculator | {SITE_TITLE} | AI in Society",
                  f"Pick a country and see how far its AWPRI score would fall if "
                  f"its own figures on named variables reached a level another "
                  f"country in the panel already recorded, across "
                  f"{num(len(SCENARIOS))} changes and {N_COUNTRIES} countries.",
                  body, canonical=f"{BASE_URL}/simulator/", active="simulator",
                  ld=jsonld(
                      _crumbs((SITE_TITLE, f"{BASE_URL}/"),
                              ("Benchmark Calculator", f"{BASE_URL}/simulator/")),
                      {"@context": "https://schema.org", "@type": "WebApplication",
                       "name": "AWPRI Benchmark Calculator",
                       "url": f"{BASE_URL}/simulator/",
                       "applicationCategory": "ReferenceApplication",
                       "operatingSystem": "Any web browser",
                       "browserRequirements": "JavaScript",
                       "isAccessibleForFree": True,
                       "offers": {"@type": "Offer", "price": "0",
                                  "priceCurrency": "USD"},
                       "creator": CREATOR, "publisher": PUBLISHER,
                       "description": (
                           f"Sets one country's figures on named AWPRI variables "
                           f"to a level observed elsewhere in the panel, rebuilds "
                           f"the {latest} index in the browser, and reports the "
                           f"change in the score, the layer it came from, the "
                           f"change in rank, and how often a move of that size "
                           f"has been observed since {first}.")}))


def build_methodology(meta, d):
    latest, first = meta["latest_year"], meta["first_year"]
    n_obs = N_COUNTRIES * len(meta["years"])
    cb = d["codebook"]
    in_index = cb[cb["status"] == "in the index"]

    overview = panel("Overview", f"""
    <p class="card-body">The <b>AWPRI</b> places
    {N_COUNTRIES} countries, from {first} to {latest}, on three quantities that can be
    counted from public sources. The first quantity is the volume of animal use a country
    carries, measured as animals slaughtered per person, meat supplied per person, the
    animal share of dietary protein, and the aquatic share of flesh supply. The second is
    the binding animal welfare law a country has enacted, together with the institutional
    conditions under which that law is enforced and contested. The third is the division
    of a country's research effort between automating animal agriculture and studying
    animal welfare. The AWPRI is a composite of {N_VARS} indicators in three layers, and
    the composite is arithmetic throughout, so that no part of the published score is a
    model prediction.</p>
    <p class="card-body" style="margin-top:1.1rem">The index documented on this page is
    the second version of the AWPRI. The first version was submitted to the <i>Journal of
    Applied Animal Welfare Science</i> and rejected with an invitation to resubmit. The
    revision changed the measurement and not the wording. Three variables were withdrawn for having no usable
    source, two were rebuilt on documented legislation instead of a general rights index,
    one country and six years were dropped because the statistics available at the
    time did not cover them, and the second layer was renamed because the earlier name did not describe
    what the layer measured. <a href="#withdrawn">What changed and why</a> is set out
    below. Where a claim in the published paper no longer holds, this site follows the
    data and not the paper.</p>
    <p class="card-body" style="margin-top:1.1rem">The second version of the AWPRI has
    two editions. The {ED22_LAST} edition covers {N_COUNTRIES} countries from {first}
    to {ED22_LAST} and is the edition reported in the revised manuscript submitted to
    the <i>Journal of Applied Animal Welfare Science</i>. The {latest} edition,
    documented on this page, applies the same variables, weights and normalisation to
    the same {N_COUNTRIES} countries from {first} to {latest}, drawing on source
    releases retrieved up to 2 December 2026. <a href="#edition2022">What changed
    between the {ED22_LAST} edition and the {latest} edition</a> is set out
    below.</p>""",
                     "overview")

    scope = panel("What the Index Measures, and What It Does Not", f"""
    <p class="card-body">Five concepts are routinely run together in this literature, and
    the first version of this index ran the five together as well. The five are separated
    here.</p>
    <div class="cards-stack" style="margin-top:1rem">
      <div class="tone-card"><h3 class="card-title">Animal welfare</h3>
      <p class="card-body">Animal welfare is the state of an individual animal, comprising
      that animal's health, physical condition and experience. Welfare is a property of
      animals and is measured on animals, through mortality, lameness, injury, stocking
      density, stress physiology and behaviour. <b>The AWPRI does not measure animal
      welfare.</b> No comparable cross-national series of on-farm welfare outcomes exists
      for these countries and years. Had such a series existed, this index would have been
      validated against that series and not constructed.</p></div>
      <div class="tone-card"><h3 class="card-title">Welfare harm, and the populations exposed to it</h3>
      <p class="card-body">This index treats welfare harm as what befalls animals kept and
      killed for food, which is to say the conditions of confinement, transport, handling
      and slaughter. The populations counted are <b>farmed terrestrial animals</b>,
      comprising cattle, pigs, sheep, goats, poultry and the other species FAOSTAT reports
      as slaughtered, together with <b>farmed and captured aquatic animals</b>, which
      enter through the aquatic share of flesh supply. Companion animals, laboratory
      animals, wild animals and animals used in entertainment lie <b>outside the index
      entirely</b>. Nothing on this site should be read as a statement about those
      populations.</p></div>
      <div class="tone-card"><h3 class="card-title">Animal protection</h3>
      <p class="card-body">Animal protection is the law, which is to say the binding
      instruments a state has enacted covering the treatment of animals. Animal protection
      enters the index directly, through a count of instruments in the FAO's FAOLEX
      database, taken as a cumulative stock and as a five-year flow. Law is not welfare. A
      country can legislate extensively and enforce nothing, and the index cannot tell the
      two cases apart, which is why the legislation variables sit alongside rule of law
      and not on their own.</p></div>
      <div class="tone-card"><h3 class="card-title">Animal rights</h3>
      <p class="card-body">Animal rights is a moral and political position about the
      standing of animals. The first version of this index used V-Dem's
      <i>v2carig_ord</i> as an animal rights variable. That variable is not about animals.
      The variable concerns the rights of a country's civil and political groups, and the
      variable has been withdrawn. <b>Nothing in this index measures animal
      rights.</b></p></div>
      <div class="tone-card"><h3 class="card-title">Governance quality, and policy risk</h3>
      <p class="card-body">Rule of law, civic space and civil liberties measure a state's
      institutions in general and not that state's treatment of animals. These three
      variables are in the index because whether a welfare statute has any effect depends
      on whether laws are enforced at all, whether organisations can investigate and
      litigate, and whether journalists reporting on abattoirs are protected. That is a
      stated assumption about a mechanism, and each of the three variables is marked as an
      <i>indirect</i> pathway in the codebook instead of being presented as a welfare
      measurement. <b>Policy risk</b>, the last term in the index's own name, is the risk
      that the arrangements a country has in place are inadequate to the number of animals
      that country uses. The composite score is exactly that comparison of exposure
      against capacity.</p></div>
    </div>
    <p class="note" style="margin-top:1rem">A high AWPRI score therefore means the
    following, and only the following. The country uses many animals, or has little
    binding welfare law and weak conditions for enforcing that law, or directs its
    research towards automating animal agriculture and away from animal welfare, in each
    case relative to the other {N_COUNTRIES - 1} countries in the same year. A high score
    does not mean that more animals are suffering in that country, and no result on this
    site establishes that.</p>""", "scope")

    inverted_at_assembly = sorted(cb[cb["inverted_at"] == "assembly"]["label"])
    inverted_at_collection = sorted(cb[cb["inverted_at"] == "collection"]["label"])
    steps = ""
    for t, c in [
        ("Step 1. Collection",
         f"""<p class="card-body">Every variable is collected at the country-year level
         from a named public source, giving {N_COUNTRIES} countries across
         {len(meta["years"])} years, which is {n_obs} observations for each of the
         {N_VARS} variables and {n_obs * N_VARS} values in total. <b>All
         {n_obs * N_VARS} values are observed.</b> Nothing is interpolated, carried
         forward, back-cast or hand-assigned, and there is consequently no reconstructed
         subsample to exclude in a robustness check. Holding every value to an observed
         value is the reason the panel covers {N_COUNTRIES} countries and
         {len(meta["years"])} years and not more. The frame was cut back to the range over
         which every source holds data, instead of the gaps being filled.</p>"""),
        ("Step 2. Direction",
         f"""<p class="card-body">Each variable is coded so that a higher number means
         greater risk. Some variables arrive from their source already in that direction,
         such as meat supply, animal counts and AI research intensity. Others are
         inverted, and the codebook records the point at which each inversion is applied,
         because inverting in two places without recording the fact is how a sign error
         passes unnoticed. {Num(len(inverted_at_collection))} variables are inverted at
         collection and carry a <code>_risk</code> suffix in the raw file
         ({", ".join(inverted_at_collection)}). {Num(len(inverted_at_assembly))} variables
         are inverted during assembly
         ({", ".join(inverted_at_assembly)}).</p>"""),
        ("Step 3. Normalisation",
         f"""<p class="card-body">Each variable is scaled to the interval [0, 1] by
         min-max normalisation <b>within each year</b>, which is <i>(value minus the
         year's minimum) divided by (the year's maximum minus the year's minimum)</i>. A
         score is therefore a country's position among its contemporaries and not a
         position against a fixed standard. Two consequences follow, and neither
         consequence is left unstated. A score of 1 means that no country in this panel
         stood further along that variable in that year, and does not mean that the
         underlying quantity reached any absolute maximum. Because the bounds are set by
         the panel itself, adding a country, removing a country or changing a country's
         values changes the scores of every other country. That is why the
         <a href="#robustness">robustness section</a> reports what happens when each
         country is dropped in turn, and why the
         <a href="/simulator/">benchmark calculator</a> renormalises the whole panel and
         reports how many other countries moved.</p>"""),
        ("Step 4. Aggregation",
         f"""<p class="card-body">Each layer score is the mean of the normalised
         variables that belong to that layer, and the composite AWPRI score is the mean
         of the three layer scores. Because the three layers hold
         {", ".join(num(len(LAYER_VARS[k])) for k in LAYERS)} variables respectively,
         equal weight on the layers is <b>not</b> equal weight on the variables, and
         <a href="#weights">the weights table</a> gives the resulting weight carried by
         each variable. Equal weighting of the layers is a judgement and not a finding.
         The robustness section reports what the rankings do under layer weights of
         2:1:1, 1:2:1 and 1:1:2, and under weights taken from the first principal
         component of the layer scores.</p>"""),
    ]:
        steps += (f'<details class="mcat"><summary>{t}</summary>'
                  f'<div style="padding:0 1.4rem 1rem">{c}</div></details>')
    calc = panel("How the Score Is Built", steps, "calculation")

    wrows = ""
    for lay, lname in LAYERS.items():
        for i, v in enumerate(LAYER_VARS[lay]):
            m = meta["vars"][v]
            head = (f'<td rowspan="{len(LAYER_VARS[lay])}">{lay}. {lname}</td>'
                    f'<td rowspan="{len(LAYER_VARS[lay])}" class="num">1/3</td>'
                    if i == 0 else "")
            wrows += (f'<tr>{head}<td>{m["label"]}</td>'
                      f'<td class="num">1/{len(LAYER_VARS[lay])}</td>'
                      f'<td class="num">{m["weight"]:.4f}</td></tr>')
    weights = panel("Weights", f"""
    <div class="table-scroll"><table class="data">
    <thead><tr><th>Layer</th><th class="num">Layer weight</th><th>Variable</th>
    <th class="num">Within layer</th><th class="num">In the composite</th></tr></thead>
    <tbody>{wrows}</tbody></table></div>
    <p class="note" style="margin-top:0.8rem">The {N_VARS} weights sum to one, and the
    pipeline asserts that at import; if they ever stop summing to one the code refuses to
    run. A Layer 3 variable carries {1/9:.4f} of the composite and a Layer 2 variable
    {1/15:.4f}, so a variable can sit further from the panel mean than another and still
    move a country's score less. Every breakdown on this site is weighted accordingly.
    </p>""", "weights")

    cbrows = ""
    for lay, lname in LAYERS.items():
        cbrows += f'<p class="card-title" style="margin-top:1.2rem">{lay}. {lname}</p>'
        cbrows += (f'<p class="card-body" style="margin:0 0 0.6rem">'
                   f'{LAYER_SPEC[lay]["construct"]}</p>')
        for v in LAYER_VARS[lay]:
            r = in_index[in_index["column_name"] == v].iloc[0]
            m = meta["vars"][v]
            inv = ("not inverted" if r["inverted_at"] == "not inverted"
                   else f'inverted at {r["inverted_at"]}')
            cbrows += (
                f'<details class="mcat"><summary>{r["variable_id"]}. {m["label"]}'
                f' <small>({m["support"]} pathway)</small></summary>'
                f'<div style="padding:0 1.4rem 1rem" class="card-body">'
                f'<b>Column:</b> <code>{v}</code><br>'
                f'<b>Source:</b> {r["source"]}<br>'
                f'<b>How it is drawn:</b> {r["query"]}<br>'
                f'<b>Unit:</b> {r["unit"]}<br>'
                f'<b>Direction:</b> the source is {r["source_direction"]}, {inv}<br>'
                f'<b>Weight in the composite:</b> {m["weight"]:.4f}<br>'
                f'<b>Coverage:</b> {n_obs} of {n_obs} country-years observed<br>'
                f'<b>Route to welfare harm:</b> {r["welfare_pathway"]}<br>'
                f'<b>Strength of that route:</b> {r["pathway_support"]}</div></details>')
    codebook = panel("Codebook", f"""
    <p class="card-body">The codebook lists every variable in the index together with the
    source the variable comes from, the exact query used to draw the variable, the unit,
    the point at which the variable is inverted, the weight the variable carries, and the
    route by which the variable is claimed to bear on animal welfare. That last field is
    graded in three levels. <b>Direct</b> means the variable counts animals or counts the
    law that covers animals. <b>Indirect</b> means the variable measures a condition
    under which welfare law is enforced or contested. <b>Assumed</b> means the link to
    welfare outcomes is asserted by this project and has not been demonstrated. All three
    variables in Layer 3 are graded as assumed, and Layer 3 should be read on that
    footing.</p>
    {cbrows}
    <p class="note" style="margin-top:1.1rem">This table is generated from
    <code>data/final/codebook.csv</code>, which the pipeline writes from a single Python
    module. The site cannot state a label, weight, layer or source that differs from the
    one the analysis used, because it has no copy of its own to drift from. In the first
    version it did, and by the time the paper was reviewed the dashboard was describing
    15 variables in three differently-named layers while the manuscript described
    something else.</p>""", "codebook")

    by_region = {}
    for c in meta["countries"]:
        by_region.setdefault(c["region"], []).append(c["name"])
    reg_rows = "".join(
        f'<tr><td>{r}</td><td class="num">{len(v)}</td><td>{", ".join(sorted(v))}</td></tr>'
        for r, v in sorted(by_region.items()))
    panel_p = panel("The Panel and Its Coverage", f"""
    <p class="card-body">The panel holds {N_COUNTRIES} countries over the years {first}
    to {latest}, giving {n_obs} country-years with no gaps. The sources set that frame
    and the frame was not chosen for convenience, for the three reasons below.</p>
    <ul class="prose" style="max-width:none">
    <li><b>Why {first} and not earlier.</b> FAO revised the Food Balance Sheet methodology
    in 2020 and re-estimated the series only back to {first}. Splicing the old and new
    series would put a methodological break inside the panel. The published version ran
    from 2004 and did exactly that.</li>
    <li><b>Why {N_COUNTRIES} countries.</b> The first version carried Japan. The FAOSTAT
    Food Balance Sheets available when the second version was built did not cover Japan,
    Japan could not be given values for three Layer 1 variables without inventing the
    values, and Japan was dropped. The remaining {N_COUNTRIES} countries are the
    countries for which every one of the {N_VARS} variables was available in every
    year. Availability in every year is the whole selection rule, and the rule is
    applied mechanically. The Food Balance Sheets released on 23 November 2026 cover
    Japan from {first} to {latest}, and the {latest} edition keeps the
    {N_COUNTRIES} countries of the {ED22_LAST} edition so that the {ED22_LAST}
    edition and the {latest} edition differ only in years and source releases. The
    earlier
    version described its panel as countries with "documented welfare legislation
    advancement" and "substantial agricultural AI adoption" without defining either, which
    left the selection unreproducible.</li>
    <li><b>What that frame costs.</b> A span of {len(meta["years"])} years is too short for
    a fitted ARIMA to be identified, so the projections on this site are ordinary least
    squares trends. The same span also rules out the EU welfare directives with 2012 and 2013
    transposition deadlines as difference-in-differences treatments, because the panel
    opens two years before the earlier of those two deadlines. The
    <a href="#events">one event study</a> that does run uses a later instrument.</li>
    </ul>
    <div class="table-scroll" style="margin-top:1rem"><table class="data">
    <thead><tr><th>Region</th><th class="num">N</th><th>Countries</th></tr></thead>
    <tbody>{reg_rows}</tbody></table></div>
    <p class="note" style="margin-top:0.8rem">Regions are the World Bank classification,
    used unmodified. The published version used a six-region scheme of its own with no
    stated principle, which put Australia and New Zealand in an "Oceania" group of two and
    reported regional means over it.</p>""", "panel")

    contrib = d["contrib"].sort_values("variance_share", ascending=False)
    crows = "".join(
        f'<tr><td>{meta["vars"][r["variable"]]["label"]}</td><td>{r["layer"]}</td>'
        f'<td class="num">{r["construction_weight"]:.4f}</td>'
        f'<td class="num">{r["sd_across_countries"]:.3f}</td>'
        f'<td class="num">{r["variance_share"] * 100:.1f}%</td></tr>'
        for _, r in contrib.iterrows())
    lrows = "".join(
        f'<tr><td>{k}. {LAYERS[k]}</td>'
        f'<td class="num">{meta["layer_shares"][k] * 100:.1f}%</td></tr>'
        for k in LAYERS)
    top_var = meta["vars"][contrib.iloc[0]["variable"]]["label"]
    neg = contrib[contrib["variance_share"] < 0]
    if len(neg) == 0:
        neg_note = ""
    else:
        n_words = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}
        n_word = n_words.get(len(neg), str(len(neg))).lower()
        where = sorted(neg["layer"].unique())
        place = (f"All {n_word} are in the {LAYERS[where[0]].lower()} layer"
                 if len(where) == 1 and len(neg) > 1
                 else f"It is in the {LAYERS[where[0]].lower()} layer"
                 if len(neg) == 1
                 else "They are spread across layers")
        neg_note = (
            f" {n_words.get(len(neg), len(neg))} of the shares "
            f"{'is' if len(neg) == 1 else 'are'} negative, which is not an error. A "
            f"share is negative when a variable runs against the composite across "
            f"countries, so that countries scoring high on that variable tend to score low "
            f"overall. {place}, which is why the shares within that layer largely "
            f"cancel. The countries that use the most animals per person are not for "
            f"the most part the countries with the weakest governance.")
    composition = panel("What the Score Is Made Of", f"""
    <p class="card-body">The published version reported a random forest trained to predict
    AWPRI from its own {N_VARS} inputs, and read its feature importances as evidence that
    civil liberties "dominate" animal welfare risk. That model was fitting an identity.
    AWPRI is by construction an exact linear function of the normalised variables with
    known weights, so any model predicting the composite from those variables will reach
    near-perfect fit, and the feature importances describe how the algorithm split a
    deterministic function and describe nothing about animals. The random forest has been
    removed.</p>
    <p class="card-body" style="margin-top:1.1rem">What can honestly be said is how the
    variance of the composite decomposes across its inputs. For each variable the share
    is <i>w<sub>i</sub> · cov(x<sub>i</sub>, AWPRI) / var(AWPRI)</i>, and the shares sum
    to one exactly. A variable earns a large share by being both heavily weighted and
    widely spread across countries. In {latest} the largest share belongs to
    {top_var}.{neg_note}</p>
    <div class="table-scroll" style="margin-top:1rem"><table class="data">
    <thead><tr><th>Variable</th><th>Layer</th><th class="num">Weight</th>
    <th class="num">SD across countries</th><th class="num">Share of variance</th></tr></thead>
    <tbody>{crows}</tbody></table></div>
    <div class="table-scroll" style="margin-top:1.1rem"><table class="data">
    <thead><tr><th>Layer</th><th class="num">Share of variance</th></tr></thead>
    <tbody>{lrows}</tbody></table></div>
    <p class="note" style="margin-top:0.8rem">These are accounting identities, not causal
    estimates. A variable with a large share is one the composite's spread is built from;
    nothing follows about what would happen to animals if the underlying quantity
    changed. Principal components are reported in
    <code>data/ml/pca_loadings.csv</code> for anyone who wants them, and are likewise a
    description of the index's own correlation structure.</p>""", "composition")

    rb = d["robustness"]
    struct = rb[~rb["check"].str.startswith("leave out")]
    loo = rb[rb["check"].str.startswith("leave out")]
    worst = struct.loc[struct["spearman_vs_as_built"].idxmin()]
    loo_worst = loo.loc[loo["spearman_vs_as_built"].idxmin()]
    # The "What this shows" paragraph compares the normalisation checks with the
    # weighting checks and names the single variable whose removal moves the ranking
    # most. Each premise is checked here so that a rebuild cannot print a stale claim.
    norm_rb = struct[struct["check"].str.startswith(("z-score", "min-max"))]
    wt_rb = struct[struct["check"].str.startswith("layer weights")]
    var_rb = struct[struct["check"].str.startswith("without VAR_")]
    v14 = var_rb.loc[var_rb["spearman_vs_as_built"].idxmin()]
    v14_movers = [m.split() for m in v14["biggest_movers"].split(", ")]
    v14_top = [c for c, mv in v14_movers if abs(int(mv)) == int(v14["max_rank_move"])]
    if not (len(norm_rb) == 3 and len(wt_rb) == 4
            and norm_rb["spearman_vs_as_built"].min()
            > wt_rb["spearman_vs_as_built"].min()
            and norm_rb["max_rank_move"].max() < wt_rb["max_rank_move"].max()
            and "VAR_14" in v14["check"] and len(v14_top) == 1):
        raise SystemExit("The robustness paragraph no longer fits "
                         "robustness_summary.csv. Rewrite it before building.")
    v14_name = d["norm"].drop_duplicates("country_iso2").set_index(
        "country_iso2")["country_name"][v14_top[0]]
    rrows = "".join(
        f'<tr><td>{r["check"]}</td><td class="num">{r["spearman_vs_as_built"]:.4f}</td>'
        f'<td class="num">{int(r["max_rank_move"])}</td>'
        f'<td class="num">{r["mean_abs_rank_move"]:.2f}</td>'
        f'<td>{r["biggest_movers"]}</td></tr>'
        for _, r in struct.iterrows())
    robustness = panel("Robustness", f"""
    <p class="card-body">The {latest} ranking was rebuilt {len(rb)} ways, namely under
    z-scoring instead of min-max normalisation, under bounds pooled across all years
    instead of within each year, under four alternative layer weightings, dropping each
    variable in turn, dropping each layer in turn, and dropping each country in turn.
    Every rebuilt ranking is compared with the ranking as built by Spearman correlation
    of the country order.</p>
    <div class="table-scroll" style="margin-top:1rem"><table class="data">
    <thead><tr><th>Alternative construction</th><th class="num">ρ vs as built</th>
    <th class="num">Largest rank move</th><th class="num">Mean move</th>
    <th>Biggest movers</th></tr></thead>
    <tbody>{rrows}</tbody></table></div>
    <p class="card-body" style="margin-top:1.1rem"><b>What this shows.</b> The
    normalisation choice matters less than the weighting choice. The alternative
    normalisations give ρ between {norm_rb["spearman_vs_as_built"].min():.4f} and
    {norm_rb["spearman_vs_as_built"].max():.4f} and move no country more than
    {num(norm_rb["max_rank_move"].max())} places, while the alternative layer weightings
    give ρ between {wt_rb["spearman_vs_as_built"].min():.4f} and
    {wt_rb["spearman_vs_as_built"].max():.4f} and move a country as many as
    {num(wt_rb["max_rank_move"].max())} places. The weakest of all
    {len(struct)} structural checks is "{worst["check"]}" at ρ =
    {worst["spearman_vs_as_built"]:.4f}, with a largest move of
    {num(worst["max_rank_move"])} places, and dropping a whole layer changes the ranking
    substantially, as it should, since the three layers measure different things. The
    most consequential single variable is the animal welfare research base. Dropping
    that variable takes ρ down to {v14["spearman_vs_as_built"]:.4f} and moves
    {v14_name} {num(v14["max_rank_move"])} places.</p>
    <p class="card-body" style="margin-top:1.1rem"><b>Sample dependence.</b> Because the
    min-max bounds are set by the panel, every score depends on which countries are in
    the panel. The {len(loo)} leave-one-out checks measure the size of that dependence,
    and the answer is reassuring. Of the {len(loo)} countries,
    {num(int((loo["max_rank_move"] == 0).sum()))} can be removed without changing the
    order of the rest at all,
    and the worst case is {loo_worst["check"].replace("leave out ", "")}, where ρ =
    {loo_worst["spearman_vs_as_built"]:.4f} and the largest move is
    {num(int(loo_worst["max_rank_move"]))} places. The full table is in
    <code>data/final/robustness_summary.csv</code>.</p>""", "robustness")

    va = d["validation"]

    def _v(src, measure, grade):
        r = va[(va["source"] == src) & (va["measure"] == measure)
               & (va["wap_grade"] == grade)]
        return r.iloc[0] if len(r) else None

    new_o = _v("rebuilt", "AWPRI_score", "overall_numeric")
    old_o = _v("as-submitted", "AWPRI_score", "overall_numeric")
    l1_o = _v("rebuilt", "L1_score", "overall_numeric")
    l2_o = _v("rebuilt", "L2_score", "overall_numeric")
    rol = _v("rebuilt", "rule_of_law_risk", "farm_numeric")
    l1_f = _v("rebuilt", "L1_score", "farm_numeric")
    l2_f = _v("rebuilt", "L2_score", "farm_numeric")
    l3_o = _v("rebuilt", "L3_score", "overall_numeric")
    l3_f = _v("rebuilt", "L3_score", "farm_numeric")
    farm_all = va[(va["source"] == "rebuilt") & (va["wap_grade"] == "farm_numeric")]
    top_f = farm_all.loc[farm_all["rho_raw"].abs().idxmax()]
    use_f = farm_all.set_index("measure").loc[
        ["farmed_animals_per_capita", "animal_protein_share"]]

    def _p(x):
        return "p &lt; 0.001" if x < 0.001 else f"p = {x:.3f}"

    # Every claim in the two paragraphs under the table, checked against the file.
    premises = {
        "composite negative at the five per cent level":
            new_o["rho_raw"] < 0 and new_o["p_raw"] < 0.05,
        "composite just outside the five per cent level net of income":
            0.05 <= new_o["p_partial"] < 0.10,
        "earlier version not significant net of income":
            old_o["p_partial"] >= 0.05,
        "governance layer negative on both grades and net of income":
            (l2_o["rho_raw"] < 0 and l2_o["p_raw"] < 0.05 and l2_f["rho_raw"] < 0
             and l2_f["p_raw"] < 0.05 and l2_o["p_partial"] < 0.05),
        "exposure layer not negative at the five per cent level":
            not any(r["rho_raw"] < 0 and r["p_raw"] < 0.05 for r in (l1_o, l1_f)),
        "exposure layer positive on the farm grade, not net of income":
            (l1_f["rho_raw"] > 0 and l1_f["p_raw"] < 0.05
             and l1_f["p_partial"] >= 0.05
             and abs(l1_f["rho_partial_net_of_lgdp"]) < abs(l1_f["rho_raw"]) / 2),
        "slaughter and animal protein share positive on the farm grade":
            bool(((use_f["rho_raw"] > 0) & (use_f["p_raw"] < 0.05)).all()),
        "AI layer not significant on either grade":
            l3_o["p_raw"] >= 0.05 and l3_f["p_raw"] >= 0.05,
        "legislation stock the strongest farm-grade correlate, ahead of rule of law":
            (top_f["measure"] == "welfare_legislation_stock_risk"
             and abs(rol["rho_raw"]) < abs(top_f["rho_raw"])),
    }
    failed = [k for k, ok in premises.items() if not ok]
    if failed:
        raise SystemExit("The validation paragraphs no longer fit "
                         "external_validation.csv (" + "; ".join(failed) + "). "
                         "Rewrite them before building.")
    vrows = "".join(
        f'<tr><td>{lab}</td><td class="num">{r["rho_raw"]:+.3f}</td>'
        f'<td class="num">{r["p_raw"]:.3f}</td>'
        f'<td class="num">{r["rho_partial_net_of_lgdp"]:+.3f}</td>'
        f'<td class="num">{r["p_partial"]:.3f}</td></tr>'
        for lab, r in [
            ("AWPRI composite", new_o),
            (f'L1. {LAYERS["L1"]}', l1_o),
            (f'L2. {LAYERS["L2"]}', l2_o),
            (f'L3. {LAYERS["L3"]}', _v("rebuilt", "L3_score", "overall_numeric")),
            ("Rule of law (against the WAP farm-animal grade)", rol),
        ] if r is not None)
    validation = panel("External Validation", f"""
    <p class="card-body">The only cross-national benchmark that covers all
    {N_COUNTRIES} of these countries is World Animal Protection's Animal Protection
    Index, whose 2020 grades were converted to a numeric scale and correlated with the
    index. Spearman ρ is reported raw and partialling out log GDP per capita, since both
    measures are related to national income.</p>
    <div class="table-scroll" style="margin-top:1rem"><table class="data">
    <thead><tr><th>AWPRI component</th><th class="num">ρ with WAP</th><th class="num">p</th>
    <th class="num">ρ net of log GDPpc</th><th class="num">p</th></tr></thead>
    <tbody>{vrows}</tbody></table></div>
    <p class="card-body" style="margin-top:1.1rem"><b>How to read the table.</b> The
    WAP letter grades were converted so that a better grade is a higher number, and a
    negative ρ is therefore the direction expected of a risk index. The composite
    correlates negatively with the WAP overall grade (ρ = {new_o["rho_raw"]:+.3f},
    {_p(new_o["p_raw"])}). Net of income the composite's correlation is
    ρ = {new_o["rho_partial_net_of_lgdp"]:+.3f}, just outside the five per cent level
    ({_p(new_o["p_partial"])}). The earlier version of the index reported a correlation
    of ρ = {old_o["rho_raw"]:+.3f} ({_p(old_o["p_raw"])}), but the earlier version's
    correlation came from variables since withdrawn and did not survive adjustment for
    income ({_p(old_o["p_partial"])}). This site does not describe the index as
    validated.</p>
    <p class="card-body" style="margin-top:1.1rem">Of the three layers, only the
    governance capacity layer correlates negatively with the WAP grades at the five per
    cent level. WAP grades what a state has committed to on paper, and the governance
    capacity layer, which contains the FAOLEX counts of animal welfare instruments,
    correlates strongly with the WAP overall grade (ρ = {l2_o["rho_raw"]:+.3f},
    {_p(l2_o["p_raw"])}) and holds net of income
    (ρ = {l2_o["rho_partial_net_of_lgdp"]:+.3f}, {_p(l2_o["p_partial"])}). The strongest
    correlate of the WAP farm-animal grade in the whole dataset is the stock of animal
    welfare instruments in FAOLEX (ρ = {top_f["rho_raw"]:+.3f}), ahead of rule of law
    (ρ = {rol["rho_raw"]:+.3f}), which is not about animals at all. The animal-use
    exposure layer runs the other way. Countries with a better WAP farm-animal grade
    tend to slaughter more farmed animals per person and draw more of their protein
    from animals, and the animal-use exposure layer correlates positively with the WAP
    farm-animal grade (ρ = {l1_f["rho_raw"]:+.3f}, {_p(l1_f["p_raw"])}). Net of income
    the positive correlation largely disappears
    (ρ = {l1_f["rho_partial_net_of_lgdp"]:+.3f}, {_p(l1_f["p_partial"])}). The AI
    amplification layer does not correlate with either WAP grade at the five per cent
    level.</p>
    <p class="note" style="margin-top:0.8rem"><b>Still outstanding.</b> The Animal
    Protection Index is itself a measure of policy commitment, so the agreement between
    the two indices does not demonstrate that either index tracks animal outcomes.
    The validation the AWPRI needs is against inspection coverage, non-compliance rates
    and enforcement actions. The realistic source for those three quantities is the
    official controls reporting of the European Union, which covers roughly nine of
    these {N_COUNTRIES} countries. That validation has not been carried out, and no
    claim on this site rests on the AWPRI having been validated against welfare
    outcomes.</p>""",
                       "validation")

    ev = d["event_study"]
    main = ev[(ev["design"] == "2017/625, GB treated")
              & (ev["outcome"] == "composite_ex_legislation")]
    event_year = int(main.loc[main["event_time"] == 0, "year"].iloc[0])
    pre = main[main["period"] == "pre"]
    post = main[main["period"] == "post"]
    n_sig_pre = int((pre["p"] < 0.05).sum())
    n_sig_post = int((post["p"] < 0.05).sum())
    sig_sentence = (
        f"None of the {num(len(pre))} pre-period coefficients and none of the "
        f"{num(len(post))} post-period coefficients differs from zero at the five "
        f"per cent level."
        if n_sig_pre == 0 and n_sig_post == 0 else
        f"{Num(n_sig_pre)} of the {num(len(pre))} pre-period coefficients and "
        f"{num(n_sig_post)} of the {num(len(post))} post-period coefficients differ "
        f"from zero at the five per cent level.")
    events = panel("The One Event Study, and Its Limits", f"""
    <p class="card-body">The published version described its findings as
    "quasi-experimental evidence". The findings were nothing of the kind. That design
    compared groups of countries that were never assigned to any treatment, over a
    window that opened after the policies the design named had already taken effect. The
    comparison has been rebuilt around the one instrument the panel can bracket in time,
    Regulation (EU) 2017/625 on official controls, which applied from December 2019. The
    treated countries are the {num(len(EU_MEMBERS))} EU member states in the panel and
    the United Kingdom, the other {num(N_COUNTRIES - len(EU_MEMBERS) - 1)} countries
    form the comparison group, and the specification carries
    {num(len(pre))} pre-periods and {num(len(post))} post-periods around a {event_year}
    reference year.</p>
    <p class="card-body" style="margin-top:1.1rem">The outcome is the composite score
    <b>excluding the legislation variables</b>. Excluding those variables is the point of
    the specification, because leaving the legislation variables in would test whether a
    regulation changed a count of regulations, which is mechanical. The result is a null.
    {sig_sentence} Two placebo specifications are reported alongside the main
    specification in <code>data/final/event_study.csv</code>. The first placebo drops the
    United Kingdom and the second dates the event to 2020.</p>
    <p class="note" style="margin-top:0.8rem">A null over {num(len(post))} post-periods on
    {N_COUNTRIES} countries is weak evidence of anything. The null is reported because
    the alternative is to report nothing and leave the earlier causal language standing.
    The
    United Kingdom case study in the published paper was presented as showing the index
    "performs as designed"; a single country moving in an expected direction over a window
    that contains no identified intervention shows nothing of the kind, and that claim has
    been withdrawn.</p>""", "events")

    # The 2022 edition, kept unchanged in data/published_2022_edition/. Every
    # number in this panel is computed from those files and the current ones.
    shared = list(range(first, ED22_LAST + 1))
    n22 = N_COUNTRIES * len(shared)
    r_new = (d["raw"][d["raw"]["year"].isin(shared)]
             .set_index(["country_iso2", "year"]).sort_index())
    r_old = d["raw_2022"].set_index(["country_iso2", "year"]).sort_index()
    if not r_new.index.equals(r_old.index):
        raise SystemExit(f"The {ED22_LAST} edition and this build do not cover the "
                         f"same country-years from {first} to {ED22_LAST}, and the "
                         f"edition comparison assumes they do. Not building.")
    n_changed = {c: int(((r_new[c] - r_old[c]).abs() > 5e-5).sum()) for c in COLS}
    same_release = [c for c in COLS if release_of(c).endswith("edition")]
    moved_anyway = [c for c in same_release if n_changed[c]]
    if moved_anyway:
        raise SystemExit(f"{moved_anyway} use the same release in both editions and "
                         f"still changed before {ED22_LAST + 1}, which the edition "
                         f"panel says cannot happen. Find out why before building.")
    ed_rows = "".join(
        f'<tr><td>{LABELS[c]}</td><td>{release_of(c)}</td>'
        f'<td class="num">{n_changed[c]}</td></tr>' for c in COLS)

    s_new = (d["norm"][d["norm"]["year"] == ED22_LAST]
             .set_index("country_iso2")["AWPRI_score"])
    s_old = (d["norm_2022"][d["norm_2022"]["year"] == ED22_LAST]
             .set_index("country_iso2")["AWPRI_score"].reindex(s_new.index))
    ed_rho = float(s_new.rank().corr(s_old.rank()))
    pos_new = s_new.rank(ascending=False, method="min").astype(int)
    pos_old = s_old.rank(ascending=False, method="min").astype(int)
    shift = (pos_new - pos_old).abs()
    n_moved = int((shift > 0).sum())
    names = d["norm"].drop_duplicates("country_iso2").set_index(
        "country_iso2")["country_name"]
    if n_moved == 0:
        moved_sentence = (f"Every country holds the same {ED22_LAST} position in "
                          f"the {ED22_LAST} edition and the {latest} edition.")
    else:
        top = shift[shift == shift.max()].index
        parts = [f"{names[c]}, from {ordinal(pos_old[c])} to {ordinal(pos_new[c])}"
                 for c in top]
        lead = ("The largest move is " if len(parts) == 1 else
                "The largest moves are ")
        moved_sentence = (
            f"Of the {N_COUNTRIES} countries, {num(n_moved)} "
            f"{'holds' if n_moved == 1 else 'hold'} a different "
            f"{ED22_LAST} position in the {latest} edition. {lead}"
            f"{' and '.join(parts)}.")
    edition2022 = panel(f"What Changed From the {ED22_LAST} Edition", f"""
    <p class="card-body">The {ED22_LAST} edition covered {N_COUNTRIES} countries from
    {first} to {ED22_LAST}, {n22} country-years in all. The {latest} edition covers the
    same {N_COUNTRIES} countries from {first} to {latest}, {n_obs} country-years in all,
    with the same {N_VARS} variables, the same weights and the same normalisation within
    each year. The {ED22_LAST} edition is the edition reported in the revised manuscript
    submitted to the <i>Journal of Applied Animal Welfare Science</i>, and the files of
    the {ED22_LAST} edition are kept unchanged in the repository.</p>
    <p class="card-body" style="margin-top:1.1rem">The {ED22_LAST} edition was built
    from source releases retrieved on 4 and 5 August 2026. The {latest} edition reads
    newer releases of the FAOSTAT Food Balance Sheets, FAOLEX and OpenAlex, retrieved on
    2 December 2026, and the newer releases also revise values from {first} to
    {ED22_LAST}. The FAOSTAT production and population files
    and V-Dem version 15 are the same in the {ED22_LAST} edition and the {latest}
    edition. The table below counts, for each variable, how many of the {n22} values
    from {first} to {ED22_LAST} differ between the {ED22_LAST} edition and the {latest}
    edition.</p>
    <div class="table-scroll" style="margin-top:1rem"><table class="data">
    <thead><tr><th>Variable</th><th>Release used in the {latest} edition</th>
    <th class="num">Values changed, {first} to {ED22_LAST}</th></tr></thead>
    <tbody>{ed_rows}</tbody></table></div>
    <p class="card-body" style="margin-top:1.1rem">The {ED22_LAST} ranking of the
    {N_COUNTRIES} countries in the {latest} edition agrees with the {ED22_LAST} ranking
    in the {ED22_LAST} edition at Spearman ρ = {ed_rho:.3f}. {moved_sentence}</p>
    <p class="note" style="margin-top:0.8rem">Adding {ED22_LAST + 1} and {latest} also
    changes every result computed on the latest year or on the whole span. The clusters,
    the variance shares and the robustness checks on this page are computed on the
    {latest} cross-section, the trends and projections are fitted to the years from
    {first} to {latest}, and the event study has {num(len(post))} post-periods where the
    {ED22_LAST} edition had four.</p>""", "edition2022")

    wrows2 = "".join(
        f'<details class="mcat"><summary>{vid}. {w["label"]}</summary>'
        f'<div style="padding:0 1.4rem 1rem" class="card-body">{w["reason"]}</div>'
        f'</details>' for vid, w in sorted(WITHDRAWN.items()))
    withdrawn = panel("What Changed From the First Version", f"""
    <p class="card-body">The published index had 15 variables over 25
    countries and 19 years. Three variables were withdrawn outright for having no
    usable source, and those three variables are listed below.</p>
    {wrows2}
    <p class="card-body" style="margin-top:1.1rem">Four further changes were made. The
    V-Dem animal rights variable and the year-on-year change in that variable were
    withdrawn because
    <i>v2carig_ord</i> measures the rights of civil and political groups, not animals, and
    were replaced by counts of animal welfare instruments in FAOLEX as a stock and a
    five-year flow. The plant protein variable was replaced by the animal share of protein
    supply and moved into the exposure layer, since it measures how much of a diet comes
    from animals, and not any policy direction. Layer 3 was rebuilt on OpenAlex work
    counts, each count taken as a share of all OpenAlex works from the same country in
    the same year, in place of the previous mixture
    of hand-typed dictionaries and backward extrapolation. Layer 2 was renamed from
    "Policy Trajectory" to "{LAYERS["L2"]}", because the layer holds a cross-section of
    institutional conditions in a given year, and calling a level a trajectory invited
    the reading that a rising Layer 2 score meant policy was improving. Where this site
    shows a trajectory, the word means the ordinary least squares trend of the composite
    score over time, and the page says so at the point where the trend is shown.</p>
    <p class="note" style="margin-top:0.8rem">The headline claims of the published paper
    do not all survive. The claim that governance dominates risk rested on the random
    forest described <a href="#composition">above</a>. The 51.6 per cent first principal
    component, the k = 4 archetypes and the ARIMA forecasts were all computed on the
    15-variable panel and are not carried forward. Current figures are on this site
    and in the repository, and the arXiv paper describes the first version.</p>""",
                      "withdrawn")

    src_rows = ""
    for src, g in in_index.groupby("source"):
        yrs = f"{first}–{latest}"
        src_rows += (f'<tr><td>{src}</td><td class="num">{len(g)}</td>'
                     f'<td>{", ".join(sorted(g["label"]))}</td><td>{yrs}</td></tr>')
    sources = panel("Data Sources", f"""
    <div class="table-scroll"><table class="data">
    <thead><tr><th>Source</th><th class="num">Variables</th><th>Which</th>
    <th>Coverage used</th></tr></thead><tbody>{src_rows}</tbody></table></div>
    <p class="note" style="margin-top:0.8rem">Google Trends and PATSTAT/LENS appeared in
    the published version's source table and supply nothing to this index; the variables
    they were said to support have been withdrawn. V-Dem is used under CC BY 4.0; FAOSTAT
    and FAOLEX are open access; OpenAlex is CC0. The assembly code, the codebook and every
    panel file are in the repository, and the panel can be rebuilt end to end from the
    raw sources.</p>""", "sources")

    citation = panel("Citation", f"""
    <a class="tone-card" href="{PAPER_DOI}" style="display:block"
       title="Open the AWPRI working paper on arXiv"><p class="card-body">Hung, J.
    (2026). <i>Animal Welfare and Policy Risk Index (AWPRI): An AI/ML-driven
    prototype.</i> {PAPER_DOI}</p>
    <span class="cta-link">Open the paper on arXiv →</span></a>
    <p class="note" style="margin-top:0.8rem">That paper describes the first version of
    the index. The construction documented on this page is the revision, and where the two
    disagree this page is current.</p>""", "citation")

    body = (page_title_block(SITE_TITLE,
                             f"How the AWPRI is built, "
                             f"what the index measures and what the index does not "
                             f"measure, the codebook for all {N_VARS} variables, the "
                             f"weights, {len(d['robustness'])} robustness checks, and "
                             f"the outcome of testing the index against an external "
                             f"benchmark.")
            + toc([("overview", "Overview", "info"),
                   ("scope", "What the Index Measures", "info"),
                   ("calculation", "How the Score Is Built", "gear"),
                   ("weights", "Weights", "lines"),
                   ("codebook", "Codebook", "table"),
                   ("panel", "The Panel", "globe"),
                   ("composition", "What the Score Is Made Of", "scatter"),
                   ("robustness", "Robustness", "radar"),
                   ("validation", "External Validation", "trend"),
                   ("edition2022", f"The {ED22_LAST} Edition", "info"),
                   ("withdrawn", "What Changed", "info")])
            + overview + scope + calc + weights + codebook + panel_p + composition
            + robustness + validation + events + edition2022 + withdrawn + sources
            + citation)
    return layout(f"Methodology | {SITE_TITLE} | AI in Society",
                  f"How the AWPRI is built. {N_VARS} variables in three layers, min-max "
                  f"normalisation within year, a full codebook, "
                  f"{len(d['robustness'])} robustness checks, and external validation "
                  f"against the WAP Animal Protection Index.",
                  body, canonical=f"{BASE_URL}/methodology/", active="methodology",
                  ld=jsonld(
                      _crumbs((SITE_TITLE, f"{BASE_URL}/"),
                              ("Methodology", f"{BASE_URL}/methodology/")),
                      {"@context": "https://schema.org", "@type": "TechArticle",
                       "headline": f"How the {SITE_TITLE} is built",
                       "url": f"{BASE_URL}/methodology/",
                       "inLanguage": "en",
                       "author": CREATOR, "publisher": PUBLISHER,
                       "citation": PAPER_DOI,
                       "license": "https://opensource.org/licenses/MIT",
                       "about": {"@type": "Dataset", "name": SITE_TITLE,
                                 "url": f"{BASE_URL}/"},
                       "description": (
                           f"The construction of the AWPRI. {N_VARS} variables in "
                           f"three layers, min-max normalisation within year, the "
                           f"full codebook with sources and units, "
                           f"{len(d['robustness'])} robustness checks, and "
                           f"external validation against the World Animal "
                           f"Protection Animal Protection Index.")}))


# ── icons + og image (monochrome paw on EOS ground) ──────────────────────────
def make_icons(assets: Path):
    from PIL import Image, ImageDraw, ImageFont

    BGC, INK = (240, 235, 224, 255), (20, 20, 20, 255)

    def paw(size: int) -> Image.Image:
        img = Image.new("RGBA", (size, size), BGC)
        d = ImageDraw.Draw(img)
        s = size / 100.0
        # main pad
        d.ellipse([30 * s, 45 * s, 70 * s, 82 * s], fill=INK)
        # four toes
        for cx, cy, r in [(26, 34, 10), (43, 24, 10), (60, 24, 10), (76, 34, 10)]:
            d.ellipse([(cx - r) * s, (cy - r) * s, (cx + r) * s, (cy + r) * s], fill=INK)
        return img

    for name, px in [("favicon-16x16.png", 16), ("favicon-32x32.png", 32),
                     ("apple-touch-icon.png", 180), ("icon-192.png", 192),
                     ("icon-512.png", 512)]:
        paw(max(px, 64)).resize((px, px), Image.LANCZOS).save(assets / name)
    paw(64).resize((32, 32), Image.LANCZOS).save(
        assets / "favicon.ico", sizes=[(16, 16), (32, 32)])

    # og-image
    og = Image.new("RGBA", (1200, 630), BGC)
    d = ImageDraw.Draw(og)
    georgia = "/System/Library/Fonts/Supplemental/Georgia.ttf"
    italic = "/System/Library/Fonts/Supplemental/Georgia Italic.ttf"
    f_big = ImageFont.truetype(georgia, 150)
    f_mid = ImageFont.truetype(italic, 34)
    f_sml = ImageFont.truetype(georgia, 24)
    for i, (txt, f, y) in enumerate([("AWPRI", f_big, 190),
                                     ("Animal Welfare & Policy Risk Index", f_mid, 370),
                                     ("awpri.aiinsocietyhub.com  ·  part of AI in Society", f_sml, 440)]):
        w = d.textlength(txt, font=f)
        d.text(((1200 - w) / 2, y), txt, font=f, fill=INK)
    pw = paw(100).resize((72, 72), Image.LANCZOS)
    og.paste(pw, (int((1200 - 72) / 2), 70), pw)
    og.save(assets / "og-image.png")


# ── assemble ─────────────────────────────────────────────────────────────────
HTACCESS = """# Clean URLs: the server serves rankings/index.html at /rankings/ automatically.
# These rules 301-redirect legacy .html paths to the clean URLs.
Options +FollowSymLinks
RewriteEngine On

# /index.html -> /
RewriteCond %{THE_REQUEST} \\s/+index\\.html[\\s?] [NC]
RewriteRule ^index\\.html$ / [R=301,L]

# legacy page URLs -> clean directory URLs
RewriteRule ^rankings\\.html$ /rankings/ [R=301,L]
RewriteRule ^forecasts\\.html$ /forecasts/ [R=301,L]
RewriteRule ^simulator\\.html$ /simulator/ [R=301,L]
RewriteRule ^methodology\\.html$ /methodology/ [R=301,L]

# "dashboard" alias -> home (the dashboard IS the landing page)
RewriteRule ^dashboard/?$ / [R=301,L]
"""


def _assert_world_geometry():
    """No country may cover half the globe.

    A polygon whose ring runs the wrong way round is read on the sphere as
    everything except itself. It then paints across the whole map, and every
    country drawn before it loses its hover and its click, while looking
    perfectly normal because the unscored fill is almost transparent. Bermuda
    arrived in that state and cost Argentina and Australia their profile
    cards. This is a port of the spherical area d3 computes in the browser, so
    a replacement map file is checked here before it can ship.
    """
    quarter_pi, tau = math.pi / 4, 2 * math.pi

    def ring_sum(ring):
        total = lam0 = cos0 = sin0 = 0.0
        for j, pt in enumerate(ring):
            lam = math.radians(pt[0])
            phi = math.radians(pt[1]) / 2 + quarter_pi
            c, s = math.cos(phi), math.sin(phi)
            if j:
                delta = lam - lam0
                sign = 1.0 if delta >= 0 else -1.0
                adj = sign * delta
                k = sin0 * s
                total += math.atan2(k * sign * math.sin(adj),
                                    cos0 * c + k * math.cos(adj))
            lam0, cos0, sin0 = lam, c, s
        return total

    def area(poly):
        s = sum(ring_sum(r) for r in poly)
        return 2 * (s if s >= 0 else tau + s)

    world = json.loads((HERE / "assets" / "world.geo.json").read_text())
    inverted = []
    for f in world["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        if any(area(p) > math.pi for p in polys):
            inverted.append(f["id"])
    if inverted:
        raise SystemExit(
            f"assets/world.geo.json: {', '.join(inverted)} covers more than "
            f"half the globe, so the ring is wound the wrong way round. Reverse "
            f"the ring, or the countries drawn before it lose their hover.")


def build():
    _assert_world_geometry()
    d = load_data()
    meta, panel_data, fc_data, raw_all = prep(d)
    scen = scenario_payload(d["norm"], d["raw"], meta["latest_year"])

    if DIST.exists():
        shutil.rmtree(DIST)
    (DIST / "countries").mkdir(parents=True)
    shutil.copytree(HERE / "assets", DIST / "assets")
    make_icons(DIST / "assets")
    shutil.copy(DIST / "assets" / "favicon.ico", DIST / "favicon.ico")

    (DIST / "data").mkdir()
    for name, obj in [("meta.json", meta), ("panel.json", panel_data),
                      ("forecasts.json", fc_data), ("scenarios.json", scen),
                      ("raw.json", raw_all)]:
        (DIST / "data" / name).write_text(json.dumps(obj, ensure_ascii=False))

    # The analytical files themselves, so the numbers on the pages can be checked
    # against the pipeline's own output without cloning the repository.
    (DIST / "data" / "csv").mkdir()
    for src in ["data/final/panel_awpri_normalized.csv", "data/final/panel_awpri_raw.csv",
                "data/final/codebook.csv", "data/final/robustness_summary.csv",
                "data/final/external_validation.csv", "data/final/event_study.csv",
                "data/ml/projection_2030.csv", "data/ml/variable_contributions.csv",
                "data/ml/change_decomposition.csv"]:
        shutil.copy(PIPELINE / src, DIST / "data" / "csv" / Path(src).name)

    (DIST / "index.html").write_text(build_home(meta, panel_data))
    for page, builder in [("rankings", build_rankings), ("forecasts", build_forecasts),
                          ("simulator", build_simulator)]:
        (DIST / page).mkdir()
        (DIST / page / "index.html").write_text(builder(meta))
    (DIST / "methodology").mkdir()
    (DIST / "methodology" / "index.html").write_text(build_methodology(meta, d))

    urls = [f"{BASE_URL}/", f"{BASE_URL}/rankings/", f"{BASE_URL}/forecasts/",
            f"{BASE_URL}/simulator/", f"{BASE_URL}/methodology/"]
    for c in meta["countries"]:
        (DIST / "countries" / f"{c['iso3']}.html").write_text(
            build_country(c, meta, panel_data, fc_data))
        urls.append(f"{BASE_URL}/countries/{c['iso3']}.html")

    (DIST / ".htaccess").write_text(HTACCESS)
    (DIST / "site.webmanifest").write_text(json.dumps({
        "name": SITE_TITLE,
        "short_name": "AWPRI",
        "description": f"Animal Welfare and Policy Risk Index. Animal-use exposure, "
                       f"welfare governance capacity and AI amplification across "
                       f"{N_COUNTRIES} countries, {meta['first_year']}–"
                       f"{meta['latest_year']}.",
        "start_url": "/",
        "display": "browser",
        "background_color": "#F0EBE0",
        "theme_color": "#F0EBE0",
        "icons": [
            {"src": "/assets/icon-192.png", "sizes": "192x192", "type": "image/png"},
            {"src": "/assets/icon-512.png", "sizes": "512x512", "type": "image/png"},
        ],
    }, indent=2))
    (DIST / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"<url><loc>{u}</loc></url>\n" for u in urls) + "</urlset>\n")
    (DIST / "robots.txt").write_text(
        f"User-agent: *\nAllow: /\nSitemap: {BASE_URL}/sitemap.xml\n")

    n_pages = len(list(DIST.rglob("*.html")))
    size_mb = sum(p.stat().st_size for p in DIST.rglob("*") if p.is_file()) / 1e6
    print(f"Built {n_pages} pages, {len(urls)} sitemap URLs, "
          f"{size_mb:.1f} MB → {DIST}")


if __name__ == "__main__":
    build()
