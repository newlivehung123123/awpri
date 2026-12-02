# AWPRI, the Animal Welfare and Policy Risk Index

The AWPRI compares the volume of animal use a country carries against the governance
capacity standing over that use. It covers 12 indicators across 24 countries and the
years 2010 to 2024, and every value in it comes from a named public source.

**Live index.** https://awpri.aiinsocietyhub.com

**Working paper.** arXiv:2603.22356

## What the index measures

Every variable is coded so that a higher number means more animals exposed, weaker
welfare law, worse institutional conditions for enforcing welfare law, or research
effort tilted further towards automating animal agriculture. Scores are relative to
the other 23 countries in the same year, so they say where a country sits in this
panel and not how much welfare harm occurs in absolute terms.

| Layer | Variables | What it measures |
|---|---|---|
| L1, animal-use exposure | 4 | How many animals a country's food system uses, and of what kind |
| L2, governance capacity | 5 | The stock of binding welfare law and the institutional conditions under which welfare law is enforced |
| L3, AI amplification | 3 | How national research effort divides between automating animal agriculture and studying animal welfare |

Each layer is the mean of its own variables and the composite is the mean of the three
layers, so a variable in the three-variable layer carries more weight than one in the
five-variable layer. Variables are min-max normalised within each year. The full
codebook, with the query behind every series, is in `data/final/codebook.csv` and on
the methodology page of the site.

## The panel

| | |
|---|---|
| Countries | 24 |
| Years | 2010 to 2024 (15 years) |
| Country-years | 360 |
| Variables | 12 |
| Observed values | 4,320 |
| Imputed values | 0 |

**Data sources.** FAOSTAT (Crops and Livestock Products, Food Balance Sheets,
Macro-Statistics, Population), FAOLEX, V-Dem v15, OpenAlex.

## What the analysis finds

- China holds the highest score in 2024 at 0.699, followed by Vietnam at 0.611 and
  India at 0.566.
- Clustering the three layer scores selects two groups, not three. The silhouette
  score at k = 2 is 0.459 against 0.438 at k = 3.
- The composite correlates negatively with the overall grade of the World Animal
  Protection Animal Protection Index (Spearman rho = -0.427, p = 0.037, n = 24).
  A better WAP grade is coded as a higher number, so a negative rho is the direction
  expected of a risk index. Of the three layers, only the governance capacity layer
  correlates negatively with the WAP grade at the five per cent level
  (rho = -0.790, p < 0.001). The WAP grades and the FAOLEX legislation counts in the
  governance capacity layer both measure animal welfare law, so the agreement between
  the AWPRI and the WAP index does not show that either index tracks animal outcomes.
- The ranking was rebuilt 46 ways. Of the 46 rebuilt rankings, 29 keep a rank
  correlation above 0.98 with the index as built. The lowest rank correlation, 0.783,
  comes from dropping the governance capacity layer, and the choice of layer weights
  moves the ranking more than the choice of normalisation.

## The 2022 edition

The 2022 edition covered the same 24 countries from 2010 to 2022, 312 country-years
in all, and is the edition reported in the revised manuscript under review at the
*Journal of Applied Animal Welfare Science*. The 2024 edition adds 2023 and 2024 and
reads newer releases of the FAOSTAT Food Balance Sheets, FAOLEX and OpenAlex, and
those releases also revise some values from 2010 to 2022. The files of the 2022
edition are kept unchanged under `data/published_2022_edition/`, and the methodology
page of the site counts, variable by variable, how many 2010 to 2022 values the
newer releases changed.

## What changed from the first version

The first version scored 25 countries over 2004 to 2022 on 15 variables. That is the
version in the arXiv paper and in the manuscript the *Journal of Applied Animal
Welfare Science* rejected. Its panel files are kept under `data/published_v1/` so the
comparison claims on the methodology page can be checked, and they are not the
dataset anything here is built on.

Three variables were withdrawn outright. Public concern was constant across the
panel, the AI governance framework variable was a formula and not a measurement, and
livestock AI patent intensity could not be reconstructed from a public source. Two
more were rebuilt on a different source, so a variable name that appears in both
places does not necessarily mean the same quantity. The animal rights variable had
its sign inverted. The FAOSTAT area, item and element codes were wrong and are now
checked against FAO's own code tables at read time. The Streamlit dashboard was
withdrawn and replaced by the static site in `site/`.

## Reproducing the index

```bash
pip install -r requirements.txt
```

Collection writes to `data/raw/`, which is not in the repository. The FAOLEX complete
collection alone is an 89.3 MB zip and a 351 MB extract, and every download URL is
recorded in the collection scripts.

```bash
python3 src/download_faostat_bulk.py
python3 src/collect_faolex.py
python3 src/collect_openalex.py
python3 src/collect_wap.py
```

Assembly then runs in order. Each layer script writes one file to `data/processed/`,
and `panel_assemble.py` normalises and writes the three panel files in
`data/final/`.

```bash
python3 src/panel_layer1.py
python3 src/panel_layer2.py
python3 src/panel_layer3.py
python3 src/panel_assemble.py
```

Analysis reads the assembled panel and writes to `data/ml/` and `data/final/`.

```bash
python3 src/panel_ml.py
python3 src/panel_robustness.py
python3 src/panel_did.py
python3 src/validate_external.py
python3 src/panel_figures.py
```

The site is generated from the same files the analysis writes, so it cannot show a
number the pipeline did not produce. It builds to `../awpri-site-2024-edition/`, which
is static HTML with no server behind it. The build stops if pointed at
`../awpri-site-upload/`, the folder that holds the live 2022 edition.

```bash
python3 site/build_site.py
```

`src/check_sources.py` reports which sources are reachable before a collection run.
`src/panel_meta.py` is the codebook and the single place a variable is defined.
`src/nowcast.py` and `src/policy_sim.py` are read by both the site and the paper.

## Repository structure

```
awpri-pipeline/
├── src/
│   ├── panel_config.py          countries, ISO codes, panel window
│   ├── panel_meta.py            the codebook, one definition per variable
│   ├── collect_*.py             FAOLEX, OpenAlex, WAP collection
│   ├── download_faostat_bulk.py FAOSTAT bulk downloads
│   ├── faostat_bulk.py          bulk reader, codes checked against FAO tables
│   ├── panel_layer1.py          L1, animal-use exposure
│   ├── panel_layer2.py          L2, governance capacity
│   ├── panel_layer3.py          L3, AI amplification
│   ├── panel_assemble.py        normalisation and the composite
│   ├── panel_ml.py              PCA, clustering, variable contributions
│   ├── panel_robustness.py      46 checks on the construction
│   ├── panel_did.py             event study around welfare legislation
│   ├── validate_external.py     validation against the WAP index
│   ├── panel_figures.py         every figure in the manuscript
│   ├── nowcast.py               the country profile
│   └── policy_sim.py            the scenario calculator
├── site/
│   ├── build_site.py            static site generator, 29 pages
│   └── assets/                  stylesheet, d3 charts, world geometry
├── data/
│   ├── raw/                     downloads, not in the repository
│   ├── processed/               one file per layer
│   ├── final/                   the panel, codebook, robustness, validation
│   ├── ml/                      PCA, clusters, contributions, projections
│   ├── published_2022_edition/  the 2022 edition, kept unchanged
│   └── published_v1/            the superseded first version, for comparison only
└── logs/                        collection and analysis logs
```

## Licence

MIT. See `LICENSE`.
