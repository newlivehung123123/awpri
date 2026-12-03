"""
AWPRI — read FAOSTAT from the bulk files, with every code checked against FAO's
own published tables.

The API host (fenixservices.fao.org) has been returning HTTP 521 for days, so
the panel is built from the bulk files that src/download_faostat_bulk.py fetches.
That is a change of transport, not of source: the bulk files are the same
observations the API serves.

The reason this module exists in place of a few pandas calls in each collector is
that every FAOSTAT error this project has had was a *plausible* one. A wrong area
code returns a complete, smooth, believable series for the wrong country. A wrong
element code returns fat supply for a variable named meat consumption. A wrong
item code returns freshwater fish for a variable named aquaculture. None of those
raise, none look odd in a summary table, and all of them survived months of use.

So three guards, applied on every read:

  areas     the area code must resolve to the country name we expect, checked
            against FAO's own AreaCodes table and not a dictionary typed here
  units     the Unit column must match what the caller says it is asking for,
            which is what catches "1000 An" being read as head
  coverage  the caller declares which country-years it needs and the read fails
            if any are absent, and never returns a short frame

A read that cannot satisfy all three raises. Nothing in this module returns a
default, substitutes a value, or narrows the request to what happens to be there.
"""

import os
import sys
import logging

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_config import FAO_CODES, FAO_NAMES, NAMES, ISO2_LIST

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CHUNK = 2_000_000

logger = logging.getLogger(__name__)

# FAO renamed several countries between releases. The AreaCodes table carries the
# current long form; panel_config carries the form the pipeline was written
# against. Matching on the code alone would let a renumbered country through
# silently, so the check compares names and treats these pairs as the same place.
NAME_ALIASES = {
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "Netherlands (Kingdom of the)": "Netherlands",
    "Republic of Korea": "South Korea",
    "United States of America": "United States",
    "Viet Nam": "Vietnam",
    "China, mainland": "China",
}


def canonical(name):
    """Normalise a FAO name for comparison.

    FAO's lookup tables are themselves comma-separated, so the names inside them
    have their commas replaced by semicolons: the data file says "China,
    mainland" and AreaCodes.csv says "China; mainland" for the same area. Item
    names are punctuated the same way. Comparing the two forms directly reports
    every multi-part name as a mismatch.
    """
    plain = name.strip().replace(";", ",")
    return NAME_ALIASES.get(plain, plain)


class BulkUnavailable(RuntimeError):
    """A bulk file is missing, or does not contain what was asked of it.

    Never caught inside this module. Every caller is building a published
    variable, and a variable that cannot be observed is a coverage finding for
    the paper, not a gap to be closed with a plausible number.
    """


def _data_path(dataset):
    path = os.path.join(RAW_DIR, f"faostat_{dataset}_bulk.csv")
    if not os.path.exists(path):
        raise BulkUnavailable(
            f"{os.path.basename(path)} is not in data/raw/. Run "
            f"python3 src/download_faostat_bulk.py first; the FAOSTAT API is "
            f"still returning 521 so there is no live route."
        )
    return path


def code_table(dataset, kind):
    """One of FAO's own lookup tables: areacodes, itemcodes, elements, flags."""
    path = os.path.join(RAW_DIR, f"faostat_{dataset}_bulk_{kind}.csv")
    if not os.path.exists(path):
        raise BulkUnavailable(
            f"{os.path.basename(path)} is missing. It ships inside the bulk zip; "
            f"re-run src/download_faostat_bulk.py to extract it."
        )
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    df.columns = df.columns.str.strip()
    return df


def check_areas(dataset):
    """Confirm every panel area code still names the country we think it does.

    Five of these codes were wrong for months. Denmark read Ecuador, South Korea
    read North Korea, and nothing in the output looked unusual because a wrong
    code returns a complete series. The check is against FAO's table, so it also
    catches FAO renumbering an area between releases.

    A code that names the wrong country raises: it is a bug, and no result
    computed with it means anything. A code that is simply absent from this
    dataset does not raise, because that is a fact about FAO's coverage rather
    than about the pipeline. Japan is in QCL and not in FBS. Absent countries are
    returned so the caller can decide whether to drop them or report the gap.
    """
    table = code_table(dataset, "areacodes")
    published = dict(zip(table["Area Code"], table["Area"]))

    wrong, missing = [], []
    for iso2 in ISO2_LIST:
        code = FAO_CODES[iso2]
        name = published.get(code)
        if name is None:
            missing.append(iso2)
            continue
        expected = FAO_NAMES.get(code, NAMES[iso2])
        if canonical(name) != canonical(expected):
            wrong.append(f"{iso2}: code {code} is {name!r} in FAO's table, "
                         f"pipeline expects {expected!r}")

    if wrong:
        raise BulkUnavailable(
            f"{dataset.upper()} area codes name the wrong country: "
            + "; ".join(wrong)
            + ". Fix FAO_CODES in panel_config.py; do not proceed on codes that "
              "resolve to a different country."
        )

    logger.info("  %s: %d/%d area codes verified against FAO's own table",
                dataset.upper(), len(ISO2_LIST) - len(missing), len(ISO2_LIST))
    if missing:
        logger.warning("  %s: not covered by this dataset: %s",
                       dataset.upper(),
                       ", ".join(f"{c} ({NAMES[c]}, code {FAO_CODES[c]})"
                                 for c in missing))
    return missing


def _numeric_lookup(table, code_col, name_col):
    """{code: name} from a FAO lookup table, ignoring its non-numeric group rows.

    QCL's ItemCodes table mixes numeric item codes with five domain-group codes
    (QA, QC, QD, QL, QP), which makes the column read as text.
    """
    codes = pd.to_numeric(table[code_col], errors="coerce")
    keep = codes.notna()
    return dict(zip(codes[keep].astype(int), table.loc[keep, name_col]))


def describe(dataset, items=(), elements=()):
    """What FAO calls these codes, from FAO's own lookup tables.

    Best effort only, and the caller must not depend on it: FAO ships FBS's
    ItemCodes.csv containing nothing but a header, so FBS item names are not
    available this way. The authoritative names are the ones carried on the data
    rows themselves, which is what `series` reports.
    """
    out = {"items": {}, "elements": {}}
    if items:
        m = _numeric_lookup(code_table(dataset, "itemcodes"), "Item Code", "Item")
        out["items"] = {int(i): m.get(int(i)) for i in items}
    if elements:
        m = _numeric_lookup(code_table(dataset, "elements"),
                            "Element Code", "Element")
        out["elements"] = {int(e): m.get(int(e)) for e in elements}
    return out


def series(dataset, items, element, years, label, unit, scale=1.0):
    """Sum `items` for one `element` over `years`, per country-year.

    items   iterable of FAO item codes. They must not overlap: FAO repeats the
            same head count across the meat, offal, fat and hides rows of a
            species, so passing both an aggregate and its parts double-counts.
            The caller is responsible for choosing a disjoint set; this function
            reports which items contributed so that can be checked.
    unit    the Unit string every row must carry. A mismatch raises and is
            never converted, because a unit the caller did not expect
            means the caller has the wrong code, not the wrong multiplier.
    scale   applied after the unit check, e.g. 1000 for a series in "1000 An".

    Returns {(iso2, year): value}. Country-years with no rows are absent from the
    result; completeness is the caller's to assert.
    """
    items = [int(i) for i in items]
    element = int(element)
    path = _data_path(dataset)
    wanted_areas = {FAO_CODES[c]: c for c in ISO2_LIST}
    years = set(int(y) for y in years)

    totals, units, contributed = {}, set(), {}
    item_names, element_names = {}, set()
    for chunk in pd.read_csv(path, encoding="latin-1", chunksize=CHUNK,
                             usecols=["Area Code", "Item Code", "Item",
                                      "Element Code", "Element", "Year",
                                      "Unit", "Value"],
                             dtype={"Area Code": "Int64", "Item Code": "Int64",
                                    "Element Code": "Int64", "Year": "Int64"}):
        chunk.columns = chunk.columns.str.strip()
        sel = chunk[chunk["Element Code"].eq(element)
                    & chunk["Item Code"].isin(items)
                    & chunk["Area Code"].isin(wanted_areas)
                    & chunk["Year"].isin(years)]
        if sel.empty:
            continue
        units.update(sel["Unit"].dropna().unique())
        element_names.update(sel["Element"].dropna().unique())
        for row in sel.itertuples():
            value = pd.to_numeric(row.Value, errors="coerce")
            if pd.isna(value):
                continue
            key = (wanted_areas[int(row._1)], int(row.Year))
            totals[key] = totals.get(key, 0.0) + float(value)
            code = int(row._2)
            contributed[code] = contributed.get(code, 0) + 1
            item_names.setdefault(code, row.Item)

    if not totals:
        named = describe(dataset, items, [element])
        raise BulkUnavailable(
            f"{label}: no rows in {dataset.upper()} for element {element} "
            f"({named['elements'].get(element) or 'name not in FAO lookup'}) "
            f"and items {items}. The codes are wrong, or this combination is not "
            f"reported. Check the lookup tables in data/raw/. Do not "
            f"substitute a value."
        )

    if units - {unit}:
        raise BulkUnavailable(
            f"{label}: expected every row in unit {unit!r} but found {sorted(units)}. "
            f"FAO reports the same quantity under more than one element code with "
            f"different units, so this means the element code is wrong, not that "
            f"the values need converting."
        )

    # Names taken off the rows that were actually summed, not off a lookup table,
    # so the log records the provenance of the values and not an intention.
    logger.info("  %s: element %d = %r", label, element,
                "; ".join(sorted(element_names)))
    for code in items:
        if code in item_names:
            logger.info("    item %5d = %-58r %6d rows",
                        code, item_names[code][:58], contributed[code])
        else:
            logger.warning("    item %5d returned no rows; it contributes zero",
                           code)
    logger.info("    %d country-years, unit %s, scale %g",
                len(totals), unit, scale)

    return {k: v * scale for k, v in totals.items()}


def require_complete(result, label, years, allow_missing=0):
    """Abort unless every country-year the caller asked for is present.

    Missing cells are reported by country so the cause can be diagnosed. They are
    never filled.
    """
    from itertools import product
    gaps = [(c, y) for c, y in product(ISO2_LIST, years)
            if result.get((c, y)) is None or pd.isna(result.get((c, y)))]
    if len(gaps) > allow_missing:
        by_country = {}
        for c, y in gaps:
            by_country.setdefault(c, []).append(y)
        detail = "; ".join(f"{c}: {len(ys)} yrs ({min(ys)}-{max(ys)})"
                           for c, ys in sorted(by_country.items()))
        raise BulkUnavailable(
            f"{label}: {len(gaps)} of {len(ISO2_LIST) * len(years)} country-years "
            f"missing, tolerance {allow_missing}. {detail}"
        )
    total = len(ISO2_LIST) * len(years)
    logger.info("    coverage %d/%d country-years", total - len(gaps), total)
    return result
