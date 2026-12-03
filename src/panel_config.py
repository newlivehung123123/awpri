"""
AWPRI Panel Configuration

The 2024 edition is 40 countries x 2010-2024 = 600 country-year observations.
The 2022 edition ended in 2022 and covered 24 countries (24 x 13 = 312); it is
kept unchanged in data/published_2022_edition/. The first published dataset was
25 x 2004-2022 = 475. Both the window and the country set changed, and
PANEL_YEARS and PANEL_COUNTRIES below record why. YEARS and
ISO2_LIST are kept as the full candidate frame, because the difference between
what was wanted and what could be observed is itself something the paper has to
report.
"""

COUNTRIES = {
    "AU": ("Australia",    "AUS"),
    "BR": ("Brazil",       "BRA"),
    "CA": ("Canada",       "CAN"),
    "FR": ("France",       "FRA"),
    "DE": ("Germany",      "DEU"),
    "IN": ("India",        "IND"),
    "IT": ("Italy",        "ITA"),
    "JP": ("Japan",        "JPN"),
    "NL": ("Netherlands",  "NLD"),
    "NZ": ("New Zealand",  "NZL"),
    "KR": ("South Korea",  "KOR"),
    "ES": ("Spain",        "ESP"),
    "SE": ("Sweden",       "SWE"),
    "GB": ("United Kingdom","GBR"),
    "US": ("United States","USA"),
    "AR": ("Argentina",    "ARG"),
    "CN": ("China",        "CHN"),
    "DK": ("Denmark",      "DNK"),
    "KE": ("Kenya",        "KEN"),
    "MX": ("Mexico",       "MEX"),
    "NG": ("Nigeria",      "NGA"),
    "PL": ("Poland",       "POL"),
    "ZA": ("South Africa", "ZAF"),
    "TH": ("Thailand",     "THA"),
    "VN": ("Vietnam",      "VNM"),
    # The 2024 edition adds the remaining countries of the World Animal
    # Protection Animal Protection Index 2020, so that every panel country has an
    # external welfare grade to be validated against. The API 2020 grades 50
    # countries. The 25 below are the API countries not already in the frame.
    "DZ": ("Algeria",      "DZA"),
    "AT": ("Austria",      "AUT"),
    "AZ": ("Azerbaijan",   "AZE"),
    "BY": ("Belarus",      "BLR"),
    "CL": ("Chile",        "CHL"),
    "CO": ("Colombia",     "COL"),
    "EG": ("Egypt",        "EGY"),
    "ET": ("Ethiopia",     "ETH"),
    "ID": ("Indonesia",    "IDN"),
    "IR": ("Iran",         "IRN"),
    "MY": ("Malaysia",     "MYS"),
    "MA": ("Morocco",      "MAR"),
    "MM": ("Myanmar",      "MMR"),
    "NE": ("Niger",        "NER"),
    "PK": ("Pakistan",     "PAK"),
    "PE": ("Peru",         "PER"),
    "PH": ("Philippines",  "PHL"),
    "RO": ("Romania",      "ROU"),
    "RU": ("Russia",       "RUS"),
    "CH": ("Switzerland",  "CHE"),
    "TZ": ("Tanzania",     "TZA"),
    "TR": ("Turkey",       "TUR"),
    "UA": ("Ukraine",      "UKR"),
    "UY": ("Uruguay",      "URY"),
    "VE": ("Venezuela",    "VEN"),
}

YEARS = list(range(2004, 2025))  # the candidate frame, not the estimation panel

ISO2_LIST = list(COUNTRIES.keys())
ISO3_LIST = [v[1] for v in COUNTRIES.values()]
NAMES     = {iso2: v[0] for iso2, v in COUNTRIES.items()}
ISO2_TO_ISO3 = {iso2: v[1] for iso2, v in COUNTRIES.items()}
ISO3_TO_ISO2 = {v[1]: iso2 for iso2, v in COUNTRIES.items()}

# ── The estimation panel ──────────────────────────────────────────────────────
# Defined once, here, and imported by every layer. The layers were previously
# free to set their own window and country set, and did: Layer 1 and Layer 3 were
# built over different spans and merged with an outer join, which fills the
# difference with nulls and does not report it.
#
# The window starts at 2010 because Food Balance Sheets do. FAO revised the FBS
# methodology in 2020 and re-estimated only back to 2010, so 2010 is the first
# year on the current basis. The published dataset's 2004-2009 values were
# extrapolated backwards from the 2010-2013 slope and clamped to a fixed
# interval, so six of its 19 years were never observed for any Layer 1 or
# Layer 2 variable drawn from FBS.
#
# The window ends at 2024 in the 2024 edition, the last year the Food Balance
# Sheets released on 23 November 2026 report. The 2022 edition ended at 2022.
PANEL_YEARS = list(range(2010, 2025))

# Japan was absent from the FAOSTAT Food Balance Sheets when the 2022 edition was
# built. A bulk download on 2026-08-04 carried 213 areas and Japan, area 110, was
# not one of them, so the 2022 edition dropped Japan. The Food Balance Sheets
# released on 23 November 2026 carry 219 areas, Japan among them, with every
# Layer 1 input from 2010 to 2024, so the 2024 edition includes Japan.
#
# Ten of the 50 API 2020 countries are dropped because the three Layer 3 research
# counts are too sparse to divide. The rule, fixed before any score was computed,
# drops a country when more than 18 of its 45 OpenAlex query-years (three
# queries x 15 years) return fewer than five works. A share computed from fewer
# than five works moves by 20 percentage points when one paper is added. The
# counts behind the rule are in data/raw/openalex_counts.csv, which keeps all 50
# countries so that the rule can be rerun.
DROP_COUNTRIES = ["DZ", "AZ", "BY", "MA", "MM", "NE", "PE", "TZ", "UY", "VE"]
PANEL_COUNTRIES = [c for c in ISO2_LIST if c not in DROP_COUNTRIES]

# FAOSTAT area codes, with the official area name recorded alongside each one.
# The names are not documentation; fetchers assert them against the name FAOSTAT
# returns and abort on any mismatch. Five of the codes previously used here were
# wrong and the error was silent, because a wrong code still returns a complete,
# plausible series: Denmark was reading Ecuador (58), the Netherlands was reading
# New Zealand (156), New Zealand was reading Norway (162), and South Korea was
# reading the Democratic People's Republic of Korea (116). Japan was set to 110,
# which is correct, but 110 was absent from the Food Balance Sheets bulk file in
# data/raw in August 2026, so Japan fell through to a hard-coded constant.
#
# China is recorded as 41, "China, mainland". Code 351, "China", is a FAOSTAT
# aggregate that also covers Taiwan, Hong Kong and Macao, which have separate
# animal welfare statutes and separate governments, so it is not the right unit
# for a country-level policy index. The published dataset used 351.
FAO_CODES = {
    "AR": 9,   "AU": 10,  "BR": 21,  "CA": 33,  "CN": 41,
    "DE": 79,  "DK": 54,  "ES": 203, "FR": 68,  "GB": 229,
    "IN": 100, "IT": 106, "JP": 110, "KE": 114, "KR": 117,
    "MX": 138, "NG": 159, "NL": 150, "NZ": 156, "PL": 173,
    "SE": 210, "TH": 216, "US": 231, "VN": 237, "ZA": 202,
    "DZ": 4,   "AT": 11,  "AZ": 52,  "BY": 57,  "CL": 40,
    "CO": 44,  "EG": 59,  "ET": 238, "ID": 101, "IR": 102,
    "MY": 131, "MA": 143, "MM": 28,  "NE": 158, "PK": 165,
    "PE": 170, "PH": 171, "RO": 183, "RU": 185, "CH": 211,
    "TZ": 215, "TR": 223, "UA": 230, "UY": 234, "VE": 236,
}

FAO_NAMES = {
    9: "Argentina", 10: "Australia", 21: "Brazil", 33: "Canada",
    41: "China, mainland", 54: "Denmark", 68: "France", 79: "Germany",
    100: "India", 106: "Italy", 110: "Japan", 114: "Kenya",
    117: "Republic of Korea", 138: "Mexico", 150: "Netherlands (Kingdom of the)",
    156: "New Zealand", 159: "Nigeria", 173: "Poland", 202: "South Africa",
    203: "Spain", 210: "Sweden", 216: "Thailand",
    229: "United Kingdom of Great Britain and Northern Ireland",
    231: "United States of America", 237: "Viet Nam",
    4: "Algeria", 11: "Austria", 52: "Azerbaijan", 57: "Belarus",
    40: "Chile", 44: "Colombia", 59: "Egypt", 238: "Ethiopia",
    101: "Indonesia", 102: "Iran (Islamic Republic of)", 131: "Malaysia",
    143: "Morocco", 28: "Myanmar", 158: "Niger", 165: "Pakistan",
    170: "Peru", 171: "Philippines", 183: "Romania",
    185: "Russian Federation", 211: "Switzerland",
    215: "United Republic of Tanzania", 223: "Türkiye", 230: "Ukraine",
    234: "Uruguay", 236: "Venezuela (Bolivarian Republic of)",
}


def assert_fao_identity(observed_names, label):
    """Abort if FAOSTAT returns a different country than the code was meant to select.

    observed_names: {area_code: area_name_as_returned_by_faostat}
    """
    wrong = []
    for iso2, code in FAO_CODES.items():
        seen = observed_names.get(code)
        if seen is None:
            wrong.append(f"{iso2}: code {code} ({FAO_NAMES[code]}) absent from source")
        elif seen.strip() != FAO_NAMES[code]:
            wrong.append(f"{iso2}: code {code} expected '{FAO_NAMES[code]}', got '{seen}'")
    if wrong:
        raise RuntimeError(
            f"{label}: FAOSTAT area identity check failed for {len(wrong)} of "
            f"{len(FAO_CODES)} countries. " + "; ".join(wrong)
        )

# POP_MILLIONS and GDP_BILLIONS used to live here: single 2022 figures applied to
# every year of the panel. Layer 1 divided slaughter counts by the 2022
# population and Layer 3 divided patent counts by 2022 GDP, in both cases for all
# 19 years, which turns population and output growth into apparent movement
# in the indicator. India gained roughly 180 million people over the window.
#
# They are deleted and not corrected, because annual series for both are now
# read from the FAOSTAT bulk files through faostat_bulk.py:
#
#   population       OA, item 3010, element 511, unit "1000 No"
#   GDP per capita   MK, item 22008, element 6185, "Value US$ per capita,
#                    2015 prices", unit "USD" — real, so it is comparable
#                    across years, which the nominal element 6119 is not
#
# Nothing should reach for a hard-coded denominator again.

VDEM_PATH = "data/raw/V-Dem-CY-FullOthers-v15_csv/V-Dem-CY-Full+Others-v15.csv"
OPENALEX_PATH = "data/raw/openalex_counts.csv"
