"""
Step 1: put the three countries in one simple table.

Reads the Korean survey and the original Finnish and Norwegian files, and writes
data/library_data.csv with one row per unit, year and book category.

The original files are not shared here. See README.md for where to get them.
The result, data/library_data.csv, is included, so analysis.py runs without this step.
"""

import json
import zipfile

import pandas as pd

columns = ["dataset", "unit", "year", "category", "holdings", "loans"]


# ---------- Korea ----------

# the ten main classes of the Korean Decimal Classification
classes = {"총류": "general", "철학": "philosophy", "종교": "religion",
           "사회과학": "social_sciences", "순수과학": "pure_sciences",
           "기술과학": "technology", "예술": "arts", "언어": "language",
           "문학": "literature", "역사": "history"}

survey = pd.read_excel("data/korea_survey.xlsx", sheet_name="도서관_연도")

# one row per library, year and class
# holdings = domestic + foreign books, loans = children + young people + adults
parts = []
for korean, english in classes.items():
    part = pd.DataFrame()
    part["year"] = survey["연도"].astype(int)
    part["code"] = survey["도서관코드"]
    part["name"] = survey["도서관명"].astype(str)
    part["province"] = survey["시도"].astype(str)
    part["town"] = survey["시군구"].astype(str)
    part["category"] = english
    part["holdings"] = (survey["장서_국내_" + korean].fillna(0)
                        + survey["장서_국외_" + korean].fillna(0))
    part["loans"] = (survey["대출_어린이_" + korean].fillna(0)
                     + survey["대출_청소년_" + korean].fillna(0)
                     + survey["대출_성인_" + korean].fillna(0))
    part["row"] = survey.index
    parts.append(part)
korea = pd.concat(parts)

# drop two records with impossible loan totals (over 3 million loans,
# more than 40 loans per book)
total = korea.groupby("row")[["holdings", "loans"]].transform("sum")
korea = korea[~((total.loans > 3_000_000) & (total.loans > 40 * total.holdings))]


def drop_repeated(df):
    """Drop libraries whose name or code appears twice in the same year."""
    return df[~df.duplicated(["unit", "year", "category"], keep=False)]


# 2016 to 2019: no permanent code, so libraries are linked by province and name
early = korea[korea.year <= 2019].copy()
name = early["name"].str.replace(r"\(.*?\)", "", regex=True)
name = name.str.replace(r"구립|시립|군립|\s", "", regex=True)
early["unit"] = early["province"] + "|" + name
early["dataset"] = "Korea libraries 2016-2019"
early = drop_repeated(early)

# 2020 to 2025: libraries are linked by their code
late = korea[(korea.year >= 2020) & korea.code.notna()].copy()
late["unit"] = late["code"].astype(str)
late["dataset"] = "Korea libraries 2020-2025"
late = drop_repeated(late)

# Korean municipalities: add up the libraries that have books in all six years
towns = late[late.groupby("row").holdings.transform("sum") > 0].copy()
towns = towns[towns.groupby("unit").year.transform("nunique") == 6]
last_year = towns[towns.year == 2025].drop_duplicates("unit").set_index("unit")
towns["unit"] = (towns["unit"].map(last_year["province"]) + "|"
                 + towns["unit"].map(last_year["town"]))
towns = towns.groupby(["unit", "year", "category"], as_index=False)[["holdings", "loans"]].sum()
towns["dataset"] = "Korea municipalities"


# ---------- Finland ----------

# measure numbers used by the Finnish statistics database
measures = {27: ("holdings", "adult_fiction"), 28: ("holdings", "child_fiction"),
            29: ("holdings", "adult_nonfiction"), 30: ("holdings", "child_nonfiction"),
            73: ("loans", "adult_fiction"), 74: ("loans", "child_fiction"),
            75: ("loans", "adult_nonfiction"), 76: ("loans", "child_nonfiction")}

rows = []
with zipfile.ZipFile("raw/finland.zip") as archive:
    for name in archive.namelist():
        if name.startswith("fin_pages/") and name.endswith(".json"):
            for record in json.loads(archive.read(name))["libraries"]:
                if record["year_value"] != "":          # empty: nothing reported
                    kind, category = measures[record["measure_id"]]
                    rows.append([str(record["library_id"]), int(record["year_value"]),
                                 category, kind, record["measure_value"]])
finland = pd.DataFrame(rows, columns=["unit", "year", "category", "kind", "value"])
finland = finland.pivot(index=["unit", "year", "category"], columns="kind", values="value")
finland = finland.reset_index()
finland["dataset"] = "Finland"


# ---------- Norway ----------

book_types = {"Adult literature - fiction": "adult_fiction",
              "Adult literature - non-fiction": "adult_nonfiction",
              "Children's literature - fiction": "child_fiction",
              "Children's literature - non-fiction": "child_nonfiction"}

# Statistics Norway table 11760: "." and ".." mean no figure
table = pd.read_excel("raw/11760_20261231-174355.xlsx", header=2, na_values=[".", ".."])
table.columns = ["kind", "region", "type"] + [int(year) for year in table.columns[3:]]
table[["kind", "region"]] = table[["kind", "region"]].ffill()
table = table[table["type"].isin(book_types)]
norway = table.melt(["kind", "region", "type"], var_name="year")
norway["category"] = norway["type"].map(book_types)
norway["kind"] = norway["kind"].map({"Stock of volume (number)": "holdings",
                                     "Loans (number)": "loans"})
norway["unit_id"] = norway.region.str.split().str[0]
norway = norway[(norway.year >= 2016) & norway.unit_id.str.isdigit()]    # no national totals
norway = norway.pivot(index=["unit_id", "year", "category"], columns="kind", values="value")
norway = norway.dropna(how="all").reset_index()

# Norwegian municipalities merged and changed codes, mainly in 2018, 2020 and
# 2024. Codes linked by a change are joined into one area for all years.
# Each line of the file is a year followed by old>new codes.
area = {}         # code -> area
first_year = {}   # first year a new code was used
end_year = {}     # year an old code stopped being used

for line in open("data/norway_code_changes.txt"):
    year, *changes = line.split()
    changes = [change.split(">") for change in changes]
    unchanged = [old for old, new in changes if old == new]
    for old, new in changes:
        old_area, new_area = area.get(old, old), area.get(new, new)
        area[old], area[new] = old_area, new_area
        for code in area:                      # merge the two areas
            if area[code] == old_area:
                area[code] = new_area
        if new not in unchanged:
            first_year[new] = int(year)
        if old not in unchanged:
            end_year[old] = int(year)


def in_use(code, year):
    return first_year.get(code, 0) <= year < end_year.get(code, 9999)


for code in norway.unit_id.unique():
    area.setdefault(code, code)
norway["unit"] = norway.unit_id.map(area)
valid = [in_use(code, year) for code, year in zip(norway.unit_id, norway.year)]
norway = norway[valid].dropna(subset=["holdings", "loans"])
norway = norway.groupby(["unit", "year", "category"], as_index=False).agg(
    holdings=("holdings", "sum"), loans=("loans", "sum"), reported=("unit_id", "nunique"))

# keep an area in a year only if every municipality in it reported everything
members = pd.Series(area)
expected = {}
for unit, year in set(zip(norway.unit, norway.year)):
    expected[unit, year] = sum(in_use(code, year) for code in members.index[members == unit])
norway["expected"] = [expected[key] for key in zip(norway.unit, norway.year)]
norway = norway[norway.reported == norway.expected]
norway = norway[norway.groupby(["unit", "year"]).category.transform("nunique") == 4]
norway["dataset"] = "Norway"


# ---------- Put everything together ----------

data = pd.concat([early, late, towns, finland, norway])[columns]

# keep a unit in a year only if every category has holdings and loans
# (and, except for Korean municipalities, at least 1,000 loans in total)
unit_year = data.groupby(["dataset", "unit", "year"])
complete = (unit_year.holdings.transform("min") > 0) & (unit_year.loans.transform("min") > 0)
no_missing = data[["holdings", "loans"]].notna().all(axis=1)
complete &= no_missing.groupby([data.dataset, data.unit, data.year]).transform("all")
enough = (unit_year.loans.transform("sum") >= 1000) | (data.dataset == "Korea municipalities")
data = data[complete & enough]

data = data.astype({"holdings": int, "loans": int})
data = data.sort_values(["dataset", "unit", "year", "category"])
data.to_csv("data/library_data.csv", index=False)
print(data.groupby("dataset").unit.nunique())
