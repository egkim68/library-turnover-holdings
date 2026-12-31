# Collection turnover and holdings growth in public libraries

Processed data and code for "Do public library collections shift toward categories with higher turnover? Evidence from Korea, Finland, and Norway".

## How to run

```
pip install -r requirements.txt
python analysis.py > results.txt
```

This takes less than a minute.

## Files

| File | Content |
|---|---|
| `data/library_data.csv` | Processed data: one row per unit, year, and book category, with holdings and loans |
| `analysis.py` | Tables 1 and 3 to 6, most other results in the text, and Figure 1 |
| `results.txt` | Output of `analysis.py`, under the table numbers used in the article |
| `Figure_1.pdf`, `Figure_1.png` | Figure 1 |
| `prepare_data.py` | Shows how the processed data were made. It needs the original files, which are not shared here |
| `data/norway_code_changes.txt` | Norwegian municipality code changes, typed from the official list |

## Columns in library_data.csv

- `dataset`: Korea libraries 2016-2019, Korea libraries 2020-2025, Korea municipalities, Finland, or Norway
- `unit`: library or municipality. Korean libraries have province and name (2016 to 2019) or the survey's library code (2020 to 2025). Finland has the statistics database's own number. Norway has a municipality code that stands for an area kept the same over time.
- `year`, `category`: year and book category
- `holdings`, `loans`: printed books at year end and loans during the year

Values are sums of the published figures. A few look unusual, for example a very low holdings count in a single year. The main analysis leaves out a unit in a year when the holdings of any category changed by more than 0.5 on the log scale.

## Where to get the original data

- Korea: [National Library Statistics System](https://www.mcst.go.kr/libsta/), annual public library survey, 2016 to 2025. The ten yearly files were put in one workbook, `korea_survey.xlsx`.
- Finland: [Finnish public libraries statistics](https://kirjastotilastot.fi) (CC BY 4.0), collections and loans of adult and children's fiction and nonfiction by municipality, 2016 to 2025.
- Norway: [Statistics Norway, table 11760](https://www.ssb.no/en/statbank1/table/11760/) (CC BY 4.0), stock and loans by municipality, including earlier municipality codes. Code changes: [classification 131](https://data.ssb.no/api/klass/v1/classifications/131/changes?from=2016-01-01&to=2025-12-31).

Changes made: Korean domestic and foreign books, and loans by age group, were added together. Norwegian municipalities were joined into areas that stay the same over time. Two Korean library records with impossible loan totals were removed. Units with missing categories were left out, and so were units with fewer than 1,000 loans, except for Korean municipalities. Please follow the terms of the original providers when reusing the data.
