"""
Step 2: tables, figure and other numbers in the article.

Question: do book categories with higher turnover (loans per book) later
gain more books than other categories in the same library or municipality?

Main model (equation 1 in the article):
    growth from year t to t+1  =  b * turnover in year t-1
                                  + unit-year effects + category-year effects

Run:  python analysis.py > results.txt
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

# turns a coefficient into "percentage points per doubling of turnover"
DOUBLING = np.log(2) * 100

FICTION = ["literature", "adult_fiction", "child_fiction"]
PANDEMIC = [2019, 2020, 2021, 2022]     # years t whose window touches 2020 or 2021

# the ten Korean classes in four groups
FOUR_GROUPS = {"general": "humanities", "philosophy": "humanities", "religion": "humanities",
               "arts": "humanities", "language": "humanities", "history": "humanities",
               "social_sciences": "social", "literature": "literature",
               "pure_sciences": "science", "technology": "science"}


# ---------- Functions ----------

def add_variables(df):
    """Add growth and earlier turnover. All variables are in logs."""
    df = df.copy()
    df["log_holdings"] = np.log(df.holdings)
    df["log_loans"] = np.log(df.loans)
    by_year = df.set_index(["unit", "category", "year"])

    def value(column, years):
        """The value of a column some years later (or earlier, if negative)."""
        keys = pd.MultiIndex.from_arrays([df.unit, df.category, df.year + years])
        return by_year[column].reindex(keys).values

    df["growth"] = value("log_holdings", 1) - df.log_holdings
    df["past_growth"] = df.log_holdings - value("log_holdings", -1)
    df["loans_1"] = value("log_loans", -1)
    df["holdings_1"] = value("log_holdings", -1)
    df["turnover_1"] = df.loans_1 - df.holdings_1
    df["turnover_2"] = value("log_loans", -2) - value("log_holdings", -2)
    df["turnover_mean"] = (df.turnover_1 + df.turnover_2) / 2
    df["loan_change"] = df.loans_1 - value("log_loans", -2)
    return df


def drop_jumps(df, column, limit):
    """Drop a unit-year if any of its categories changed by more than the limit."""
    small = df[column].abs() < limit
    return df[small.groupby([df.unit, df.year]).transform("all")]


def remove_effects(df, columns, category_year=True):
    """Remove unit-year and category-year averages, repeated until they settle."""
    values = df[columns].astype(float)
    unit_year = df.groupby(["unit", "year"]).ngroup()
    cat_year = df.groupby(["category", "year"]).ngroup()
    for _ in range(25):
        values = values - values.groupby(unit_year).transform("mean")
        if category_year:
            values = values - values.groupby(cat_year).transform("mean")
    return values


def regress(df, y, x, category_year=True):
    """Least squares with fixed effects. Standard errors are clustered by unit."""
    values = remove_effects(df, [y] + x, category_year)
    X, Y = values[x].values, values[y].values
    inverse = np.linalg.inv(X.T @ X)
    b = inverse @ X.T @ Y
    residual = Y - X @ b
    scores = pd.DataFrame(X * residual[:, None]).groupby(df.unit.values).sum().values
    n = len(scores)
    variance = inverse @ (scores.T @ scores) @ inverse * n / (n - 1)
    return b, np.sqrt(np.diag(variance))


def show(label, df, y, x, **options):
    """Print estimates per doubling with 95% confidence intervals."""
    b, se = regress(df, y, x, **options)
    text = [f"{name} {bi * DOUBLING:.2f} ({(bi - 1.96 * si) * DOUBLING:.2f}, "
            f"{(bi + 1.96 * si) * DOUBLING:.2f})" for name, bi, si in zip(x, b, se)]
    print(f"  {label:36s}", " | ".join(text))
    return b[0], se[0]


def mean_ci(x):
    half = 1.96 * x.std() / np.sqrt(len(x))
    return f"{x.mean():.2f} ({x.mean() - half:.2f}, {x.mean() + half:.2f})"


# ---------- Data ----------

data = pd.read_csv("data/library_data.csv", dtype={"unit": str})
datasets = ["Korea libraries 2016-2019", "Korea libraries 2020-2025",
            "Korea municipalities", "Finland", "Norway"]

everything = {}     # all unit-years
sample = {}         # unit-years used in the main model
for name in datasets:
    everything[name] = add_variables(data[data.dataset == name])
    sample[name] = drop_jumps(everything[name].dropna(subset=["growth", "turnover_1"]),
                              "growth", 0.5)


# ---------- Table 1: data and samples ----------

print("TABLE 1. Data and samples")
for name in datasets:
    df, used = everything[name], sample[name]
    totals = df.groupby(["unit", "year"])[["holdings", "loans"]].sum()
    possible = df.dropna(subset=["growth", "turnover_1"])
    print(name)
    print("  units and unit-years observed:", df.unit.nunique(), len(totals))
    print("  median holdings:", totals.holdings.median())
    print("  median turnover:", round((totals.loans / totals.holdings).median(), 2))
    print("  units and unit-years analyzed:", used.unit.nunique(),
          used.groupby(["unit", "year"]).ngroups)
    print("  unit-years excluded for large changes (%):",
          round(100 * (1 - len(used) / len(possible)), 1))
    print("  categories shrinking in a year (%):", round(100 * (used.growth < 0).mean(), 1))
    by_category = df.groupby("category")[["loans", "holdings"]].sum()
    print("  turnover by category:",
          (by_category.loans / by_category.holdings).round(2).to_dict())


# ---------- Table 3: main result, split into growth and reduction ----------

print("\nTABLE 3. Holdings growth for a doubling of turnover")
main = {}
for name in datasets:
    df = sample[name].copy()
    df["increase"] = df.growth.clip(lower=0)
    df["decrease"] = df.growth.clip(upper=0)
    print(name)
    main[name] = show("overall", df, "growth", ["turnover_1"])
    show("through net growth", df, "increase", ["turnover_1"])
    show("through net reduction", df, "decrease", ["turnover_1"])

    # size of a typical difference in turnover (90th against 10th percentile)
    adjusted = remove_effects(df, ["turnover_1"]).turnover_1
    spread = adjusted.quantile(0.9) - adjusted.quantile(0.1)
    print(f"  90th/10th percentile of turnover: {np.exp(spread):.2f} times, "
          f"growth difference {100 * spread * main[name][0]:.1f}")

    # raw averages for the most and least used category of each unit
    df = df.reset_index(drop=True)
    groups = df.groupby(["unit", "year"]).turnover_1
    highest = df.loc[groups.idxmax()].growth.mean()
    lowest = df.loc[groups.idxmin()].growth.mean()
    print(f"  average growth (%): highest turnover {100 * highest:.1f}, lowest {100 * lowest:.1f}")

print("Differences between datasets (p values)")
for a, b in [("Finland", "Korea libraries 2020-2025"), ("Finland", "Korea municipalities"),
             ("Norway", "Korea municipalities"), ("Finland", "Norway"),
             ("Korea libraries 2016-2019", "Korea libraries 2020-2025")]:
    z = (main[a][0] - main[b][0]) / np.sqrt(main[a][1] ** 2 + main[b][1] ** 2)
    print(f"  {a} and {b}: p = {2 * norm.sf(abs(z)):.3f}")


# ---------- Table 4: robustness ----------
# Each check is run twice: with turnover (Table 4), and with loans and holdings
# entered separately (Section 5.4).

print("\nTABLE 4. Robustness")
for name in datasets:
    df, used = everything[name], sample[name]
    possible = df.dropna(subset=["growth", "turnover_1"])
    years_seen = df.groupby("unit").year.nunique()
    always = years_seen.index[years_seen == df.year.nunique()]
    checks = {
        "limit on change 0.2": drop_jumps(possible, "growth", 0.2),
        "limit on change 1.0": drop_jumps(possible, "growth", 1.0),
        "without pandemic years": used[~used.year.isin(PANDEMIC)],
        "without literature or fiction": used[~used.category.isin(FICTION)],
        "units observed in every year": used[used.unit.isin(always)],
    }
    print(name)
    show("two-year average turnover", used.dropna(subset=["turnover_mean"]),
         "growth", ["turnover_mean"])
    show("own previous growth controlled", used, "growth", ["turnover_1", "past_growth"])
    for label, df_check in checks.items():
        show(label, df_check, "growth", ["turnover_1"])
    if name.startswith("Korea"):
        grouped = data[data.dataset == name].copy()
        grouped["category"] = grouped.category.map(FOUR_GROUPS)
        grouped = grouped.groupby(["unit", "year", "category"], as_index=False)[
            ["holdings", "loans"]].sum()
        grouped = add_variables(grouped).dropna(subset=["growth", "turnover_1"])
        show("four groups", drop_jumps(grouped, "growth", 0.5), "growth", ["turnover_1"])

    print("  same checks, loans and holdings separately")
    show("own previous growth controlled", used, "growth",
         ["loans_1", "holdings_1", "past_growth"])
    for label, df_check in checks.items():
        show(label, df_check, "growth", ["loans_1", "holdings_1"])


# ---------- Section 5.3: single units and shuffled turnover ----------

print("\nSINGLE UNITS AND SHUFFLED TURNOVER")
random = np.random.default_rng(1)
for name in datasets:
    df = sample[name]
    values = remove_effects(df, ["turnover_1", "growth"])
    xy = (values.turnover_1 * values.growth).groupby(df.unit).sum()
    xx = (values.turnover_1 ** 2).groupby(df.unit).sum()
    without_one = (xy.sum() - xy) / (xx.sum() - xx) * DOUBLING

    # shuffle turnover among the categories of each unit and year
    shuffled = df.copy()
    estimates, positive = [], []
    for _ in range(20):
        order = np.lexsort([random.random(len(df)), df.year, df.unit])
        original = np.lexsort([df.year, df.unit])
        new = np.empty(len(df))
        new[original] = df.turnover_1.values[order]
        shuffled["turnover_1"] = new
        v = remove_effects(shuffled, ["turnover_1"]).turnover_1
        estimates.append((v * values.growth).sum() / (v ** 2).sum() * DOUBLING)
        positive.append(((v * values.growth).groupby(df.unit).sum() > 0).mean())
    print(f"{name}: positive in {100 * (xy > 0).mean():.0f}% of units "
          f"({100 * np.mean(positive):.0f}% if shuffled), "
          f"leaving out one unit {without_one.min():.2f} to {without_one.max():.2f}, "
          f"average shuffled estimate {np.mean(estimates):.2f}")


# ---------- Table 5: alternative comparisons ----------

print("\nTABLE 5. Alternative comparisons")
for name in datasets:
    df = sample[name]
    print(name)
    show("A. main result", df, "growth", ["turnover_1"])
    show("B. without category-year effects", df, "growth", ["turnover_1"], category_year=False)
    show("C. loans and holdings separately", df, "growth", ["loans_1", "holdings_1"])
    recent = df.dropna(subset=["turnover_2", "loan_change"])
    show("D. established use, recent change", drop_jumps(recent, "loan_change", 1),
         "growth", ["turnover_2", "loan_change"])
    show("D. without limit on loan change", recent, "growth", ["turnover_2", "loan_change"])

print("Correlation of adjusted turnover between years")
for name in datasets:
    df = everything[name].copy()
    df["turnover"] = df.log_loans - df.log_holdings
    df["adjusted"] = remove_effects(df, ["turnover"]).turnover
    wide = df.pivot(index=["unit", "category"], columns="year", values="adjusted")
    longest = wide.columns.max() - wide.columns.min()
    for gap in range(1, longest + 1):
        now = pd.concat([wide[y] for y in wide if y + gap in wide])
        later = pd.concat([wide[y + gap] for y in wide if y + gap in wide])
        if gap in (1, longest):
            r = np.corrcoef(now[(now + later).notna()], later[(now + later).notna()])[0, 1]
            print(f"  {name}, gap of {gap} year(s): {r:.2f}")


# ---------- Table 6: dissimilarity between holdings and loans ----------

def dissimilarity(a, b):
    """Half the sum of the absolute differences between two sets of shares (%)."""
    return (a - b).abs().sum(axis=1) / 2 * 100


print("\nTABLE 6. Dissimilarity between holdings and loans")
for name in datasets:
    df = everything[name]
    first, last = df.year.min(), df.year.max()
    df = df[df.groupby("unit").year.transform("nunique") == last - first + 1]

    # shares of each category in the first and last year
    holdings = df.pivot(index=["year", "unit"], columns="category", values="holdings")
    loans = df.pivot(index=["year", "unit"], columns="category", values="loans")
    holdings = holdings.div(holdings.sum(axis=1), axis=0)
    loans = loans.div(loans.sum(axis=1), axis=0)
    h1, h2, l1, l2 = holdings.loc[first], holdings.loc[last], loans.loc[first], loans.loc[last]

    start, end = dissimilarity(h1, l1), dissimilarity(h2, l2)
    no_jump = df.groupby("unit").growth.apply(lambda g: g.abs().max() < 0.5)
    print(name, "units:", len(h1))
    print(f"  first year {start.mean():.1f}, last year {end.mean():.1f}")
    print("  observed change:         ", mean_ci(end - start))
    print("  if only holdings changed:", mean_ci(dissimilarity(h2, l1) - start))
    print("  if only loans changed:   ", mean_ci(dissimilarity(h1, l2) - start))
    print("  without large changes:   ", mean_ci((end - start)[no_jump]))
    print(f"  size of the shift: holdings {dissimilarity(h1, h2).mean():.2f}, "
          f"loans {dissimilarity(l1, l2).mean():.2f}")


# ---------- Figure 1 ----------

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 12, "axes.titlesize": 13, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "mathtext.fontset": "custom",
                     "mathtext.it": "Liberation Sans:italic"})
panels = {"Korea libraries 2020-2025": "Korea, libraries",
          "Korea municipalities": "Korea, municipalities",
          "Finland": "Finland, municipalities",
          "Norway": "Norway, municipalities"}

fig, axes = plt.subplots(2, 2, figsize=(6.5, 6.2), sharey=True, layout="constrained")
fig.get_layout_engine().set(h_pad=0.07)
for ax, letter, (name, title) in zip(axes.flat, "abcd", panels.items()):
    df = remove_effects(sample[name], ["turnover_1", "growth"])
    df["growth"] = df["growth"] * 100
    df["unit"] = sample[name].unit
    df["decile"] = pd.qcut(df.turnover_1, 10, labels=False)

    ax.axhline(0, color="0.8", lw=0.7, zorder=0)
    ax.axvline(0, color="0.8", lw=0.7, zorder=0)
    for _, d in df.groupby("decile"):
        # 95% interval that allows for correlation within units
        deviations = (d.growth - d.growth.mean()).groupby(d.unit).sum()
        n = len(deviations)
        half = 1.96 * np.sqrt((deviations ** 2).sum() * n / (n - 1)) / len(d)
        ax.errorbar(d.turnover_1.mean(), d.growth.mean(), yerr=half,
                    fmt="o", color="black", ms=4, lw=0.9, zorder=2)

    ends = df.groupby("decile").turnover_1.mean().iloc[[0, -1]]
    ax.plot(ends, ends * main[name][0] * 100, color="#6B6B6B", lw=1.1, ls="--", zorder=1)
    ax.set_xlim(-0.62, 0.66)
    ax.set_xticks([-0.6, -0.3, 0, 0.3, 0.6])
    ax.set_title(title)
    ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=14)

fig.supylabel("Adjusted holdings growth, year $t$ to $t$+1\n(log points × 100)",
              fontsize=13, multialignment="center")
fig.supxlabel("Adjusted log turnover in year $t$−1", fontsize=13)
fig.savefig("Figure_1.pdf", metadata={"Creator": None, "Producer": None})
fig.savefig("Figure_1.png", dpi=600)
