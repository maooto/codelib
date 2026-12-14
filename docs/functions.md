# codelib function reference

This file documents the functions you import from `codelib`:

| Function | Works on | What it does |
|---|---|---|
| [`ConditionalImpute`](#conditionalimpute) | pandas | Replaces chosen values of numeric columns with the median of similar rows |
| [`xform`](#xform) | pandas or Spark | Plots a target's rate across bins of a feature, with volume bars (a partial dependency graph) |
| [`MakeXformGraph`](#makexformgraph) | pandas or Spark | Draws one `xform` graph |

```python
from codelib import ConditionalImpute, xform, MakeXformGraph
```

Install options:

```bash
pip install "git+https://github.com/maooto/codelib.git"                      # ConditionalImpute only
pip install "codelib[plot] @ git+https://github.com/maooto/codelib.git"      # + xform on pandas
pip install "codelib[spark] @ git+https://github.com/maooto/codelib.git"     # + xform on Spark
```

---

## ConditionalImpute

Replaces chosen values of one or more numeric target columns (by default, missing
values) with the median of the target among rows that are similar.

"Similar" means the same group. Each covariate column is cut into a few bins, and
every combination of bins is a group. For example, 3 bins of `distance` × 3 bins
of `hour` gives up to 9 groups. A row to impute gets its group's median, which is
computed from the rows in that group that don't need imputing.

The function returns a schema. Passing it back in on new data imputes that data
with the same bins and medians, without recalculating anything.

### Usage

```python
import numpy as np
from codelib import ConditionalImpute

# Fit: form the bins and medians on ds, and impute ds
imputed, summary, schema = ConditionalImpute(
    ds,
    targvars = ["fare_amount"],
    targvals = [np.nan],
    covars = ["distance", "hour", "passenger_count"],
    varbins = 3
)

# Apply: impute new data with the same bins and medians
imputed_new, summary_new, _ = ConditionalImpute(new_ds, schema = schema)
```

```python
# Two targets, a sentinel value as well as missing values, and different bins per covariate
imputed, summary, schema = ConditionalImpute(
    ds,
    targvars = ["fare_amount", "tip_amount"],
    targvals = [np.nan, -999],
    covars = ["distance", "pickup_borough"],
    varbins = {"distance": 5, "pickup_borough": 4}
)
```

### Arguments

| Argument | Default | Possible values | Effect |
|---|---|---|---|
| `ds` | (required) | pandas DataFrame | The data to impute. It is not changed; a copy is returned. |
| `targvars` | `None` (required unless `schema` is given) | a column name or a list of column names | The columns to impute. They must be numeric (bool is not allowed), because a median is taken. |
| `targvals` | `None`, which means `[np.nan]` | a value or a list of values | The target values to replace. `None`, `np.nan`, `pd.NA` and `pd.NaT` all mean "missing" and are treated as one entry. Any other value, such as `-999`, is matched exactly. The same list applies to every target. |
| `covars` | `None` (required unless `schema` is given) | a column name or a list of column names | The columns that define the groups. They can be any type: numeric, datetime, timedelta, categorical, text or bool. They may contain missing values. |
| `varbins` | `3` | a positive int; a list with one int per covariate, in `covars` order; or a dict `{covar: int}` that covers every covariate | The most bins each covariate is cut into. The number of groups is at most the product of the bins actually formed. More bins give more specific medians, but fewer rows per group to compute them from. |
| `schema` | `None` | a schema returned by an earlier call | When given, `targvars`, `targvals`, `covars` and `varbins` are ignored and taken from the schema. No bins or medians are recalculated. `ds` must have the schema's target and covariate columns. |

### Returns

A list `[imputed, summary, schema]`:

- **`imputed`**: a copy of `ds` with the matched values replaced. An imputed target column becomes float64, even if it was an integer column.
- **`summary`**: a DataFrame with one row per target × `targval` × group. The columns are:
  - `group`: the group number.
  - One column per covariate, giving that group's bin: an interval, a value, a list of merged categories, or `Missing`.
  - `targvar` and `targval`: the target and the value being replaced.
  - `holdout_n`: rows in the group with that value.
  - `remaining_n`: rows used to compute the median.
  - `median` and `overall_median`.
- **`schema`**: a dict that holds the bins, group numbers and medians. Save it with `pickle` to reuse it. It contains numpy arrays and pandas Series, so it can't be written as JSON.

The function also prints notes about groups that fell back to the overall median, or that impute more rows than they were computed from.

### How the covariates are binned

- **Which rows form the bins:** only rows where no target is missing and no target matches a `targval`.
- **Numeric covariates with few values:** a numeric, datetime or timedelta covariate with fewer distinct values than `varbins` is discrete. Each value is its own bin.
- **Other numeric covariates:** cut at quantiles into up to `varbins` bins. Equal cut points are merged, so you can get fewer bins. Intervals are closed on the right, and the outer edges are -inf and +inf, so any new value still falls in a bin.
- **Text, categorical and bool covariates:** the two smallest categories are merged repeatedly until at most `varbins` remain.
- **Missing covariate values:** always get their own `Missing` bin, which uses one of the `varbins`. With missing values present, only `varbins - 1` bins are left for real values.

### Interaction effects

- **Missing covariates need `varbins` ≥ 2.** If a covariate has any missing value anywhere in `ds`, its `varbins` must be at least 2, because the `Missing` bin takes one. `varbins = 1` raises a `ValueError`.
- **Several targets shrink the fitting data.** Bins are formed only from rows where *every* target is clean. A row missing `tip_amount` doesn't help shape the bins for `fare_amount`. The medians are computed per target, though: each target's median uses every row where that target is clean.
- **Missing values are only imputed if you ask.** With `targvals = -999`, missing target values are left as they are. They are still left out of every median, and those rows are left out of the bin fitting. To impute both, use `targvals = [np.nan, -999]`.
- **Unseen values fall back to the overall median.** This applies when you reuse a schema, or when a value never appeared in the fitting rows:
  - A text or categorical covariate value that was never seen belongs to no group.
  - So does a numeric value in a covariate that was binned as discrete.
  - So does a missing value in a covariate that had no missing values when the schema was made.
  - These rows are imputed with the overall median, and a note is printed.

  Covariates cut at quantiles don't have this problem, because their outer bins run to ±infinity.
- **Empty groups fall back too.** A group that contains only rows to impute has nothing to compute a median from. Its rows get the overall median, and a note is printed.
- **A covariate can't change type.** If a covariate was numeric when the schema was made, passing it as text with `schema` raises a `TypeError`.
- **A `varbins` dict must cover every covariate.** A missing key raises a `KeyError`. A list must have exactly one entry per covariate.
- **Too many groups.** If the product of the bins is more than 2^62, a `ValueError` is raised.

---

## xform

Plots how a target's average changes across bins of a feature. Each graph has:

- light gray **volume bars** for how many rows fall in each bin, on the right axis
- a **line for the target's average** in each bin, on the left axis
- a horizontal **line for the overall average**
- optionally, **more lines**: other columns' averages, or the target split by a grouping column

`xform` draws one graph for every feature × target pair. It saves each graph as
`XForm_<feature>_<target>_<tag>.png` in `path`.

### Which engine runs

`xform` checks the type of `ds` on every call:

| `ds` | Runs on |
|---|---|
| Spark DataFrame (classic or Spark Connect) | `codelib.spark_xform` |
| pandas-on-Spark DataFrame | converted with `.to_spark()`, then `codelib.spark_xform` |
| pandas DataFrame | `codelib.pandas_xform`. PySpark is never imported. |
| anything else | raises `TypeError` |

`from codelib import xform` and `codelib.xform(...)` behave the same way. To force
one engine, import it directly: `from codelib.pandas_xform import xform` or
`from codelib.spark_xform import xform`.

### Usage

```python
from codelib import xform

# One feature, one target: win rate by ADR, binned automatically
xform(ds = matches, feature = "adr", target = "win", path = "plots")

# Three features × two targets = six graphs
xform(matches, feature = ["adr", "kills", "hs_pct"], target = ["win", "mvp"], path = "plots")

# Clip outliers and give 0 its own bin
xform(matches, feature = "kills", target = "win", path = "plots",
      minmax = [0, 40], fixpoints = [0])

# Extra lines: the average of other columns in each bin, beside the target
xform(matches, feature = "adr", target = "win", path = "plots",
      morelines = ["kast", "rating"])

# The target split by a grouping column: one line per map
xform(matches, feature = "Stack", target = "Win", path = "plots",
      morelines = "Map", linetypes = "group")

# Actual against predicted
xform(scored, feature = "adr", target = "win", path = "plots", prediction = "p_win")
```

pandas only:

```python
# Data that is already aggregated: one row per stack size and map
xform(stack_by_map, feature = "Stack Size", target = "Win Rate", path = "plots",
      morelines = "Map", linetypes = "group",
      preagg = True, volume = "Matches Played")

# Your own colors for the grouping lines
colormap = {"Map": {"Nuke": "#5eed2f", "Inferno": [0, 60, 100, 0]}}     # hex or CMYK
xform(matches, feature = "Stack", target = "Win", path = "plots",
      morelines = "Map", linetypes = "group", linecolors = colormap)
```

### Arguments

The first 14 arguments work on both engines. The last 3 are pandas only.

| Argument | Default | Possible values | Effect |
|---|---|---|---|
| `ds` | (required) | pandas, Spark or pandas-on-Spark DataFrame | The data. By default each row is one observation, such as one match, and `xform` bins and averages the rows itself. With `preagg = True` (pandas), each row is already a summary. |
| `feature` | (required) | a column name or a list of them | The x-axis variable. A numeric column is cut into bins. A text or categorical column uses its values as bins. Each feature gets its own graph. |
| `target` | (required) | a column name or a list of them | The variable whose average is plotted. Usually 0/1, so its average is a rate, but any numeric column works. Each target gets its own graph. |
| `path` | (required) | a folder path | Where PNGs are saved. It's created if it doesn't exist. |
| `minmax` | `None` | `None` or `[floor, cap]` | Numeric features only. Clips the feature to `[floor, cap]` before binning, so outliers stack up in the end bins instead of stretching the axis. Ignored with `preagg = True`. |
| `fixpoints` | `None` | a list of numbers and/or `[low, high]` ranges, e.g. `[0, [4, 6]]` | Numeric features only. Each number or range becomes its own bin, inclusive at both ends. Each gap between two fixpoints is one bin. The remaining bins are split between the values below the first fixpoint and above the last one, in proportion to how many rows each side has. Fixpoints must not overlap. Ignored for text features and with `preagg = True`. |
| `morelines` | `None` | `None`, a column name, or a list of them | Extra lines. What they mean depends on `linetypes`. With `linetypes = "column"`: one line per column, showing that column's average in each bin. With `linetypes = "group"`: exactly one column, and one target line per value of it. |
| `linetypes` | `None`, which means `"column"` | `"column"` or `"group"` | How `morelines` is read; see above. |
| `prediction` | `None` | a column name or a list of them | Model prediction columns, added as extra column lines so they can be compared with the actual target. Using it forces `linetypes = "column"`. |
| `tag` | `""` | any text | Added to the end of the file name, to keep separate runs apart. |
| `show` | `True` | `True` / `False` | Shows each graph with `plt.show()`. With `False` the figure is closed after saving, which is useful in scripts and loops. |
| `save` | `True` | `True` / `False` | Saves each graph as a PNG in `path`. |
| `figsize` | pandas `(12, 7.5)`, Spark `(15, 6)` | `(width, height)` in inches | Figure size. On pandas the plot area is always width:height = 1.618 (the golden ratio), so the size mainly sets the scale. |
| `dpi` | `150` | int | Resolution of the saved PNG. |
| `linecolors` | `None` | a color; a list of colors; or a dict `{moreline column: {value: color}}`, also accepted as JSON text or a `.json` file path | **pandas only.** Colors for the `morelines` lines. A color is a hex string (`"#5eed2f"`, or 4- or 8-digit hex with transparency) or CMYK as 4 numbers (0–1 or 0–100). A list shorter than the number of lines is reused from the start. With a dict, `linecolors[column][value]` colors a group line, and `linecolors[column]` colors a column line. Anything a dict doesn't list keeps its default color. The overall target line is always black. |
| `preagg` | `False` | `True` / `False` | **pandas only.** With `False`, `ds` is one row per observation and is binned and averaged. With `True`, `ds` is already aggregated: each distinct feature value is its own bin, and the values are plotted as given. If several rows share a bin, they are averaged, weighted by `volume`. |
| `volume` | `None` | a column name | **pandas only, used only with `preagg = True`.** The column holding each row's count. It sets the bar heights and weights the averages, including the overall average. Without it there are no bars, and rows are weighted equally. |

### Returns

A list with one dict per graph, in target-then-feature order:

- **`fig`**: the matplotlib figure.
- **`grouped_df`**: a pandas DataFrame with one row per bin. It has:
  - `_xform_bin_order` and `_xform_bin_label`: the bin's position and label.
  - `min_val` and `max_val`: the feature's range in the bin.
  - `volume` and `vol_share` (percent of the total).
  - The target's average, and in column mode each extra line's average.
- **`filename`**: the PNG path. It is returned even when `save = False`.

### How the feature is binned

| Feature | Bins |
|---|---|
| Numeric, no `fixpoints` | Equal-width bins between the minimum and maximum. With 15 or fewer distinct values, there are that many bins. Otherwise there are ⌈15 + log2(distinct − 15) / 2⌉. A bin with no rows doesn't appear: values 1, 2 and 10 give 3 bins of width 3, of which only 2 have rows. |
| Numeric with `fixpoints` | One bin per fixpoint, one per gap between fixpoints, and the remaining bins split between the two ends; see `fixpoints`. |
| Text or categorical | Up to the same number of bins: the most common values that each have more than 1% of rows. The rest are combined into `All others`. On pandas, bins follow the category order of a pandas `Categorical` column, otherwise most to least common. On Spark the order of the kept values isn't guaranteed. |
| Any feature, `preagg = True` | Every distinct value is a bin, with no merging and no `All others`. The order is the category order for a `Categorical` column, ascending for numbers, and first appearance for text. |
| Missing feature values | For a numeric feature, their own bin at the end (labelled `Missing` on pandas). For a text feature, they go into `All others`. |

### What the graph shows

| | pandas engine | Spark engine |
|---|---|---|
| Title | `feature vs target`, or `feature vs target, by morelines` | `feature vs Volume and target` |
| Overall target line | black, thicker than the others, drawn above every other line | the palette's first color: red-pink in column mode, near-black in group mode |
| Average line | dotted, faint, under the data lines, labelled `Average = #` by the right axis | solid red |
| Rate axis | fixed to 0–1 when the target and every plotted line are within 0–1 | automatic |
| Volume axis | gray, with room above the tallest bar (the top is 1.6× the tallest bar) | default |
| Plot area | golden ratio, no top border | default |

### Interaction effects

- **A list with one entry per graph is split across the graphs.** This applies to the arguments that can be set per graph: `minmax`, `fixpoints`, `morelines`, `linetypes`, `prediction` and `linecolors`.
  - If the list's length equals the number of graphs (features × targets), graph *i* gets entry *i*. Any other list is given whole to every graph.
  - So with 2 graphs, `minmax = [0, 40]` gives the first graph `0` and the second `40`, and raises an error. `minmax = [[0, 40]]` fails too, because each graph then gets `[[0, 40]]`.
  - The fix is one entry per graph: `minmax = [[0, 40], [0, 40]]`. The same goes for `morelines = ["a", "b"]` with 2 graphs, which gives graph 1 `a` and graph 2 `b`.
- **`prediction` overrides group mode.** Passing `prediction` switches the graph to column mode, and the `morelines` column becomes a line of its own average. That fails for a text column. So don't combine `prediction` with `linetypes = "group"`.
- **Group mode takes exactly one column.** With `linetypes = "group"`, `morelines` must hold exactly one column, or a `ValueError` is raised.
- **Group lines are often noisy.** A group line point is drawn wherever that group has rows in the bin, however few. Thinly populated combinations swing between 0 and 1, so read them against the volume bars. A group with no rows in a bin is skipped, and its line joins the neighboring points.
- **`minmax` and `fixpoints` need a numeric feature.** `fixpoints` is ignored for a text feature. Don't use `minmax` with a text feature: on pandas it raises an error. On pandas both are ignored when `preagg = True`.
- **`volume` only matters with `preagg = True`.** Without `preagg`, every row counts once and `volume` is ignored. With `preagg = True` but no `volume`, there are no bars, and rows sharing a bin are averaged with equal weight. A row whose volume is 0 adds nothing and is left out of the lines.
- **`volume` must be its own column.** It can't be the feature, the target or a `morelines` column; that raises a `ValueError`.
- **Aggregated data shouldn't include total rows.** With `preagg = True`, keep only the level you want plotted. For example, drop rows like `Map = "All"`, or they appear as an extra group, and the overall line comes from the rows you keep.
- **The 0–1 rate axis (pandas).** The rate axis is fixed to 0–1 only when the target *and* every plotted line are within 0–1. A column line like average kills keeps the axis automatic, so nothing is cut off.
- **Spark doesn't take the pandas-only arguments.** Setting `linecolors`, `preagg` or `volume` with a Spark DataFrame raises `NotImplementedError` naming them. If they're left at their defaults, the call runs. To use them, convert first with `ds.toPandas()`.
- **How `linecolors` is read.**
  - A list of exactly 4 numbers is read as *one* CMYK color, not four colors.
  - A dict is matched by column name, so a dict entry for a column the graph doesn't use has no effect.
  - Group values are matched by their text form, `str(value)`. So the key `"5"` matches the number `5`, but a float column needs `"5.0"`.
- **Missing pandas extras.** If matplotlib (pandas) or PySpark (Spark) isn't installed, `xform` raises an `ImportError` with the `pip install` command to run.

---

## MakeXformGraph

Draws a single `xform` graph. `xform` calls it once per feature × target pair, and
you can call it yourself when you want one graph. It picks the engine from `ds`
the same way `xform` does.

```python
from codelib import MakeXformGraph

result = MakeXformGraph(matches, feature = "adr", target = "win", path = "plots",
                        morelines = "Map", linetypes = "group", show = False)
result["grouped_df"]
```

### Arguments

The same as [`xform`](#arguments-1), with two differences:

- `feature` and `target` must each be a **single** column name.
- No argument is split per graph, so a list is always taken as a whole. For example, `minmax = [0, 40]` always means floor 0 and cap 40.

`linetypes` defaults to `"column"`.

### Returns

A single dict with `fig`, `grouped_df` and `filename`, as described for [`xform`](#returns-1).
