# codelib

Data-science helper functions.

| Function | Works on | What it does |
|---|---|---|
| `ConditionalImpute` | pandas | Impute specified values of dataset columns to the conditional median |
| `xform` / `MakeXformGraph` | pandas or PySpark | Plot the partial dependency graph of a list of variables |

`xform` picks its engine from the DataFrame you pass: a Spark DataFrame runs on
Spark (`codelib.spark_xform`), a pandas DataFrame on pandas (`codelib.pandas_xform`).
`linecolors`, `preagg` and `volume` are pandas-only for now.

Full argument reference, examples and interaction effects: [docs/functions.md](docs/functions.md).

## Install

```bash
pip install "git+https://github.com/maooto/codelib.git"

# with xform for pandas DataFrames (adds matplotlib)
pip install "codelib[plot] @ git+https://github.com/maooto/codelib.git"

# with xform for Spark DataFrames (adds PySpark and matplotlib)
pip install "codelib[spark] @ git+https://github.com/maooto/codelib.git"
```

## Example

```python
import numpy as np
import pandas as pd
from codelib import ConditionalImpute

imputed, summary, schema = ConditionalImpute(
    ds, targvars = ["fare_amount"], targvals = [np.nan],
    covars = ["distance", "hour", "passenger_count"], varbins = 3)

# Same bins and medians on new data, nothing recalculated
imputed_new, summary_new, _ = ConditionalImpute(new_ds, schema = schema)
```

```python
from codelib import xform

# Win rate by stack size, one line per map. For a categorical feature the bins
# follow the column's category order if it is a pandas Categorical,
# otherwise most to least common.
xform(matches, feature = "Stack", target = "Win", path = "plots",
      morelines = ["Map"], linetypes = "group")

# Already aggregated data: one row per stack and map, with a volume column.
# linecolors sets the morelines colors: a list (recycled), or a dict / JSON
# keyed by moreline column, then value. The overall line is always black.
xform(stack_by_map, feature = "Stack Size", target = "Win Rate", path = "plots",
      morelines = "Map", linetypes = "group", preagg = True, volume = "Matches Played",
      linecolors = {"Map": {"Nuke": "#5eed2f", "Inferno": [0, 60, 100, 0]}})
```

## Development

```bash
pip install -e ".[dev]"
pytest
```
