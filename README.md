# codelib

Data-science helper functions.

| Function | Works on | What it does |
|---|---|---|
| `ConditionalImpute` | pandas | Impute specified values of dataset columns to the conditional median |
| `xform` / `MakeXformGraph` | PySpark | Plot the partial dependency graph of a list of variables |
| `pandas_xform` / `MakePandasXformGraph` | pandas | The same graph from a pandas DataFrame, no Spark needed |

## Install

```bash
pip install "git+https://github.com/maooto/codelib.git"

# with pandas_xform (adds matplotlib)
pip install "codelib[plot] @ git+https://github.com/maooto/codelib.git"

# with the PySpark functions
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
from codelib import pandas_xform

# Win rate by stack size, one line per map. For a categorical feature the bins
# follow the column's category order if it is a pandas Categorical,
# otherwise most to least common.
pandas_xform(matches, feature = "Stack", target = "Win", path = "plots",
             morelines = ["Map"], linetypes = "group")

# Already aggregated data: one row per stack and map, with a volume column.
# linecolors sets the morelines colors: a list (recycled), or a dict / JSON
# keyed by moreline column, then value. The overall line is always black.
pandas_xform(stack_by_map, feature = "Stack Size", target = "Win Rate", path = "plots",
             morelines = "Map", linetypes = "group", preagg = True, volume = "Matches Played",
             linecolors = {"Map": {"Nuke": "#5eed2f", "Inferno": [0, 60, 100, 0]}})
```

## Development

```bash
pip install -e ".[dev]"
pytest
```
