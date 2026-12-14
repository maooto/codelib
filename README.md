# codelib

Data-science helper functions.

| Function | Works on | What it does |
|---|---|---|
| `ConditionalImpute` | pandas | Replaces missing (or other specified) values with the median of the observation's group, where groups are formed by binning covariate columns. Returns a reusable schema to apply the same imputation to new data. |
| `xform` / `MakeXformGraph` | PySpark | Bins a feature and graphs volume against one or more targets. |

## Install

```bash
pip install "git+https://github.com/maooto/codelib.git"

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

## Development

```bash
pip install -e ".[dev]"
pytest
```
