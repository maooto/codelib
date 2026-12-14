"""
ConditionalImpute: replace specified values of target columns with the median
observed in mutually exclusive groups formed by binning covariate columns.

Usage
-----
    from codelib import ConditionalImpute

    # Fit on one dataset (computes bins and medians)
    imputed, summary, schema = ConditionalImpute(
        ds, targvars = ["fare_amount"], covars = ["distance", "hour", "passenger_count"],
        varbins = 3)

    # Apply to new data without recalculating anything
    imputed_new, summary_new, _ = ConditionalImpute(new_ds, schema = schema)
"""

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

__all__ = ["ConditionalImpute"]

MISSING_LABEL = "Missing"


# --------------------------------------------------------------------------- #
# Public function
# --------------------------------------------------------------------------- #
def ConditionalImpute(ds, targvars = None, targvals = None, covars = None, varbins = 3,
                      schema = None):
    """
    Impute values of `targvars` that match `targvals` with the median of the
    target in the observation's covariate group.

    Parameters
    ----------
    ds : pandas.DataFrame
        The dataset.
    targvars : str or list of str
        Target column(s) to impute. Must be numeric.
    targvals : scalar or list, default [NaN]
        Values of the targets to treat as "to be imputed". None, np.nan, pd.NA
        and NaT all mean "missing". Other values (e.g. -999) are matched exactly.
    covars : str or list of str
        Columns that define group membership. Any dtype; may contain missing.
    varbins : int, list of int, or dict {covar: int}, default 3
        Maximum number of bins for each covariate (one int for all covariates,
        or one value per covariate). G = product of the bins actually formed.
    schema : dict, optional
        A schema returned by a previous call. When given, targvars, targvals,
        covars and varbins are taken from the schema and no medians are
        recalculated.

    Returns
    -------
    [imputed, summary, schema]
        imputed : copy of `ds` with imputed values.
        summary : DataFrame, one row per (targvar, targval, group) with each
                  covariate's bin range / values, holdout_n, remaining_n,
                  median and overall_median.
        schema  : dict holding everything needed to impute new data quickly.

    Binning rules
    -------------
    * Bins are formed only from rows where no target is missing or matches a
      targval.
    * Numeric (and datetime/timedelta) covariates with fewer than varbins
      distinct values are discrete: each value is its own bin.
    * Other numeric covariates are cut at quantiles into up to varbins bins
      (varbins - 1 when the column has missing values). Tied cut points are
      merged. Intervals are right-closed, so they leave no gaps. The outer edges
      are -inf / +inf, so new data outside the observed range still maps.
    * Non-numeric covariates: categories are merged smallest-first until at most
      varbins (varbins - 1 if missing values exist) remain.
    * Missing covariate values always form their own bin and are never merged.
    """
    if schema is None:
        targvars = _as_list(targvars)
        covars = _as_list(covars)
        if not targvars:
            raise ValueError("targvars must name at least one column.")
        if not covars:
            raise ValueError("covars must name at least one column.")
        _check_columns(ds, targvars + covars)
        targvals = _clean_targvals(targvals)
        nbins = _resolve_varbins(varbins, covars)
        schema, keys = _fit(ds, targvars, targvals, covars, nbins)
        return _apply(ds, schema, keys)

    _check_columns(ds, schema["targvars"] + [s["name"] for s in schema["covars"]])
    return _apply(ds, schema, None)


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #
def _fit(ds, targvars, targvals, covars, nbins):
    n = len(ds)
    hold = {tv: _holdout_mask(ds[tv], targvals) for tv in targvars}

    # Rows used to form the bins: no target missing or matching a targval
    fit_mask = np.ones(n, dtype = bool)
    for tv in targvars:
        fit_mask &= ~hold[tv] & ds[tv].notna().to_numpy()

    specs = [_fit_covar(ds[c], fit_mask, nbins[c]) for c in covars]

    total = 1
    for s in specs:
        total *= max(s["n_bins"], 1)
    if total > 2 ** 62:
        raise ValueError("Too many covariate bin combinations to index.")

    keys = _group_keys(ds, specs)
    group_keys = np.unique(keys[keys >= 0])

    medians, remaining_n, overall = {}, {}, {}
    for tv in targvars:
        y = _target_values(ds[tv])
        used = ~hold[tv] & ~np.isnan(y)
        overall[tv] = float(np.median(y[used])) if used.any() else np.nan
        m = used & (keys >= 0)
        grp = pd.Series(y[m]).groupby(keys[m])
        medians[tv] = grp.median()        # Series indexed by group key
        remaining_n[tv] = grp.size()

    schema = {
        "targvars": list(targvars),
        "targvals": list(targvals),
        "covars": specs,
        "varbins": dict(nbins),
        "group_keys": group_keys,
        "group_ids": {int(k): i + 1 for i, k in enumerate(group_keys)},
        "medians": medians,
        "remaining_n": remaining_n,
        "overall_median": overall,
    }
    return schema, keys


def _fit_covar(s, fit_mask, nbins):
    name = s.name
    has_missing = bool(s.isna().any())
    budget = nbins - 1 if has_missing else nbins
    if budget < 1:
        raise ValueError(
            f"varbins for '{name}' must be at least 2 because it has missing values.")

    spec = {"name": name, "has_missing": has_missing}
    x, kind = _numeric_view(s)

    if x is not None:
        spec.update(kind)
        xf = x[fit_mask]
        xf = xf[~np.isnan(xf)]
        uniq = np.unique(xf)
        if len(uniq) < nbins:
            spec["type"] = "discrete"
            spec["values"] = uniq
            labels = [_fmt(v, spec) for v in uniq]
        else:
            spec["type"] = "continuous"
            probs = np.arange(1, budget) / budget
            cuts = np.unique(np.quantile(xf, probs)) if budget > 1 else np.array([])
            cuts = cuts[cuts < xf.max()]          # a cut at the max would leave an empty bin
            spec["cuts"] = cuts                   # bins: (-inf,c1], (c1,c2], ..., (ck, inf)
            lo = [xf.min()] + list(cuts)
            hi = list(cuts) + [xf.max()]
            labels = [("[" if i == 0 else "(") + f"{_fmt(a, spec)}, {_fmt(b, spec)}]"
                      for i, (a, b) in enumerate(zip(lo, hi))]
    else:
        spec["type"] = "categorical"
        sf = s[fit_mask]
        counts = sf[sf.notna()].astype(object).value_counts()
        groups = [(int(c), [v]) for v, c in counts.items()]
        while len(groups) > budget:
            groups.sort(key = lambda g: (g[0], str(g[1])))
            (c1, v1), (c2, v2) = groups[0], groups[1]
            groups = [(c1 + c2, v1 + v2)] + groups[2:]
        groups.sort(key = lambda g: (-g[0], str(g[1])))
        spec["value_map"] = {v: i for i, (_, vals) in enumerate(groups) for v in vals}
        labels = [", ".join(map(str, vals)) for _, vals in groups]

    spec["missing_code"] = len(labels) if has_missing else None
    if has_missing:
        labels.append(MISSING_LABEL)
    spec["labels"] = labels
    spec["n_bins"] = len(labels)
    return spec


# --------------------------------------------------------------------------- #
# Applying (imputation, summary, notes)
# --------------------------------------------------------------------------- #
def _apply(ds, schema, keys):
    targvars = schema["targvars"]
    targvals = schema["targvals"]
    specs = schema["covars"]
    if keys is None:
        keys = _group_keys(ds, specs)

    group_keys = schema["group_keys"]
    ids = schema["group_ids"]
    valid = keys >= 0

    # Groups in this data that did not exist when the schema was created
    unseen = np.setdiff1d(np.unique(keys[valid]), group_keys)
    extra_ids = {int(k): len(group_keys) + 1 + i for i, k in enumerate(unseen)}
    all_keys = np.concatenate([group_keys, unseen]).astype(np.int64)
    gid = {**ids, **extra_ids}
    labels = {int(k): _decode(int(k), specs) for k in all_keys}

    out = ds.copy()
    multi = len(targvars) > 1
    rows, notes = [], []

    for tv in targvars:
        tag = f" (target '{tv}')" if multi else ""
        per_val = [(v, _match(ds[tv], v)) for v in targvals]
        h = np.zeros(len(ds), dtype = bool)
        for _, m in per_val:
            h |= m

        med = schema["medians"][tv]
        rem = schema["remaining_n"][tv]
        overall = schema["overall_median"][tv]

        # Notes
        hold_counts = pd.Series(keys[h & valid]).value_counts().sort_index()
        for k, nh in hold_counts.items():
            k = int(k)
            nr = int(rem.get(k, 0))
            g = gid[k]
            if k in extra_ids:
                desc = "; ".join(f"{s['name']} = {lab}" for s, lab in zip(specs, labels[k]))
                notes.append(
                    f"Note: Group {g}{tag} [{desc}] was not present when the schema was "
                    f"created. It has been imputed to the overall median of the data.")
            elif nr == 0:
                notes.append(
                    f"Note: Group {g}{tag} cannot be imputed because there is no data to "
                    f"calculate a value to impute. It has been imputed to the overall "
                    f"median of the data.")
            elif nh > nr:
                notes.append(
                    f"Note: Group {g}{tag} has more imputed data than is used to "
                    f"calculate its imputed value.")
        n_unmapped = int((h & ~valid).sum())
        if n_unmapped:
            notes.append(
                f"Note: {n_unmapped} observation(s){tag} have a covariate value that was "
                f"not seen when the groups were formed, so they belong to no group. They "
                f"have been imputed to the overall median of the data.")

        # Impute
        if h.any():
            vals = med.reindex(keys[h]).to_numpy(dtype = float)
            vals = np.where(np.isnan(vals), overall, vals)
            y = _target_values(out[tv]).copy()
            y[h] = vals
            out[tv] = y

        # Summary rows
        for v, m in per_val:
            hc = pd.Series(keys[m & valid]).value_counts()
            for k in all_keys:
                k = int(k)
                row = {"group": gid[k]}
                row.update({s["name"]: lab for s, lab in zip(specs, labels[k])})
                row.update({
                    "targvar": tv,
                    "targval": v,
                    "holdout_n": int(hc.get(k, 0)),
                    "remaining_n": int(rem.get(k, 0)),
                    "median": float(med.get(k, np.nan)),
                    "overall_median": overall,
                })
                rows.append(row)

    for note in notes:
        print(note)

    summary = pd.DataFrame(rows)
    return [out, summary, schema]


# --------------------------------------------------------------------------- #
# Encoding helpers
# --------------------------------------------------------------------------- #
def _group_keys(ds, specs):
    """Map each row to an integer group key (mixed radix); -1 = no group."""
    n = len(ds)
    key = np.zeros(n, dtype = np.int64)
    bad = np.zeros(n, dtype = bool)
    mult = 1
    for spec in specs:
        c = _encode(ds[spec["name"]], spec)
        bad |= c < 0
        key += np.where(c < 0, 0, c) * mult
        mult *= max(spec["n_bins"], 1)
    key[bad] = -1
    return key


def _encode(s, spec):
    n = len(s)
    codes = np.full(n, -1, dtype = np.int64)
    miss = s.isna().to_numpy()

    if spec["type"] == "categorical":
        mapped = s.astype(object).map(spec["value_map"])
        ok = mapped.notna().to_numpy() & ~miss
        codes[ok] = mapped.to_numpy()[ok].astype(np.int64)
    else:
        x, _ = _numeric_view(s, ref = spec.get("ref"))
        if x is None:
            raise TypeError(f"Column '{spec['name']}' was numeric when the schema was "
                            f"created but is not numeric in this data.")
        if spec["type"] == "continuous":
            c = np.searchsorted(spec["cuts"], x, side = "left")
            codes[~miss] = c[~miss]
        else:  # discrete
            vals = spec["values"]
            if len(vals):
                idx = np.minimum(np.searchsorted(vals, x), len(vals) - 1)
                hit = ~miss & (vals[idx] == x)
                codes[hit] = idx[hit]

    if spec["missing_code"] is not None:
        codes[miss] = spec["missing_code"]
    return codes


def _decode(key, specs):
    out = []
    for spec in specs:
        nb = max(spec["n_bins"], 1)
        out.append(spec["labels"][key % nb])
        key //= nb
    return out


def _numeric_view(s, ref = None):
    """Return (float array, kind info) for numeric-like columns, else (None, None)."""
    if ptypes.is_bool_dtype(s):
        return None, None
    if ptypes.is_datetime64_any_dtype(s):
        if ref is None:
            ref = pd.Timestamp("1970-01-01", tz = getattr(s.dt, "tz", None))
        x = ((s - ref) / pd.Timedelta(seconds = 1)).to_numpy(dtype = float, na_value = np.nan)
        return x, {"numkind": "datetime", "ref": ref}
    if ptypes.is_timedelta64_dtype(s):
        x = (s / pd.Timedelta(seconds = 1)).to_numpy(dtype = float, na_value = np.nan)
        return x, {"numkind": "timedelta"}
    if ptypes.is_numeric_dtype(s):
        return s.to_numpy(dtype = float, na_value = np.nan), {"numkind": "number"}
    return None, None


def _fmt(v, spec):
    kind = spec.get("numkind")
    if kind == "datetime":
        return str(spec["ref"] + pd.Timedelta(seconds = float(v)))
    if kind == "timedelta":
        return str(pd.Timedelta(seconds = float(v)))
    return f"{v:.6g}"


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def _as_list(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple, pd.Index, np.ndarray)):
        return list(x)
    return [x]


def _is_null(v):
    return ptypes.is_scalar(v) and pd.isna(v)


def _clean_targvals(targvals):
    vals = [np.nan] if targvals is None else _as_list(targvals)
    out, has_null = [], False
    for v in vals:
        if _is_null(v):
            if not has_null:            # None / NaN / NA / NaT collapse to one entry
                out.append(np.nan)
                has_null = True
        elif v not in out:
            out.append(v)
    return out


def _match(s, v):
    if _is_null(v):
        return s.isna().to_numpy()
    return (s == v).to_numpy(dtype = bool, na_value = False)


def _holdout_mask(s, targvals):
    m = np.zeros(len(s), dtype = bool)
    for v in targvals:
        m |= _match(s, v)
    return m


def _target_values(s):
    if not ptypes.is_numeric_dtype(s) or ptypes.is_bool_dtype(s):
        raise TypeError(f"Target column '{s.name}' must be numeric to take a median.")
    return s.to_numpy(dtype = float, na_value = np.nan)


def _check_columns(ds, cols):
    missing = [c for c in cols if c not in ds.columns]
    if missing:
        raise KeyError(f"Columns not found in dataset: {missing}")


def _resolve_varbins(varbins, covars):
    if isinstance(varbins, dict):
        nb = {c: varbins[c] for c in covars}
    elif isinstance(varbins, (list, tuple, np.ndarray)):
        if len(varbins) != len(covars):
            raise ValueError("varbins list must have one entry per covar.")
        nb = dict(zip(covars, varbins))
    else:
        nb = {c: varbins for c in covars}
    for c, v in nb.items():
        if int(v) != v or v < 1:
            raise ValueError(f"varbins for '{c}' must be a positive integer.")
        nb[c] = int(v)
    return nb
