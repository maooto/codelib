"""
xform / MakeXformGraph: binned feature-vs-target graphs for pandas DataFrames.

The pandas twin of codelib.spark_xform: same arguments, binning and plot, no PySpark.
The package exports them as pandas_xform / MakePandasXformGraph.

Requires matplotlib:  pip install "codelib[plot]"
"""

import json
import math
import os
import re

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

__all__ = ["xform", "MakeXformGraph", "pandas_xform", "MakePandasXformGraph"]


COLUMN_COLORS = [
	"#d3475d",
	"#ff910d",
	"#dcb63a",
	"#dfd64d",
	"#c5df45",
	"#5eed2f",
	"#61d04e",
	"#7642d0",
	"#b786c5",
	"#cd49b3"
]

GROUP_COLORS = [
	"#14202a",
	"#002839",
	"#304f5c",
	"#666874",
	"#678894",
	"#809bc0",
	"#86c1d8",
	"#b7cadb",
	"#aceaff",
	"#d1e4f2"
]

OVERALL_COLOR = "black"
VOLUME_COLOR = "gray"
AVERAGE_COLOR = "red"
GOLDEN_RATIO = (1 + math.sqrt(5)) / 2
VOLUME_HEADROOM = 1.6       # volume axis top = tallest bar x this, so the tallest bar fills ~5/8 of the height
OVERALL_LINEWIDTH = 2.75
MORELINE_LINEWIDTH = 1.75


def _as_list(x):
	if x is None:
		return []

	if isinstance(x, list):
		return x

	return [x]


def _clean_name(x):
	return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(x)).strip("_")


def _pick_colors(palette, n):
	if n <= 0:
		return []

	if n >= len(palette):
		return palette

	idx = np.linspace(0, len(palette) - 2, n).round().astype(int).tolist()
	return [palette[i] for i in idx]


def _is_numeric_col(ds, colname):
	dtype = ds[colname].dtype
	return pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)


def _normalize_per_plot_arg(x, g):
	if x is None:
		return [None] * g

	if not isinstance(x, list):
		return [x] * g

	if len(x) == g:
		return x

	return [x] * g


def _fmt_bin_num(x):
	x = float(x)

	if x.is_integer():
		return str(int(x))

	return f"{x:g}"


def _normalize_fixpoint_specs(fixpoints):
	fixpoints = _as_list(fixpoints)
	specs = []

	for item in fixpoints:
		if isinstance(item, list) and len(item) == 2:
			low = float(item[0])
			high = float(item[1])

			if low > high:
				raise ValueError("Each fixpoints range must be supplied as [low, high].")

			specs.append(
				{
					"raw": item,
					"low": low,
					"high": high,
					"type": "range"
				}
			)

		else:
			val = float(item)

			specs.append(
				{
					"raw": item,
					"low": val,
					"high": val,
					"type": "point"
				}
			)

	specs = sorted(specs, key = lambda x: (x["low"], x["high"]))

	for i in range(1, len(specs)):
		prev = specs[i - 1]
		curr = specs[i]

		if curr["low"] <= prev["high"]:
			raise ValueError(
				"fixpoints must be mutually exclusive. Exact fixpoints and range endpoints are inclusive, so overlapping or duplicate fixpoints are not allowed."
			)

	return specs


def _make_fixed_bin_condition(ds, colname, spec):
	if spec["type"] == "range":
		return (
			(ds[colname] >= float(spec["low"])) &
			(ds[colname] <= float(spec["high"]))
		)

	return ds[colname] == float(spec["low"])


def _make_fixed_bin_label(spec):
	if spec["type"] == "range":
		return f"{_fmt_bin_num(spec['low'])} <= x <= {_fmt_bin_num(spec['high'])}"

	return f"x = {_fmt_bin_num(spec['low'])}"


def _make_open_interval_condition(ds, colname, lower = None, upper = None):
	cond = pd.Series(True, index = ds.index)

	if lower is not None:
		cond = cond & (ds[colname] > float(lower))

	if upper is not None:
		cond = cond & (ds[colname] < float(upper))

	return cond


def _collect_interval_summary(ds, cond):
	vals = ds.loc[cond, "_xform_old_feature"]

	return {
		"n": int(cond.sum()),
		"min_val": vals.min() if vals.notna().any() else None,
		"max_val": vals.max() if vals.notna().any() else None
	}


def _allocate_tail_bins(tail_segments, budget):
	if len(tail_segments) == 0:
		return {}

	budget = int(max(budget, len(tail_segments)))
	total_n = sum([x["n"] for x in tail_segments])

	if total_n <= 0:
		return {x["name"]: 1 for x in tail_segments}

	raw_allocations = []

	for seg in tail_segments:
		raw = budget * seg["n"] / total_n
		base = max(1, int(math.floor(raw)))

		raw_allocations.append(
			{
				"name": seg["name"],
				"base": base,
				"remainder": raw - math.floor(raw)
			}
		)

	current_total = sum([x["base"] for x in raw_allocations])

	while current_total < budget:
		idx = max(range(len(raw_allocations)), key = lambda i: raw_allocations[i]["remainder"])
		raw_allocations[idx]["base"] = raw_allocations[idx]["base"] + 1
		raw_allocations[idx]["remainder"] = 0
		current_total = current_total + 1

	while current_total > budget:
		candidates = [i for i, x in enumerate(raw_allocations) if x["base"] > 1]

		if len(candidates) == 0:
			break

		idx = min(candidates, key = lambda i: raw_allocations[i]["remainder"])
		raw_allocations[idx]["base"] = raw_allocations[idx]["base"] - 1
		current_total = current_total - 1

	return {x["name"]: x["base"] for x in raw_allocations}


def _make_tail_bin_specs(ds, colname, lower, upper, observed_min, observed_max, n_bins):
	if observed_min is None or observed_max is None:
		return []

	n_bins = int(max(n_bins, 1))

	if n_bins == 1 or float(observed_min) == float(observed_max):
		cond = _make_open_interval_condition(
			ds = ds,
			colname = colname,
			lower = lower,
			upper = upper
		)

		if lower is None and upper is not None:
			label = f"x < {_fmt_bin_num(upper)}"
		elif lower is not None and upper is None:
			label = f"x > {_fmt_bin_num(lower)}"
		elif lower is not None and upper is not None:
			label = f"{_fmt_bin_num(lower)} < x < {_fmt_bin_num(upper)}"
		else:
			label = f"x = {_fmt_bin_num(observed_min)}"

		return [{"cond": cond, "label": label}]

	bin_specs = []

	if lower is None and upper is not None:
		start = float(observed_min)
		end = float(upper)

		if end <= start:
			return _make_tail_bin_specs(ds, colname, lower, upper, observed_min, observed_max, 1)

		bounds = np.linspace(start, end, n_bins + 1)

		for i in range(n_bins):
			lo = float(bounds[i])
			hi = float(bounds[i + 1])

			cond = (
				(ds[colname] >= lo) &
				(ds[colname] < hi)
			)

			label = f"{_fmt_bin_num(lo)} <= x < {_fmt_bin_num(hi)}"

			bin_specs.append({"cond": cond, "label": label})

	elif lower is not None and upper is None:
		start = float(lower)
		end = float(observed_max)

		if end <= start:
			return _make_tail_bin_specs(ds, colname, lower, upper, observed_min, observed_max, 1)

		bounds = np.linspace(start, end, n_bins + 1)

		for i in range(n_bins):
			lo = float(bounds[i])
			hi = float(bounds[i + 1])

			lower_cond = ds[colname] > lo if i == 0 else ds[colname] >= lo
			upper_cond = ds[colname] <= hi if i == n_bins - 1 else ds[colname] < hi

			cond = lower_cond & upper_cond

			if i == 0:
				lower_symbol = "<"
			else:
				lower_symbol = "<="

			if i == n_bins - 1:
				upper_symbol = "<="
			else:
				upper_symbol = "<"

			label = f"{_fmt_bin_num(lo)} {lower_symbol} x {upper_symbol} {_fmt_bin_num(hi)}"

			bin_specs.append({"cond": cond, "label": label})

	else:
		return _make_tail_bin_specs(ds, colname, lower, upper, observed_min, observed_max, 1)

	return bin_specs


def _apply_minmax(ds, feature, minmax):
	if minmax is None:
		return ds

	if len(minmax) != 2:
		raise ValueError("minmax must be None or a 2-element list: [floor, cap].")

	floor_val = float(minmax[0])
	cap_val = float(minmax[1])

	return ds.assign(**{feature: ds[feature].clip(lower = floor_val, upper = cap_val)})


def _build_numeric_bins(ds, feature, fixpoints, unique_values):
	fixpoint_specs = _normalize_fixpoint_specs(fixpoints)

	if unique_values > 15:
		num_bins = int(math.ceil(15 + math.log2(unique_values - 15) / 2))
	else:
		num_bins = unique_values

	temp = ds.assign(_xform_old_feature = ds[feature].astype(float))
	has_value = temp["_xform_old_feature"].notna()

	if len(fixpoint_specs) == 0:
		min_val = temp["_xform_old_feature"].min()
		max_val = temp["_xform_old_feature"].max()

		if pd.isna(min_val) or pd.isna(max_val) or min_val == max_val:
			bin_order_expr = pd.Series(1.0, index = temp.index).where(has_value)
			bin_label_expr = ("x = " + temp["_xform_old_feature"].round(4).astype(str)).where(has_value)

			return temp.assign(
				_xform_bin_order = bin_order_expr,
				_xform_bin_label = bin_label_expr
			)

		bin_width = (float(max_val) - float(min_val)) / num_bins

		raw_idx = np.floor((temp["_xform_old_feature"] - float(min_val)) / float(bin_width)) + 1
		interval_idx = raw_idx.clip(lower = 1, upper = num_bins)
		lower_expr = float(min_val) + (interval_idx - 1) * float(bin_width)
		upper_expr = float(min_val) + interval_idx * float(bin_width)

		interval_label = (
			lower_expr.round(4).astype(str) +
			" - " +
			upper_expr.round(4).astype(str)
		).where(has_value)

		return temp.assign(
			_xform_bin_order = interval_idx,
			_xform_bin_label = interval_label
		)

	segments = []
	first_spec = fixpoint_specs[0]
	last_spec = fixpoint_specs[-1]

	before_cond = temp["_xform_old_feature"] < float(first_spec["low"])
	before_summary = _collect_interval_summary(temp, before_cond)

	if before_summary["n"] > 0:
		segments.append(
			{
				"name": "before_first_fixpoint",
				"kind": "tail",
				"position": "before",
				"lower": None,
				"upper": first_spec["low"],
				"n": before_summary["n"],
				"min_val": before_summary["min_val"],
				"max_val": before_summary["max_val"]
			}
		)

	for i in range(len(fixpoint_specs) - 1):
		prev_spec = fixpoint_specs[i]
		next_spec = fixpoint_specs[i + 1]

		if prev_spec["high"] < next_spec["low"]:
			gap_cond = (
				(temp["_xform_old_feature"] > float(prev_spec["high"])) &
				(temp["_xform_old_feature"] < float(next_spec["low"]))
			)

			gap_summary = _collect_interval_summary(temp, gap_cond)

			if gap_summary["n"] > 0:
				segments.append(
					{
						"name": f"gap_after_{i}",
						"kind": "gap",
						"position": i,
						"lower": prev_spec["high"],
						"upper": next_spec["low"],
						"n": gap_summary["n"],
						"min_val": gap_summary["min_val"],
						"max_val": gap_summary["max_val"]
					}
				)

	after_cond = temp["_xform_old_feature"] > float(last_spec["high"])
	after_summary = _collect_interval_summary(temp, after_cond)

	if after_summary["n"] > 0:
		segments.append(
			{
				"name": "after_last_fixpoint",
				"kind": "tail",
				"position": "after",
				"lower": last_spec["high"],
				"upper": None,
				"n": after_summary["n"],
				"min_val": after_summary["min_val"],
				"max_val": after_summary["max_val"]
			}
		)

	gap_segments = [x for x in segments if x["kind"] == "gap"]
	tail_segments = [x for x in segments if x["kind"] == "tail"]

	interval_budget = int(max(num_bins - len(fixpoint_specs), 1))
	tail_budget = int(max(interval_budget - len(gap_segments), 0))
	tail_allocations = _allocate_tail_bins(tail_segments, tail_budget)

	bin_specs = []

	before_segment = next((x for x in segments if x["name"] == "before_first_fixpoint"), None)

	if before_segment is not None:
		bin_specs = bin_specs + _make_tail_bin_specs(
			ds = temp,
			colname = "_xform_old_feature",
			lower = before_segment["lower"],
			upper = before_segment["upper"],
			observed_min = before_segment["min_val"],
			observed_max = before_segment["max_val"],
			n_bins = tail_allocations[before_segment["name"]]
		)

	for i, spec in enumerate(fixpoint_specs):
		bin_specs.append(
			{
				"cond": _make_fixed_bin_condition(temp, "_xform_old_feature", spec),
				"label": _make_fixed_bin_label(spec)
			}
		)

		gap_segment = next((x for x in segments if x["name"] == f"gap_after_{i}"), None)

		if gap_segment is not None:
			bin_specs.append(
				{
					"cond": _make_open_interval_condition(
						ds = temp,
						colname = "_xform_old_feature",
						lower = gap_segment["lower"],
						upper = gap_segment["upper"]
					),
					"label": f"{_fmt_bin_num(gap_segment['lower'])} < x < {_fmt_bin_num(gap_segment['upper'])}"
				}
			)

	after_segment = next((x for x in segments if x["name"] == "after_last_fixpoint"), None)

	if after_segment is not None:
		bin_specs = bin_specs + _make_tail_bin_specs(
			ds = temp,
			colname = "_xform_old_feature",
			lower = after_segment["lower"],
			upper = after_segment["upper"],
			observed_min = after_segment["min_val"],
			observed_max = after_segment["max_val"],
			n_bins = tail_allocations[after_segment["name"]]
		)

	# first matching spec wins, as in Spark's F.when(...).when(...) chain
	bin_order_expr = pd.Series(np.nan, index = temp.index)
	bin_label_expr = pd.Series(None, index = temp.index, dtype = object)

	for i, spec in enumerate(bin_specs):
		hit = spec["cond"] & bin_order_expr.isna()
		bin_order_expr[hit] = i + 1
		bin_label_expr[hit] = spec["label"]

	return temp.assign(
		_xform_bin_order = bin_order_expr,
		_xform_bin_label = bin_label_expr
	)


def _build_categorical_bins(ds, feature, total_rows, num_bins):
	agg_segment = (
		ds
		.groupby(feature, observed = True, sort = False)
		.size()
		.rename("volume")
		.to_frame()
	)

	agg_segment["percent"] = agg_segment["volume"] / total_rows
	agg_segment = agg_segment.sort_values("percent", ascending = False, kind = "stable")

	segment_list = agg_segment[agg_segment["percent"] > 0.01].index[:num_bins].tolist()

	# a pandas Categorical keeps its own category order; otherwise most to least common
	if isinstance(ds[feature].dtype, pd.CategoricalDtype):
		segment_list = [x for x in ds[feature].cat.categories if x in segment_list]

	segment_rank = {x: i + 1 for i, x in enumerate(segment_list)}
	in_segment = ds[feature].isin(segment_list)

	temp = ds.assign(
		_xform_old_feature = ds[feature],
		_xform_bin_label = ds[feature].astype(object).astype(str).where(in_segment, "All others"),
		_xform_bin_order = ds[feature].astype(object).map(segment_rank).where(in_segment, len(segment_list) + 1).astype(float)
	)

	return temp


def _build_preagg_bins(ds, feature, is_numeric):
	"""Each distinct value of an already aggregated feature is its own bin."""
	values = ds[feature]

	if isinstance(values.dtype, pd.CategoricalDtype):
		segment_list = [x for x in values.cat.categories if (values == x).any()]
	elif is_numeric:
		segment_list = sorted(values.dropna().unique().tolist())
	else:
		segment_list = pd.unique(values.dropna()).tolist()

	segment_rank = {x: i + 1 for i, x in enumerate(segment_list)}
	segment_label = {x: _fmt_bin_num(x) if is_numeric else str(x) for x in segment_list}

	temp = ds.assign(
		_xform_old_feature = values,
		_xform_bin_order = values.astype(object).map(segment_rank).astype(float),
		_xform_bin_label = values.astype(object).map(segment_label)
	)

	return temp


def _weighted_mean(ds, keys, cols):
	"""Mean of each col by group, weighted by _xform_weight and skipping missing values."""
	work = ds[keys].copy() if len(keys) > 0 else pd.DataFrame(index = ds.index)

	for c in cols:
		val = ds[c].astype(float)
		has_val = val.notna()
		work[f"_num_{c}"] = (ds["_xform_weight"] * val).where(has_val, 0)
		work[f"_den_{c}"] = ds["_xform_weight"].where(has_val, 0)

	if len(keys) > 0:
		sums = work.groupby(keys, dropna = False, observed = True, sort = False).sum()
	else:
		sums = work.sum().to_frame().T

	return pd.DataFrame(
		{c: sums[f"_num_{c}"] / sums[f"_den_{c}"].replace(0, np.nan) for c in cols},
		index = sums.index
	)


def _summarize_bins(temp, keys, line_cols, is_numeric, total_volume):
	"""One row per bin: feature range, volume, volume share and the (weighted) mean of each line."""
	summary = (
		temp
		.groupby(keys, dropna = False, observed = True, sort = False)
		.agg(
			min_val = ("_xform_old_feature", "min" if is_numeric else "first"),
			max_val = ("_xform_old_feature", "max" if is_numeric else "first"),
			volume = ("_xform_weight", "sum")
		)
	)

	summary["vol_share"] = summary["volume"] / total_volume * 100
	summary = summary.join(_weighted_mean(temp, keys, line_cols))

	return (
		summary
		.reset_index()
		.sort_values("_xform_bin_order", na_position = "last", kind = "stable")
		.reset_index(drop = True)
	)


def _cmyk_to_rgb(cmyk):
	c, m, y, k = [float(v) for v in cmyk]

	if max(c, m, y, k) > 1:
		c, m, y, k = c / 100, m / 100, y / 100, k / 100

	return ((1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))


def _is_cmyk(x):
	return (
		isinstance(x, (list, tuple)) and
		len(x) == 4 and
		all([isinstance(v, (int, float)) and not isinstance(v, bool) for v in x])
	)


def _to_color(x):
	if _is_cmyk(x):
		return _cmyk_to_rgb(x)

	return mcolors.to_rgba(x)


def _parse_linecolors(linecolors):
	"""linecolors may be a color, a list of colors, a {column: {value: color}} dict, or that dict as JSON text or a .json file."""
	if isinstance(linecolors, str):
		text = linecolors.strip()

		if text.startswith("{") or text.startswith("["):
			return json.loads(text)

		if text.lower().endswith(".json") and os.path.exists(text):
			with open(text) as f:
				return json.load(f)

	return linecolors


def _pick_line_colors(linecolors, lookup_col, line_names, palette):
	"""
	Colors for the secondary lines, in line_names order.

	A list is recycled when shorter than line_names; a dict is read as
	linecolors[lookup_col][name] (group lines) or linecolors[name] (column lines).
	Anything not covered falls back to the default palette.
	"""
	n = len(line_names)
	default_colors = _pick_colors(palette, n + 1)[1:] or palette[1:]
	colors = [default_colors[i % len(default_colors)] for i in range(n)]

	linecolors = _parse_linecolors(linecolors)

	if linecolors is None or n == 0:
		return colors

	if isinstance(linecolors, dict):
		lookup = linecolors.get(lookup_col, {}) if lookup_col is not None else linecolors

		if not isinstance(lookup, dict):
			lookup = {}

		lookup = {str(k): v for k, v in lookup.items()}

		for i, name in enumerate(line_names):
			val = lookup.get(str(name))

			if val is not None and not isinstance(val, dict):
				colors[i] = _to_color(val)

		return colors

	if isinstance(linecolors, (list, tuple)) and not _is_cmyk(linecolors):
		color_list = [_to_color(x) for x in linecolors]
	else:
		color_list = [_to_color(linecolors)]

	if len(color_list) == 0:
		return colors

	return [color_list[i % len(color_list)] for i in range(n)]


def _make_title(feature, target, morelines):
	title = f"{feature} vs {target}"

	if len(morelines) > 0:
		title = title + ", by " + ", ".join([str(x) for x in morelines])

	return title


def _style_axes(ax1, ax2, show_volume):
	"""Golden-ratio plot area, no top border, gray volume axis."""
	for ax in [ax1, ax2]:
		ax.set_box_aspect(1 / GOLDEN_RATIO)
		ax.spines["top"].set_visible(False)

	# ax1 sits on top of ax2, so its own right spine would cover the gray one
	ax1.spines["right"].set_visible(False)
	ax2.spines["left"].set_visible(False)

	if not show_volume:
		ax2.axis("off")
		return

	ax2.spines["right"].set_color(VOLUME_COLOR)
	ax2.tick_params(axis = "y", colors = VOLUME_COLOR)
	ax2.set_ylabel("Volume", color = VOLUME_COLOR)
	ax2.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))


def _draw_volume(ax2, xpos, volume):
	ax2.bar(xpos, volume, color = "lightgray", alpha = 0.5, zorder = 1)

	top = float(np.nanmax(volume)) if len(volume) > 0 else 0
	ax2.set_ylim(0, max(top * VOLUME_HEADROOM, 1))


def _draw_average(ax1, avg_target_rate):
	"""Faint dotted average line under the data lines, labelled at the right axis on a white patch."""
	if avg_target_rate is None or pd.isna(avg_target_rate):
		return

	ax1.axhline(
		avg_target_rate,
		color = AVERAGE_COLOR,
		linestyle = ":",
		alpha = 0.5,
		linewidth = 1,
		zorder = 2
	)

	ax1.text(
		0.99,
		avg_target_rate,
		f"Average = {avg_target_rate:,.2f}",
		transform = ax1.get_yaxis_transform(),      # x in axes fraction, y in data units
		ha = "right",
		va = "center",
		fontsize = 8,
		fontstyle = "italic",
		color = AVERAGE_COLOR,
		zorder = 10,
		bbox = {"facecolor": "white", "edgecolor": "none", "boxstyle": "square,pad=0.6"}
	)


def _set_rate_limits(ax1, target_values, plotted_values):
	"""Fix the rate axis to [0, 1] when the target and every plotted line lie in [0, 1]."""
	t = pd.Series(target_values, dtype = float).dropna()
	p = pd.Series(np.asarray(plotted_values, dtype = float).ravel()).dropna()

	if len(t) > 0 and t.between(0, 1).all() and p.between(0, 1).all():
		ax1.set_ylim(0, 1)


def MakeXformGraph(
	ds,
	feature,
	target,
	path,
	minmax = None,
	fixpoints = None,
	morelines = None,
	linetypes = "column",
	prediction = None,
	tag = "",
	show = True,
	save = True,
	figsize = (12, 7.5),
	dpi = 150,
	linecolors = None,
	preagg = False,
	volume = None
):
	os.makedirs(path, exist_ok = True)

	morelines = _as_list(morelines)
	prediction = _as_list(prediction)
	title = _make_title(feature, target, morelines)

	if len(prediction) > 0:
		morelines = morelines + prediction
		linetypes = "column"

	if linetypes in [None, "", []]:
		linetypes = "column"

	if isinstance(linetypes, list):
		linetypes = linetypes[0] if len(linetypes) > 0 else "column"

	if linetypes not in ["column", "group"]:
		raise ValueError("linetypes must be 'column' or 'group'.")

	if preagg and volume is not None and volume in [feature, target] + morelines:
		raise ValueError("volume must be its own column, not the feature, target or a moreline.")

	required_cols = [feature, target] + morelines

	if preagg and volume is not None:
		required_cols = required_cols + [volume]

	required_cols = list(dict.fromkeys([x for x in required_cols if x not in [None, ""]]))

	work = ds[required_cols]

	if not preagg:
		work = _apply_minmax(work, feature, minmax)

	# granular rows weigh 1 each; preaggregated rows weigh their volume (or 1 if none is given)
	if preagg and volume is not None:
		work = work.assign(_xform_weight = work[volume].astype(float).fillna(0))
	else:
		work = work.assign(_xform_weight = 1.0)

	total_rows = len(work)
	total_volume = work["_xform_weight"].sum()
	avg_target_rate = _weighted_mean(work, [], [target])[target].iloc[0]

	unique_values = work[feature].nunique(dropna = True)
	is_numeric = _is_numeric_col(work, feature)

	if unique_values > 15:
		num_bins = int(math.ceil(15 + math.log2(unique_values - 15) / 2))
	else:
		num_bins = unique_values

	if preagg:
		temp = _build_preagg_bins(
			ds = work,
			feature = feature,
			is_numeric = is_numeric
		)
	elif is_numeric:
		temp = _build_numeric_bins(
			ds = work,
			feature = feature,
			fixpoints = fixpoints,
			unique_values = unique_values
		)
	else:
		temp = _build_categorical_bins(
			ds = work,
			feature = feature,
			total_rows = total_rows,
			num_bins = num_bins
		)

	# rows with a missing feature form a last bin, as Spark's null group does
	temp = temp.assign(_xform_bin_label = temp["_xform_bin_label"].fillna("Missing"))

	keys = ["_xform_bin_order", "_xform_bin_label"]
	show_volume = not (preagg and volume is None)

	fig, ax1 = plt.subplots(figsize = figsize)
	plt.grid(False)

	ax2 = ax1.twinx()

	ax1.set_zorder(ax2.get_zorder() + 1)
	ax1.patch.set_visible(False)

	if linetypes == "column":
		line_cols = list(dict.fromkeys([target] + morelines))

		grouped_df = _summarize_bins(temp, keys, line_cols, is_numeric, total_volume)
		pdf = grouped_df
		xvals = pdf["_xform_bin_label"].astype(str).tolist()
		xpos = np.arange(len(pdf))

		if show_volume:
			_draw_volume(ax2, xpos, pdf["volume"])

		more_cols = line_cols[1:]
		colors = _pick_line_colors(linecolors, None, more_cols, COLUMN_COLORS)

		for i, c in enumerate(more_cols):
			ax1.plot(
				xpos,
				pdf[c],
				color = colors[i],
				linewidth = MORELINE_LINEWIDTH,
				linestyle = "-",
				zorder = 3
			)

		ax1.plot(
			xpos,
			pdf[target],
			color = OVERALL_COLOR,
			linewidth = OVERALL_LINEWIDTH,
			linestyle = "-",
			zorder = 4
		)

		ax1.set_ylabel("Rate / Average Value")
		plotted_values = pdf[line_cols].to_numpy()

	else:
		if len(morelines) != 1:
			raise ValueError("When linetypes = 'group', morelines must contain exactly one grouping column.")

		group_col = morelines[0]

		base_df = _summarize_bins(temp, keys, [target], is_numeric, total_volume)

		group_df = (
			_weighted_mean(temp, keys + [group_col], [target])
			.rename(columns = {target: "group_target_rate"})
			.reset_index()
		)

		pdf = base_df
		group_pdf = group_df.dropna(subset = ["group_target_rate"])
		xvals = pdf["_xform_bin_label"].astype(str).tolist()
		xpos = np.arange(len(pdf))
		label_to_xpos = dict(zip(xvals, xpos))

		if show_volume:
			_draw_volume(ax2, xpos, pdf["volume"])

		group_values = sorted(group_pdf[group_col].dropna().astype(str).unique().tolist())
		colors = _pick_line_colors(linecolors, group_col, group_values, GROUP_COLORS)

		for i, gv in enumerate(group_values):
			tmp = group_pdf[group_pdf[group_col].astype(str) == gv].copy()
			tmp["_xpos"] = tmp["_xform_bin_label"].astype(str).map(label_to_xpos)
			tmp = tmp.dropna(subset = ["_xpos"]).sort_values("_xpos")

			ax1.plot(
				tmp["_xpos"],
				tmp["group_target_rate"],
				color = colors[i],
				linewidth = MORELINE_LINEWIDTH,
				linestyle = "-",
				zorder = 3
			)

		ax1.plot(
			xpos,
			pdf[target],
			color = OVERALL_COLOR,
			linewidth = OVERALL_LINEWIDTH,
			linestyle = "-",
			zorder = 4
		)

		ax1.set_ylabel(f"{target} Rate")
		plotted_values = np.concatenate([pdf[target].to_numpy(), group_pdf["group_target_rate"].to_numpy()])

	_set_rate_limits(ax1, work[target], plotted_values)
	_draw_average(ax1, avg_target_rate)
	_style_axes(ax1, ax2, show_volume)

	ax1.set_xticks(xpos)
	ax1.set_xticklabels(xvals, rotation = 330)
	ax1.set_xlabel(feature)

	for ax in [ax1, ax2]:
		legend = ax.get_legend()

		if legend is not None:
			legend.remove()

	ax1.set_title(title)
	plt.tight_layout()

	filename = os.path.join(
		path,
		f"XForm_{_clean_name(feature)}_{_clean_name(target)}_{_clean_name(tag)}.png"
	)

	if save:
		plt.savefig(filename, bbox_inches = "tight", dpi = dpi)

	if show:
		plt.show()
	else:
		plt.close(fig)

	return {
		"fig": fig,
		"grouped_df": grouped_df if linetypes == "column" else base_df,
		"filename": filename
	}


def xform(
	ds,
	feature,
	target,
	path,
	minmax = None,
	fixpoints = None,
	morelines = None,
	linetypes = None,
	prediction = None,
	tag = "",
	show = True,
	save = True,
	figsize = (12, 7.5),
	dpi = 150,
	linecolors = None,
	preagg = False,
	volume = None
):
	"""
	Plot binned feature-vs-target graphs from a pandas DataFrame; one graph per (feature, target) pair.

	Same arguments as codelib.spark_xform.xform, plus:

	linecolors  Colors for the morelines lines (the overall line is always black):
	            a color, a list of colors (hex strings or CMYK 4-tuples, recycled
	            when short), or a {moreline column: {value: color}} dict, which may
	            also be given as JSON text or a path to a .json file.
	preagg      False (default): ds is granular, one row per observation, and is
	            binned and aggregated. True: ds is already aggregated, one row per
	            feature value (and moreline value); each feature value is a bin and
	            the values are plotted as given. minmax and fixpoints are ignored.
	volume      With preagg = True, the column holding each row's volume. It draws
	            the bars and weights the overall line; without it there are no bars.
	"""
	feature_list = _as_list(feature)
	target_list = _as_list(target)

	g = len(feature_list) * len(target_list)

	minmax_list = _normalize_per_plot_arg(minmax, g)
	fixpoints_list = _normalize_per_plot_arg(fixpoints, g)
	morelines_list = _normalize_per_plot_arg(morelines, g)
	linetypes_list = _normalize_per_plot_arg(linetypes, g)
	prediction_list = _normalize_per_plot_arg(prediction, g)
	linecolors_list = _normalize_per_plot_arg(linecolors, g)

	results = []
	i = 0

	for targ in target_list:
		for feat in feature_list:
			this_linetype = linetypes_list[i]

			if this_linetype in [None, "", []]:
				this_linetype = "column"

			result = MakeXformGraph(
				ds = ds,
				feature = feat,
				target = targ,
				path = path,
				minmax = minmax_list[i],
				fixpoints = fixpoints_list[i],
				morelines = morelines_list[i],
				linetypes = this_linetype,
				prediction = prediction_list[i],
				tag = tag,
				show = show,
				save = save,
				figsize = figsize,
				dpi = dpi,
				linecolors = linecolors_list[i],
				preagg = preagg,
				volume = volume
			)

			results.append(result)
			i = i + 1

	return results


# package-level names, so they don't clash with codelib.xform (Spark)
pandas_xform = xform
MakePandasXformGraph = MakeXformGraph
