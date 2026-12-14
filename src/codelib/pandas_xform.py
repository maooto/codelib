"""
pandas_xform / MakePandasXformGraph: binned feature-vs-target graphs for pandas DataFrames.

The same binning as codelib.spark_xform.xform, without PySpark.

Requires matplotlib:  pip install "codelib[plot]"
"""

import math
import os
import re

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

__all__ = ["pandas_xform", "MakePandasXformGraph"]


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

GOLDEN_RATIO = (1 + math.sqrt(5)) / 2
VOLUME_COLOR = "gray"
AVERAGE_COLOR = "red"
VOLUME_HEADROOM = 1.6       # volume axis top = tallest bar x this, so the tallest bar fills ~5/8 of the height
MISSING_LABEL = "Missing"
OTHERS_LABEL = "All others"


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


def _num_bins(unique_values):
	if unique_values > 15:
		return int(math.ceil(15 + math.log2(unique_values - 15) / 2))

	return unique_values


def _normalize_fixpoint_specs(fixpoints):
	fixpoints = _as_list(fixpoints)
	specs = []

	for item in fixpoints:
		if isinstance(item, list) and len(item) == 2:
			low = float(item[0])
			high = float(item[1])

			if low > high:
				raise ValueError("Each fixpoints range must be supplied as [low, high].")

			specs.append({"raw": item, "low": low, "high": high, "type": "range"})

		else:
			val = float(item)
			specs.append({"raw": item, "low": val, "high": val, "type": "point"})

	specs = sorted(specs, key = lambda x: (x["low"], x["high"]))

	for i in range(1, len(specs)):
		if specs[i]["low"] <= specs[i - 1]["high"]:
			raise ValueError(
				"fixpoints must be mutually exclusive. Exact fixpoints and range endpoints are inclusive, so overlapping or duplicate fixpoints are not allowed."
			)

	return specs


def _fixed_bin_mask(x, spec):
	if spec["type"] == "range":
		return (x >= spec["low"]) & (x <= spec["high"])

	return x == spec["low"]


def _fixed_bin_label(spec):
	if spec["type"] == "range":
		return f"{_fmt_bin_num(spec['low'])} <= x <= {_fmt_bin_num(spec['high'])}"

	return f"x = {_fmt_bin_num(spec['low'])}"


def _open_interval_mask(x, lower = None, upper = None):
	mask = pd.Series(True, index = x.index)

	if lower is not None:
		mask = mask & (x > lower)

	if upper is not None:
		mask = mask & (x < upper)

	return mask


def _interval_summary(x, mask):
	vals = x[mask]

	return {
		"n": int(vals.count()),
		"min_val": vals.min() if vals.count() > 0 else None,
		"max_val": vals.max() if vals.count() > 0 else None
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

		raw_allocations.append(
			{
				"name": seg["name"],
				"base": max(1, int(math.floor(raw))),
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


def _tail_bin_specs(x, lower, upper, observed_min, observed_max, n_bins):
	if observed_min is None or observed_max is None:
		return []

	n_bins = int(max(n_bins, 1))

	if n_bins == 1 or float(observed_min) == float(observed_max):
		if lower is None and upper is not None:
			label = f"x < {_fmt_bin_num(upper)}"
		elif lower is not None and upper is None:
			label = f"x > {_fmt_bin_num(lower)}"
		elif lower is not None and upper is not None:
			label = f"{_fmt_bin_num(lower)} < x < {_fmt_bin_num(upper)}"
		else:
			label = f"x = {_fmt_bin_num(observed_min)}"

		return [{"mask": _open_interval_mask(x, lower, upper), "label": label}]

	bin_specs = []

	if lower is None and upper is not None:
		start = float(observed_min)
		end = float(upper)

		if end <= start:
			return _tail_bin_specs(x, lower, upper, observed_min, observed_max, 1)

		bounds = np.linspace(start, end, n_bins + 1)

		for i in range(n_bins):
			lo = float(bounds[i])
			hi = float(bounds[i + 1])

			bin_specs.append(
				{
					"mask": (x >= lo) & (x < hi),
					"label": f"{_fmt_bin_num(lo)} <= x < {_fmt_bin_num(hi)}"
				}
			)

	elif lower is not None and upper is None:
		start = float(lower)
		end = float(observed_max)

		if end <= start:
			return _tail_bin_specs(x, lower, upper, observed_min, observed_max, 1)

		bounds = np.linspace(start, end, n_bins + 1)

		for i in range(n_bins):
			lo = float(bounds[i])
			hi = float(bounds[i + 1])
			first = i == 0
			last = i == n_bins - 1

			lower_mask = (x > lo) if first else (x >= lo)
			upper_mask = (x <= hi) if last else (x < hi)
			lower_symbol = "<" if first else "<="
			upper_symbol = "<=" if last else "<"

			bin_specs.append(
				{
					"mask": lower_mask & upper_mask,
					"label": f"{_fmt_bin_num(lo)} {lower_symbol} x {upper_symbol} {_fmt_bin_num(hi)}"
				}
			)

	else:
		return _tail_bin_specs(x, lower, upper, observed_min, observed_max, 1)

	return bin_specs


def _apply_minmax(ds, feature, minmax):
	if minmax is None:
		return ds

	if len(minmax) != 2:
		raise ValueError("minmax must be None or a 2-element list: [floor, cap].")

	ds = ds.copy()
	ds[feature] = ds[feature].clip(lower = float(minmax[0]), upper = float(minmax[1]))
	return ds


def _add_missing_bin(order, label, x):
	"""Rows whose feature is missing go to a last 'Missing' bin."""
	missing = x.isna()

	if missing.any():
		order = order.where(~missing, order.max() + 1 if order.notna().any() else 1)
		label = label.where(~missing, MISSING_LABEL)

	return order, label


def _build_numeric_bins(ds, feature, fixpoints, unique_values):
	"""Return the feature as float plus a bin order and bin label for each row."""
	fixpoint_specs = _normalize_fixpoint_specs(fixpoints)
	num_bins = _num_bins(unique_values)
	x = ds[feature].astype(float)

	order = pd.Series(np.nan, index = ds.index)
	label = pd.Series(None, index = ds.index, dtype = object)

	if len(fixpoint_specs) == 0:
		min_val = x.min()
		max_val = x.max()

		if pd.isna(min_val) or min_val == max_val:
			order[x.notna()] = 1
			label[x.notna()] = x[x.notna()].map(lambda v: f"x = {_fmt_bin_num(round(v, 4))}")

		else:
			bin_width = (float(max_val) - float(min_val)) / num_bins
			idx = (np.floor((x - min_val) / bin_width) + 1).clip(1, num_bins)
			lower = min_val + (idx - 1) * bin_width
			upper = min_val + idx * bin_width

			order = idx
			label = pd.Series(
				[
					None if pd.isna(i) else f"{_fmt_bin_num(round(lo, 4))} - {_fmt_bin_num(round(hi, 4))}"
					for i, lo, hi in zip(idx, lower, upper)
				],
				index = ds.index,
				dtype = object
			)

		order, label = _add_missing_bin(order, label, x)
		return x, order, label

	segments = []
	first_spec = fixpoint_specs[0]
	last_spec = fixpoint_specs[-1]

	before = _interval_summary(x, x < first_spec["low"])

	if before["n"] > 0:
		segments.append(
			{"name": "before_first_fixpoint", "kind": "tail", "lower": None, "upper": first_spec["low"], **before}
		)

	for i in range(len(fixpoint_specs) - 1):
		prev_spec = fixpoint_specs[i]
		next_spec = fixpoint_specs[i + 1]

		if prev_spec["high"] < next_spec["low"]:
			gap = _interval_summary(x, (x > prev_spec["high"]) & (x < next_spec["low"]))

			if gap["n"] > 0:
				segments.append(
					{"name": f"gap_after_{i}", "kind": "gap", "lower": prev_spec["high"], "upper": next_spec["low"], **gap}
				)

	after = _interval_summary(x, x > last_spec["high"])

	if after["n"] > 0:
		segments.append(
			{"name": "after_last_fixpoint", "kind": "tail", "lower": last_spec["high"], "upper": None, **after}
		)

	gap_segments = [s for s in segments if s["kind"] == "gap"]
	tail_segments = [s for s in segments if s["kind"] == "tail"]

	interval_budget = int(max(num_bins - len(fixpoint_specs), 1))
	tail_budget = int(max(interval_budget - len(gap_segments), 0))
	tail_allocations = _allocate_tail_bins(tail_segments, tail_budget)

	def tail_specs(seg):
		return _tail_bin_specs(
			x, seg["lower"], seg["upper"], seg["min_val"], seg["max_val"], tail_allocations[seg["name"]]
		)

	bin_specs = []
	before_segment = next((s for s in segments if s["name"] == "before_first_fixpoint"), None)

	if before_segment is not None:
		bin_specs = bin_specs + tail_specs(before_segment)

	for i, spec in enumerate(fixpoint_specs):
		bin_specs.append({"mask": _fixed_bin_mask(x, spec), "label": _fixed_bin_label(spec)})

		gap_segment = next((s for s in segments if s["name"] == f"gap_after_{i}"), None)

		if gap_segment is not None:
			bin_specs.append(
				{
					"mask": _open_interval_mask(x, gap_segment["lower"], gap_segment["upper"]),
					"label": f"{_fmt_bin_num(gap_segment['lower'])} < x < {_fmt_bin_num(gap_segment['upper'])}"
				}
			)

	after_segment = next((s for s in segments if s["name"] == "after_last_fixpoint"), None)

	if after_segment is not None:
		bin_specs = bin_specs + tail_specs(after_segment)

	# first matching bin wins, as in a chain of F.when(...)
	for i, spec in enumerate(bin_specs):
		hit = spec["mask"] & order.isna()
		order[hit] = i + 1
		label[hit] = spec["label"]

	order, label = _add_missing_bin(order, label, x)
	return x, order, label


def _build_categorical_bins(ds, feature, num_bins):
	"""
	Keep the num_bins most common values with more than 1% of rows; the rest are 'All others'.

	Bins run in the column's category order if it is a pandas Categorical,
	otherwise from most to least common.
	"""
	x = ds[feature]
	share = x.value_counts(normalize = True, dropna = True)
	kept = share[share > 0.01].index[:num_bins].tolist()

	if isinstance(x.dtype, pd.CategoricalDtype):
		kept = [c for c in x.cat.categories if c in kept]

	rank = {v: i + 1 for i, v in enumerate(kept)}

	order = x.map(rank)
	label = x.astype(object).where(order.notna(), OTHERS_LABEL).astype(str)
	order = order.astype(float).fillna(len(kept) + 1)

	return x, order, label


def _bin_feature(work, feature, fixpoints):
	unique_values = work[feature].nunique(dropna = True)
	is_numeric = pd.api.types.is_numeric_dtype(work[feature]) and not pd.api.types.is_bool_dtype(work[feature])

	if is_numeric:
		x, order, label = _build_numeric_bins(work, feature, fixpoints, unique_values)
	else:
		x, order, label = _build_categorical_bins(work, feature, _num_bins(unique_values))

	return work.assign(_xform_old_feature = x, _xform_bin_order = order, _xform_bin_label = label), is_numeric


def _style_axes(ax1, ax2):
	"""Golden-ratio plot area, no top border, gray volume axis."""
	for ax in [ax1, ax2]:
		ax.set_box_aspect(1 / GOLDEN_RATIO)
		ax.spines["top"].set_visible(False)

	# ax1 sits on top of ax2, so its own right spine would cover the gray one
	ax1.spines["right"].set_visible(False)
	ax2.spines["left"].set_visible(False)

	ax2.spines["right"].set_color(VOLUME_COLOR)
	ax2.tick_params(axis = "y", colors = VOLUME_COLOR)
	ax2.set_ylabel("Volume", color = VOLUME_COLOR)
	ax2.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))


def _draw_volume(ax2, xpos, volume):
	ax2.bar(xpos, volume, color = "lightgray", alpha = 0.5, zorder = 1)

	top = float(np.nanmax(volume)) if len(volume) > 0 else 0
	ax2.set_ylim(0, max(top * VOLUME_HEADROOM, 1))


def _draw_average(ax1, avg_target_rate):
	"""Faint dotted average line under the data lines, labelled in the middle on a white patch."""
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
		0.5,
		avg_target_rate,
		f"Average = {avg_target_rate:,.2f}",
		transform = ax1.get_yaxis_transform(),      # x in axes fraction, y in data units
		ha = "center",
		va = "center",
		fontsize = 8,
		fontstyle = "italic",
		color = AVERAGE_COLOR,
		zorder = 10,
		bbox = {"facecolor": "white", "edgecolor": "none", "boxstyle": "square,pad=0.6"}
	)


def _set_rate_limits(ax1, target_values, plotted_values):
	"""Fix the rate axis to [0, 1] when the target and every plotted line lie in [0, 1]."""
	t = pd.Series(target_values).dropna()
	p = pd.Series(np.asarray(plotted_values, dtype = float).ravel()).dropna()

	if len(t) > 0 and t.between(0, 1).all() and p.between(0, 1).all():
		ax1.set_ylim(0, 1)


def _make_title(feature, target, morelines):
	title = f"{feature} vs {target}"

	if len(morelines) > 0:
		title = title + ", by " + ", ".join([str(m) for m in morelines])

	return title


def MakePandasXformGraph(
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
	dpi = 150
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

	required_cols = list(dict.fromkeys([c for c in [feature, target] + morelines if c not in [None, ""]]))

	work = ds[required_cols]
	work = _apply_minmax(work, feature, minmax)

	total_rows = len(work)
	avg_target_rate = work[target].mean()

	temp, is_numeric = _bin_feature(work, feature, fixpoints)
	keys = ["_xform_bin_order", "_xform_bin_label"]

	base_aggs = {
		"min_val": ("_xform_old_feature", "min" if is_numeric else "first"),
		"max_val": ("_xform_old_feature", "max" if is_numeric else "first"),
		"volume": ("_xform_old_feature", "size")
	}

	fig, ax1 = plt.subplots(figsize = figsize)
	plt.grid(False)
	ax2 = ax1.twinx()

	ax1.set_zorder(ax2.get_zorder() + 1)
	ax1.patch.set_visible(False)

	if linetypes == "column":
		line_cols = [target] + morelines

		grouped_df = (
			temp
			.groupby(keys, dropna = False)
			.agg(**base_aggs, **{c: (c, "mean") for c in line_cols})
			.reset_index()
			.sort_values("_xform_bin_order")
			.reset_index(drop = True)
		)
		grouped_df["vol_share"] = grouped_df["volume"] / total_rows * 100

		xpos = np.arange(len(grouped_df))
		_draw_volume(ax2, xpos, grouped_df["volume"])

		colors = _pick_colors(COLUMN_COLORS, len(line_cols))
		linewidth = 2.75 if len(line_cols) == 1 else 1.75

		for i, c in enumerate(line_cols):
			ax1.plot(xpos, grouped_df[c], color = colors[i], linewidth = linewidth, linestyle = "-", zorder = 3)

		ax1.set_ylabel("Rate / Average Value")
		plotted_values = grouped_df[line_cols].to_numpy()

	else:
		if len(morelines) != 1:
			raise ValueError("When linetypes = 'group', morelines must contain exactly one grouping column.")

		group_col = morelines[0]

		grouped_df = (
			temp
			.groupby(keys, dropna = False)
			.agg(**base_aggs, **{target: (target, "mean")})
			.reset_index()
			.sort_values("_xform_bin_order")
			.reset_index(drop = True)
		)
		grouped_df["vol_share"] = grouped_df["volume"] / total_rows * 100

		group_pdf = (
			temp
			.groupby(keys + [group_col], observed = True)[target]
			.mean()
			.rename("group_target_rate")
			.reset_index()
		)

		xpos = np.arange(len(grouped_df))
		order_to_xpos = dict(zip(grouped_df["_xform_bin_order"].tolist(), xpos))
		_draw_volume(ax2, xpos, grouped_df["volume"])

		group_values = sorted(group_pdf[group_col].dropna().astype(str).unique().tolist())
		colors = _pick_colors(GROUP_COLORS, len(group_values) + 1)
		linewidth = 2.75 if len(group_values) == 0 else 1.75

		ax1.plot(xpos, grouped_df[target], color = colors[0], linewidth = linewidth, linestyle = "-", zorder = 3)

		for i, gv in enumerate(group_values):
			tmp = group_pdf[group_pdf[group_col].astype(str) == gv].copy()
			tmp["_xpos"] = tmp["_xform_bin_order"].map(order_to_xpos)
			tmp = tmp.dropna(subset = ["_xpos"]).sort_values("_xform_bin_order")

			ax1.plot(
				tmp["_xpos"],
				tmp["group_target_rate"],
				color = colors[min(i + 1, len(colors) - 1)],
				linewidth = linewidth,
				linestyle = "-",
				zorder = 3
			)

		ax1.set_ylabel(f"{target} Rate")
		plotted_values = np.concatenate([grouped_df[target].to_numpy(), group_pdf["group_target_rate"].to_numpy()])

	_set_rate_limits(ax1, work[target], plotted_values)
	_draw_average(ax1, avg_target_rate)
	_style_axes(ax1, ax2)

	ax1.set_xticks(xpos)
	ax1.set_xticklabels(grouped_df["_xform_bin_label"].astype(str).tolist(), rotation = 330)
	ax1.set_xlabel(feature)

	for ax in [ax1, ax2]:
		legend = ax.get_legend()

		if legend is not None:
			legend.remove()

	ax1.set_title(title)
	plt.tight_layout()

	filename = os.path.join(path, f"XForm_{_clean_name(feature)}_{_clean_name(target)}_{_clean_name(tag)}.png")

	if save:
		plt.savefig(filename, bbox_inches = "tight", dpi = dpi)

	if show:
		plt.show()
	else:
		plt.close(fig)

	return {
		"fig": fig,
		"grouped_df": grouped_df,
		"filename": filename
	}


def pandas_xform(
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
	dpi = 150
):
	"""
	Plot binned feature-vs-target graphs from a pandas DataFrame.

	Same arguments as codelib.xform. One graph per (feature, target) pair;
	per-plot arguments may be given as a list with one entry per graph.
	"""
	feature_list = _as_list(feature)
	target_list = _as_list(target)

	g = len(feature_list) * len(target_list)

	minmax_list = _normalize_per_plot_arg(minmax, g)
	fixpoints_list = _normalize_per_plot_arg(fixpoints, g)
	morelines_list = _normalize_per_plot_arg(morelines, g)
	linetypes_list = _normalize_per_plot_arg(linetypes, g)
	prediction_list = _normalize_per_plot_arg(prediction, g)

	results = []
	i = 0

	for targ in target_list:
		for feat in feature_list:
			this_linetype = linetypes_list[i]

			if this_linetype in [None, "", []]:
				this_linetype = "column"

			results.append(
				MakePandasXformGraph(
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
					dpi = dpi
				)
			)
			i = i + 1

	return results
