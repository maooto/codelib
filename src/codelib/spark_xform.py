"""
xform / MakeXformGraph: binned feature-vs-target graphs for PySpark DataFrames.

Requires the optional Spark dependencies:  pip install "codelib[spark]"
"""

import math
import os
import re

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

__all__ = ["xform", "MakeXformGraph"]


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
	dtype = [f.dataType for f in ds.schema.fields if f.name == colname][0]
	return isinstance(dtype, NumericType)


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


def _make_fixed_bin_condition(colname, spec):
	if spec["type"] == "range":
		return (
			(F.col(colname) >= F.lit(float(spec["low"]))) &
			(F.col(colname) <= F.lit(float(spec["high"])))
		)

	return F.col(colname) == F.lit(float(spec["low"]))


def _make_fixed_bin_label(spec):
	if spec["type"] == "range":
		return f"{_fmt_bin_num(spec['low'])} <= x <= {_fmt_bin_num(spec['high'])}"

	return f"x = {_fmt_bin_num(spec['low'])}"


def _make_open_interval_condition(colname, lower = None, upper = None):
	cond = F.lit(True)

	if lower is not None:
		cond = cond & (F.col(colname) > F.lit(float(lower)))

	if upper is not None:
		cond = cond & (F.col(colname) < F.lit(float(upper)))

	return cond


def _collect_interval_summary(ds, cond):
	row = (
		ds
		.filter(cond)
		.agg(
			F.count(F.lit(1)).alias("n"),
			F.min("_xform_old_feature").alias("min_val"),
			F.max("_xform_old_feature").alias("max_val")
		)
		.collect()[0]
	)

	return {
		"n": row["n"],
		"min_val": row["min_val"],
		"max_val": row["max_val"]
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


def _make_tail_bin_specs(colname, lower, upper, observed_min, observed_max, n_bins):
	if observed_min is None or observed_max is None:
		return []

	n_bins = int(max(n_bins, 1))

	if n_bins == 1 or float(observed_min) == float(observed_max):
		cond = _make_open_interval_condition(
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
			return _make_tail_bin_specs(colname, lower, upper, observed_min, observed_max, 1)

		bounds = np.linspace(start, end, n_bins + 1)

		for i in range(n_bins):
			lo = float(bounds[i])
			hi = float(bounds[i + 1])

			cond = (
				(F.col(colname) >= F.lit(lo)) &
				(F.col(colname) < F.lit(hi))
			)

			label = f"{_fmt_bin_num(lo)} <= x < {_fmt_bin_num(hi)}"

			bin_specs.append({"cond": cond, "label": label})

	elif lower is not None and upper is None:
		start = float(lower)
		end = float(observed_max)

		if end <= start:
			return _make_tail_bin_specs(colname, lower, upper, observed_min, observed_max, 1)

		bounds = np.linspace(start, end, n_bins + 1)

		for i in range(n_bins):
			lo = float(bounds[i])
			hi = float(bounds[i + 1])

			lower_cond = F.col(colname) > F.lit(lo) if i == 0 else F.col(colname) >= F.lit(lo)
			upper_cond = F.col(colname) <= F.lit(hi) if i == n_bins - 1 else F.col(colname) < F.lit(hi)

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
		return _make_tail_bin_specs(colname, lower, upper, observed_min, observed_max, 1)

	return bin_specs


def _apply_minmax(ds, feature, minmax):
	if minmax is None:
		return ds

	if len(minmax) != 2:
		raise ValueError("minmax must be None or a 2-element list: [floor, cap].")

	floor_val = float(minmax[0])
	cap_val = float(minmax[1])

	return ds.withColumn(
		feature,
		F.when(F.col(feature) < floor_val, F.lit(floor_val))
		.when(F.col(feature) > cap_val, F.lit(cap_val))
		.otherwise(F.col(feature))
	)


def _build_numeric_bins(ds, feature, fixpoints, unique_values):
	fixpoint_specs = _normalize_fixpoint_specs(fixpoints)

	if unique_values > 15:
		num_bins = int(math.ceil(15 + math.log2(unique_values - 15) / 2))
	else:
		num_bins = unique_values

	temp = ds.withColumn("_xform_old_feature", F.col(feature).cast("double"))

	if len(fixpoint_specs) == 0:
		bounds = temp.agg(
			F.min("_xform_old_feature").alias("_min"),
			F.max("_xform_old_feature").alias("_max")
		).collect()[0]

		min_val = bounds["_min"]
		max_val = bounds["_max"]

		if min_val is None or max_val is None or min_val == max_val:
			bin_order_expr = F.lit(1)
			bin_label_expr = F.concat(
				F.lit("x = "),
				F.round(F.col("_xform_old_feature"), 4).cast("string")
			)

			return (
				temp
				.withColumn("_xform_bin_order", bin_order_expr)
				.withColumn("_xform_bin_label", bin_label_expr)
			)

		bin_width = (float(max_val) - float(min_val)) / num_bins

		raw_idx = F.floor((F.col("_xform_old_feature") - F.lit(float(min_val))) / F.lit(float(bin_width))) + F.lit(1)
		interval_idx = F.least(F.greatest(raw_idx, F.lit(1)), F.lit(num_bins))
		lower_expr = F.lit(float(min_val)) + (interval_idx - F.lit(1)) * F.lit(float(bin_width))
		upper_expr = F.lit(float(min_val)) + interval_idx * F.lit(float(bin_width))

		interval_label = F.concat_ws(
			" - ",
			F.round(lower_expr, 4).cast("string"),
			F.round(upper_expr, 4).cast("string")
		)

		return (
			temp
			.withColumn("_xform_bin_order", interval_idx)
			.withColumn("_xform_bin_label", interval_label)
		)

	segments = []
	first_spec = fixpoint_specs[0]
	last_spec = fixpoint_specs[-1]

	before_cond = F.col("_xform_old_feature") < F.lit(float(first_spec["low"]))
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
				(F.col("_xform_old_feature") > F.lit(float(prev_spec["high"]))) &
				(F.col("_xform_old_feature") < F.lit(float(next_spec["low"])))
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

	after_cond = F.col("_xform_old_feature") > F.lit(float(last_spec["high"]))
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
				"cond": _make_fixed_bin_condition("_xform_old_feature", spec),
				"label": _make_fixed_bin_label(spec)
			}
		)

		gap_segment = next((x for x in segments if x["name"] == f"gap_after_{i}"), None)

		if gap_segment is not None:
			bin_specs.append(
				{
					"cond": _make_open_interval_condition(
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
			colname = "_xform_old_feature",
			lower = after_segment["lower"],
			upper = after_segment["upper"],
			observed_min = after_segment["min_val"],
			observed_max = after_segment["max_val"],
			n_bins = tail_allocations[after_segment["name"]]
		)

	bin_order_expr = None
	bin_label_expr = None

	for i, spec in enumerate(bin_specs):
		this_order = F.lit(i + 1)
		this_label = F.lit(spec["label"])

		if bin_order_expr is None:
			bin_order_expr = F.when(spec["cond"], this_order)
			bin_label_expr = F.when(spec["cond"], this_label)
		else:
			bin_order_expr = bin_order_expr.when(spec["cond"], this_order)
			bin_label_expr = bin_label_expr.when(spec["cond"], this_label)

	return (
		temp
		.withColumn("_xform_bin_order", bin_order_expr)
		.withColumn("_xform_bin_label", bin_label_expr)
	)


def _build_categorical_bins(ds, feature, total_rows, num_bins):
	agg_segment = (
		ds
		.groupBy(feature)
		.agg(
			F.count(F.col(feature)).alias("volume"),
			(F.count(F.col(feature)) / F.lit(total_rows)).alias("percent")
		)
		.orderBy(F.col("percent").desc())
	)

	segment_list = [
		r[feature]
		for r in (
			agg_segment
			.filter(F.col("percent") > 0.01)
			.select(feature)
			.limit(num_bins)
			.collect()
		)
	]

	temp = (
		ds
		.withColumn("_xform_old_feature", F.col(feature))
		.withColumn(
			"_xform_bin_label",
			F.when(F.col(feature).isin(segment_list), F.col(feature).cast("string"))
			.otherwise(F.lit("All others"))
		)
		.withColumn(
			"_xform_bin_order",
			F.when(F.col(feature).isin(segment_list), F.lit(1))
			.otherwise(F.lit(2))
		)
	)

	return temp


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
	figsize = (15, 6),
	dpi = 150
):
	os.makedirs(path, exist_ok = True)

	morelines = _as_list(morelines)
	prediction = _as_list(prediction)

	if len(prediction) > 0:
		morelines = morelines + prediction
		linetypes = "column"

	if linetypes in [None, "", []]:
		linetypes = "column"

	if isinstance(linetypes, list):
		linetypes = linetypes[0] if len(linetypes) > 0 else "column"

	if linetypes not in ["column", "group"]:
		raise ValueError("linetypes must be 'column' or 'group'.")

	required_cols = [feature, target]

	if linetypes == "column":
		required_cols = required_cols + morelines

	if linetypes == "group":
		required_cols = required_cols + morelines

	required_cols = list(dict.fromkeys([x for x in required_cols if x not in [None, ""]]))

	work = ds.select(*required_cols)
	work = _apply_minmax(work, feature, minmax)

	total_rows = work.count()
	avg_target_rate = work.agg(F.mean(F.col(target)).alias("avg")).collect()[0]["avg"]

	unique_values = (
		work
		.select(F.count_distinct(F.col(feature)).alias("n"))
		.collect()[0]["n"]
	)

	is_numeric = _is_numeric_col(work, feature)

	if unique_values > 15:
		num_bins = int(math.ceil(15 + math.log2(unique_values - 15) / 2))
	else:
		num_bins = unique_values

	if is_numeric:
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

	if linetypes == "column":
		line_cols = [target] + morelines

		agg_exprs = [
			F.min("_xform_old_feature").alias("min_val") if is_numeric else F.first("_xform_old_feature").alias("min_val"),
			F.max("_xform_old_feature").alias("max_val") if is_numeric else F.first("_xform_old_feature").alias("max_val"),
			F.count(F.lit(1)).alias("volume"),
			(F.count(F.lit(1)) / F.lit(total_rows) * F.lit(100)).alias("vol_share")
		]

		for c in line_cols:
			agg_exprs.append(F.mean(F.col(c)).alias(c))

		grouped_df = (
			temp
			.groupBy("_xform_bin_order", "_xform_bin_label")
			.agg(*agg_exprs)
			.orderBy("_xform_bin_order")
		)

		pdf = grouped_df.toPandas().sort_values("_xform_bin_order")
		xvals = pdf["_xform_bin_label"].astype(str).tolist()
		xpos = np.arange(len(pdf))

		fig, ax1 = plt.subplots(figsize = figsize)
		plt.grid(False)

		ax2 = ax1.twinx()
		ax2.bar(xpos, pdf["volume"], color = "lightgray", alpha = 0.5, zorder = 1)
		ax2.set_ylabel("Volume", color = "gray")
		ax2.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))

		ax1.set_zorder(ax2.get_zorder() + 1)
		ax1.patch.set_visible(False)

		colors = _pick_colors(COLUMN_COLORS, len(line_cols))
		linewidth = 2.5 if len(line_cols) == 1 else 1.5

		for i, c in enumerate(line_cols):
			ax1.plot(
				xpos,
				pdf[c],
				color = colors[i],
				linewidth = linewidth,
				linestyle = "-"
			)

		ax1.axhline(avg_target_rate, color = "red", linestyle = "-", alpha = 0.7, linewidth = 1)
		ax1.set_ylabel("Rate / Average Value")
		ax1.set_xticks(xpos)
		ax1.set_xticklabels(xvals, rotation = 330)

	else:
		if len(morelines) != 1:
			raise ValueError("When linetypes = 'group', morelines must contain exactly one grouping column.")

		group_col = morelines[0]

		base_df = (
			temp
			.groupBy("_xform_bin_order", "_xform_bin_label")
			.agg(
				F.min("_xform_old_feature").alias("min_val") if is_numeric else F.first("_xform_old_feature").alias("min_val"),
				F.max("_xform_old_feature").alias("max_val") if is_numeric else F.first("_xform_old_feature").alias("max_val"),
				F.count(F.lit(1)).alias("volume"),
				(F.count(F.lit(1)) / F.lit(total_rows) * F.lit(100)).alias("vol_share"),
				F.mean(F.col(target)).alias(target)
			)
			.orderBy("_xform_bin_order")
		)

		group_df = (
			temp
			.groupBy("_xform_bin_order", "_xform_bin_label", group_col)
			.agg(F.mean(F.col(target)).alias("group_target_rate"))
			.orderBy("_xform_bin_order", group_col)
		)

		pdf = base_df.toPandas().sort_values("_xform_bin_order")
		group_pdf = group_df.toPandas()
		xvals = pdf["_xform_bin_label"].astype(str).tolist()
		xpos = np.arange(len(pdf))
		order_to_xpos = dict(zip(pdf["_xform_bin_order"].tolist(), xpos))

		fig, ax1 = plt.subplots(figsize = figsize)
		plt.grid(False)

		ax2 = ax1.twinx()
		ax2.bar(xpos, pdf["volume"], color = "lightgray", alpha = 0.5, zorder = 1)
		ax2.set_ylabel("Volume", color = "gray")
		ax2.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))

		ax1.set_zorder(ax2.get_zorder() + 1)
		ax1.patch.set_visible(False)

		group_values = sorted(group_pdf[group_col].dropna().astype(str).unique().tolist())
		colors = _pick_colors(GROUP_COLORS, len(group_values) + 1)
		linewidth = 2.5 if len(group_values) == 0 else 1.5

		ax1.plot(
			xpos,
			pdf[target],
			color = colors[0],
			linewidth = linewidth,
			linestyle = "-"
		)

		for i, gv in enumerate(group_values):
			tmp = group_pdf[group_pdf[group_col].astype(str) == gv].copy()
			tmp["_xpos"] = tmp["_xform_bin_order"].map(order_to_xpos)
			tmp = tmp.dropna(subset = ["_xpos"]).sort_values("_xform_bin_order")

			ax1.plot(
				tmp["_xpos"],
				tmp["group_target_rate"],
				color = colors[int(np.min([i + 1, len(colors) - 1]))],
				linewidth = linewidth,
				linestyle = "-"
			)

		ax1.axhline(avg_target_rate, color = "red", linestyle = "-", alpha = 0.7, linewidth = 1)
		ax1.set_ylabel(f"{target} Rate")
		ax1.set_xticks(xpos)
		ax1.set_xticklabels(xvals, rotation = 330)

	ax1.set_xlabel(feature)

	for ax in [ax1, ax2]:
		legend = ax.get_legend()

		if legend is not None:
			legend.remove()

	plt.title(f"{feature} vs Volume and {target}")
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
	figsize = (15, 6),
	dpi = 150
):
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
				dpi = dpi
			)

			results.append(result)
			i = i + 1

	return results

