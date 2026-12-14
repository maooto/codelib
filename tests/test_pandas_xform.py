import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pytest

from codelib import pandas_xform


def _matches():
	rows = []
	for m, s, w, n in [("A", "Solo", 6, 10), ("A", "Duo", 1, 2), ("B", "Solo", 3, 8), ("B", "Duo", 2, 2)]:
		rows += [{"Map": m, "Stack": s, "Win": 1}] * w + [{"Map": m, "Stack": s, "Win": 0}] * (n - w)
	d = pd.DataFrame(rows)
	d["Stack"] = pd.Categorical(d["Stack"], categories = ["Solo", "Duo"], ordered = True)
	return d


def _run(ds, tmp_path, **kw):
	return pandas_xform(ds, path = str(tmp_path), show = False, **kw)[0]


def test_group_mode_rates_title_and_order(tmp_path):
	res = _run(_matches(), tmp_path, feature = "Stack", target = "Win", morelines = ["Map"], linetypes = "group")
	g = res["grouped_df"]

	assert g["_xform_bin_label"].tolist() == ["Solo", "Duo"]       # Categorical order kept
	assert g["volume"].tolist() == [18, 4]
	assert g["Win"].round(4).tolist() == [0.5, 0.75]

	ax1, ax2 = res["fig"].axes
	assert ax1.get_title() == "Stack vs Win, by Map"
	assert ax1.get_ylim() == (0, 1)
	assert len(ax1.get_lines()) == 1 + 2 + 1                         # overall, two maps, average
	assert (tmp_path / "XForm_Stack_Win_.png").exists()


def test_styling(tmp_path):
	res = _run(_matches(), tmp_path, feature = "Stack", target = "Win", morelines = "Map", linetypes = "group")
	ax1, ax2 = res["fig"].axes

	avg = [l for l in ax1.get_lines() if l.get_linestyle() == ":"]
	data = [l for l in ax1.get_lines() if l.get_linestyle() == "-"]
	assert len(avg) == 1
	assert all(l.get_zorder() > avg[0].get_zorder() for l in data)
	assert all(l.get_linewidth() == 1.75 for l in data)

	texts = [t for t in ax1.texts if t.get_text().startswith("Average = ")]
	assert len(texts) == 1 and texts[0].get_text() == "Average = 0.55"
	assert texts[0].get_fontstyle() == "italic"
	assert texts[0].get_zorder() > max(l.get_zorder() for l in data)
	assert texts[0].get_bbox_patch().get_facecolor()[:3] == (1, 1, 1)

	gray = mcolors.to_rgba("gray")
	assert not ax1.spines["top"].get_visible() and not ax2.spines["top"].get_visible()
	assert ax2.spines["right"].get_edgecolor() == gray
	assert mcolors.to_rgba(ax2.yaxis.label.get_color()) == gray
	assert all(mcolors.to_rgba(t.get_color()) == gray for t in ax2.get_yticklabels())

	assert ax1.get_box_aspect() == pytest.approx(2 / (1 + 5 ** 0.5))
	assert ax2.get_ylim()[1] >= 1.5 * 18                              # headroom over the tallest bar


def test_column_mode_numeric_bins_and_unbounded_target(tmp_path):
	rng = np.random.default_rng(0)
	d = pd.DataFrame({"x": rng.uniform(0, 10, 500)})
	d["y"] = d["x"] * 3 + rng.normal(size = 500)
	d.loc[:9, "x"] = np.nan

	res = _run(d, tmp_path, feature = "x", target = "y", fixpoints = [0, [4, 6]])
	g = res["grouped_df"]
	ax1 = res["fig"].axes[0]

	assert ax1.get_title() == "x vs y"
	assert ax1.get_ylim() != (0, 1)
	assert g["volume"].sum() == 500
	assert g["_xform_bin_label"].iloc[-1] == "Missing"
	assert "4 <= x <= 6" in g["_xform_bin_label"].tolist()
	assert g["_xform_bin_order"].is_monotonic_increasing
	assert [l.get_linewidth() for l in ax1.get_lines() if l.get_linestyle() == "-"] == [2.75]


def test_morelines_outside_unit_interval_keeps_free_axis(tmp_path):
	d = _matches().assign(kills = 20)
	res = _run(d, tmp_path, feature = "Map", target = "Win", morelines = "kills")
	ax1 = res["fig"].axes[0]

	assert ax1.get_title() == "Map vs Win, by kills"
	assert ax1.get_ylim()[1] > 1


def test_group_mode_needs_one_column(tmp_path):
	with pytest.raises(ValueError):
		_run(_matches(), tmp_path, feature = "Stack", target = "Win", morelines = ["Map", "Win"], linetypes = "group")
