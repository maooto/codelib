import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pytest

from codelib import pandas_xform

BLACK = mcolors.to_rgba("black")


def _matches():
	rows = []
	for m, s, w, n in [("A", "Solo", 6, 10), ("A", "Duo", 1, 2), ("B", "Solo", 3, 8), ("B", "Duo", 2, 2)]:
		rows += [{"Map": m, "Stack": s, "Win": 1}] * w + [{"Map": m, "Stack": s, "Win": 0}] * (n - w)
	d = pd.DataFrame(rows)
	d["Stack"] = pd.Categorical(d["Stack"], categories = ["Solo", "Duo"], ordered = True)
	return d


def _preagg():
	return pd.DataFrame(
		{
			"Map": ["A", "A", "B", "B"],
			"Stack": ["Solo", "Duo", "Solo", "Duo"],
			"Win Rate": [0.6, 0.5, 0.375, 1.0],
			"Matches": [10, 2, 8, 2]
		}
	)


def _run(ds, tmp_path, **kw):
	return pandas_xform(ds, path = str(tmp_path), show = False, **kw)[0]


def _lines(ax):
	solid = [l for l in ax.get_lines() if l.get_linestyle() == "-"]
	overall = [l for l in solid if mcolors.to_rgba(l.get_color()) == BLACK]
	others = [l for l in solid if mcolors.to_rgba(l.get_color()) != BLACK]
	return overall, others


def test_group_mode_rates_title_and_order(tmp_path):
	res = _run(_matches(), tmp_path, feature = "Stack", target = "Win", morelines = ["Map"], linetypes = "group")
	g = res["grouped_df"]

	assert g["_xform_bin_label"].tolist() == ["Solo", "Duo"]       # Categorical order kept
	assert g["volume"].tolist() == [18, 4]
	assert g["Win"].round(4).tolist() == [0.5, 0.75]

	ax1, ax2 = res["fig"].axes
	assert ax1.get_title() == "Stack vs Win, by Map"
	assert ax1.get_ylim() == (0, 1)
	assert (tmp_path / "XForm_Stack_Win_.png").exists()


def test_overall_line_is_black_bold_and_on_top(tmp_path):
	res = _run(_matches(), tmp_path, feature = "Stack", target = "Win", morelines = "Map", linetypes = "group")
	ax1, ax2 = res["fig"].axes
	overall, others = _lines(ax1)

	assert len(overall) == 1 and len(others) == 2
	assert overall[0].get_linewidth() > max(l.get_linewidth() for l in others)
	assert overall[0].get_zorder() > max(l.get_zorder() for l in ax1.get_lines() if l is not overall[0])
	assert ax1.get_zorder() > ax2.get_zorder()                     # lines above the volume bars


def test_styling(tmp_path):
	res = _run(_matches(), tmp_path, feature = "Stack", target = "Win", morelines = "Map", linetypes = "group")
	ax1, ax2 = res["fig"].axes
	overall, others = _lines(ax1)

	avg = [l for l in ax1.get_lines() if l.get_linestyle() == ":"]
	assert len(avg) == 1
	assert all(l.get_zorder() > avg[0].get_zorder() for l in overall + others)

	text = [t for t in ax1.texts if t.get_text().startswith("Average = ")]
	assert len(text) == 1 and text[0].get_text() == "Average = 0.55"
	assert text[0].get_fontstyle() == "italic"
	assert text[0].get_position()[0] > 0.9 and text[0].get_ha() == "right"   # by the right axis
	assert text[0].get_zorder() > overall[0].get_zorder()
	assert text[0].get_bbox_patch().get_facecolor()[:3] == (1, 1, 1)

	gray = mcolors.to_rgba("gray")
	assert not ax1.spines["top"].get_visible() and not ax2.spines["top"].get_visible()
	assert ax2.spines["right"].get_edgecolor() == gray
	assert all(mcolors.to_rgba(t.get_color()) == gray for t in ax2.get_yticklabels())

	assert ax1.get_box_aspect() == pytest.approx(2 / (1 + 5 ** 0.5))
	assert ax2.get_ylim()[1] >= 1.5 * 18                              # headroom over the tallest bar


def test_linecolors_list_recycles_and_takes_cmyk(tmp_path):
	d = _matches()
	d["Map"] = d["Map"].map({"A": "A", "B": "B"}).where(d.index % 3 != 0, "C")

	res = _run(d, tmp_path, feature = "Stack", target = "Win", morelines = "Map", linetypes = "group",
		linecolors = [[0, 100, 100, 0], "#00ff00"])
	_, others = _lines(res["fig"].axes[0])

	colors = [mcolors.to_rgba(l.get_color()) for l in others]       # maps A, B, C
	assert colors == [(1, 0, 0, 1), (0, 1, 0, 1), (1, 0, 0, 1)]


@pytest.mark.parametrize("as_json", [False, True])
def test_linecolors_dict_by_moreline_value(tmp_path, as_json):
	colormap = {"Map": {"A": "#A025", "B": "#5eed2f"}, "Season": {"S4": "#000000"}}
	linecolors = json.dumps(colormap) if as_json else colormap

	res = _run(_matches(), tmp_path, feature = "Stack", target = "Win", morelines = "Map", linetypes = "group",
		linecolors = linecolors)
	_, others = _lines(res["fig"].axes[0])

	assert [mcolors.to_hex(l.get_color(), keep_alpha = True) for l in others] == ["#aa002255", "#5eed2fff"]


def test_linecolors_dict_missing_column_uses_default(tmp_path):
	res = _run(_matches(), tmp_path, feature = "Stack", target = "Win", morelines = "Map", linetypes = "group",
		linecolors = {"Season": {"A": "#ff0000"}})
	_, others = _lines(res["fig"].axes[0])

	assert all(mcolors.to_rgba(l.get_color()) != (1, 0, 0, 1) for l in others)


def test_preagg_matches_granular(tmp_path):
	gran = _run(_matches(), tmp_path, feature = "Stack", target = "Win", morelines = "Map", linetypes = "group")
	pre = _run(_preagg(), tmp_path, feature = "Stack", target = "Win Rate", morelines = "Map", linetypes = "group",
		preagg = True, volume = "Matches")

	g, p = gran["grouped_df"], pre["grouped_df"]
	assert p["_xform_bin_label"].tolist() == ["Solo", "Duo"]       # first-appearance order
	assert p["volume"].tolist() == g["volume"].tolist()
	assert p["Win Rate"].round(6).tolist() == g["Win"].round(6).tolist()

	g_lines = sorted([tuple(l.get_ydata()) for l in gran["fig"].axes[0].get_lines()])
	p_lines = sorted([tuple(l.get_ydata()) for l in pre["fig"].axes[0].get_lines()])
	assert np.allclose(g_lines, p_lines)
	assert pre["fig"].axes[0].get_title() == "Stack vs Win Rate, by Map"


def test_preagg_without_volume_has_no_bars(tmp_path):
	res = _run(_preagg(), tmp_path, feature = "Stack", target = "Win Rate", morelines = "Map", linetypes = "group",
		preagg = True)
	ax1, ax2 = res["fig"].axes

	assert not ax2.axison
	assert len(ax2.patches) == 0
	assert res["grouped_df"]["Win Rate"].round(4).tolist() == [0.4875, 0.75]   # unweighted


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
	overall, others = _lines(ax1)
	assert len(overall) == 1 and others == []


def test_morelines_outside_unit_interval_keeps_free_axis(tmp_path):
	d = _matches().assign(kills = 20)
	res = _run(d, tmp_path, feature = "Map", target = "Win", morelines = "kills", linecolors = "#123456")
	ax1 = res["fig"].axes[0]
	_, others = _lines(ax1)

	assert ax1.get_title() == "Map vs Win, by kills"
	assert ax1.get_ylim()[1] > 1
	assert mcolors.to_hex(others[0].get_color()) == "#123456"


def test_group_mode_needs_one_column(tmp_path):
	with pytest.raises(ValueError):
		_run(_matches(), tmp_path, feature = "Stack", target = "Win", morelines = ["Map", "Win"], linetypes = "group")
