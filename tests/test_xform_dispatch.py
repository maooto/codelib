import sys
import types

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

import codelib
from codelib import MakeXformGraph, xform


def _fake_frame(module):
	"""An object whose class claims to come from the given module, like a Spark DataFrame would."""
	cls = type("DataFrame", (), {"__module__": module})
	return cls()


@pytest.fixture
def fake_spark(monkeypatch):
	"""Stand in for codelib.spark_xform, which needs PySpark, and record the calls it gets."""
	calls = []
	module = types.ModuleType("codelib.spark_xform")
	module.xform = lambda ds, *a, **k: calls.append(("xform", ds, a, k)) or "spark"
	module.MakeXformGraph = lambda ds, *a, **k: calls.append(("MakeXformGraph", ds, a, k)) or "spark"
	monkeypatch.setitem(sys.modules, "codelib.spark_xform", module)
	return calls


def test_pandas_frame_runs_on_pandas(tmp_path):
	ds = pd.DataFrame({"x": ["a", "b", "a", "b"], "y": [1, 0, 1, 1]})

	res = xform(ds = ds, feature = "x", target = "y", path = str(tmp_path), show = False)
	assert res[0]["grouped_df"]["volume"].sum() == 4

	res = MakeXformGraph(ds, "x", "y", str(tmp_path), show = False)
	assert res["grouped_df"]["volume"].sum() == 4

	assert "pyspark" not in sys.modules


@pytest.mark.parametrize("module", ["pyspark.sql.dataframe", "pyspark.sql.connect.dataframe"])
def test_spark_frame_runs_on_spark(fake_spark, module):
	ds = _fake_frame(module)

	assert xform(ds = ds, feature = "x", target = "y", path = "p") == "spark"
	assert MakeXformGraph(ds, "x", "y", "p") == "spark"
	assert [c[0] for c in fake_spark] == ["xform", "MakeXformGraph"]
	assert fake_spark[0][1] is ds and fake_spark[0][3]["feature"] == "x"


def test_pandas_on_spark_frame_is_converted(fake_spark):
	spark_df = _fake_frame("pyspark.sql.dataframe")
	ds = _fake_frame("pyspark.pandas.frame")
	ds.to_spark = lambda: spark_df

	xform(ds, "x", "y", "p")
	assert fake_spark[0][1] is spark_df


def test_pandas_only_args_rejected_for_spark(fake_spark):
	ds = _fake_frame("pyspark.sql.dataframe")

	with pytest.raises(NotImplementedError, match = "preagg, volume are not supported"):
		xform(ds, "x", "y", "p", preagg = True, volume = "n")

	xform(ds, "x", "y", "p", preagg = False, linecolors = None)       # defaults are fine
	assert len(fake_spark) == 1


def test_other_types_rejected():
	with pytest.raises(TypeError, match = "pandas or Spark DataFrame"):
		xform([1, 2, 3], "x", "y", "p")


def test_missing_pyspark_gives_install_hint(monkeypatch):
	monkeypatch.setitem(sys.modules, "codelib.spark_xform", None)      # import fails as without PySpark

	with pytest.raises(ImportError, match = r"codelib\[spark\]"):
		xform(_fake_frame("pyspark.sql.dataframe"), "x", "y", "p")


def test_public_names():
	assert set(codelib.__all__) == {"ConditionalImpute", "xform", "MakeXformGraph"}
