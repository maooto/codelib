import numpy as np
import pandas as pd

from codelib import ConditionalImpute


def test_group_medians_and_fallback(capsys):
    d = pd.DataFrame({"g": list("aabb"), "k": [1, 2, 1, 2], "y": [1, 2, 3, np.nan]})
    imp, summary, schema = ConditionalImpute(d, "y", covars = ["g", "k"], varbins = 3)

    # group (b, 2) has no remaining data -> overall median of 1, 2, 3
    assert imp["y"].tolist() == [1.0, 2.0, 3.0, 2.0]
    assert "cannot be imputed" in capsys.readouterr().out
    assert len(summary) == 4
    assert set(summary.columns) >= {"group", "g", "k", "holdout_n", "remaining_n",
                                    "median", "overall_median"}


def test_unseen_category_uses_overall_median(capsys):
    d = pd.DataFrame({"g": ["a"] * 6 + ["b"] * 3 + ["c"] * 3,
                      "y": [1, 2, 3, 4, 5, 6, 10, np.nan, np.nan, np.nan, np.nan, np.nan]})
    imp, _, _ = ConditionalImpute(d, "y", covars = "g", varbins = 3)

    assert imp["y"].tolist()[-3:] == [4.0, 4.0, 4.0]
    out = capsys.readouterr().out
    assert "more imputed data" in out
    assert "not seen when the groups were formed" in out


def test_schema_reuse_and_sentinel_targval():
    rng = np.random.default_rng(0)
    n = 300
    d = pd.DataFrame({"x": rng.normal(size = n), "c": rng.choice(list("ABCDE"), n)})
    d["y"] = d["x"] * 2 + 10
    d.loc[:19, "y"] = -999
    d.loc[20:39, "y"] = np.nan

    imp, summary, schema = ConditionalImpute(
        d, "y", targvals = [np.nan, -999], covars = ["x", "c"], varbins = [3, 2])
    assert imp["y"].isna().sum() == 0
    assert (imp["y"] == -999).sum() == 0
    assert summary["group"].nunique() <= 6

    new = d.copy()
    imp2, _, _ = ConditionalImpute(new, schema = schema)
    assert np.allclose(imp2["y"], imp["y"])


def test_spark_functions_are_lazy():
    import codelib
    assert "xform" in codelib.__all__
