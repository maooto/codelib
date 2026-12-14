"""
codelib: a personal library of data-science helper functions.

    from codelib import ConditionalImpute      # pandas
    from codelib import xform, MakeXformGraph  # pandas or PySpark DataFrames: pip install "codelib[plot]"

xform works out which engine to use from the DataFrame it is given:
a Spark DataFrame goes to codelib.spark_xform, anything else to codelib.pandas_xform.
To force one, import it from its module, e.g.  from codelib.pandas_xform import xform
"""

from .conditional_impute import ConditionalImpute

__version__ = "0.1.0"

__all__ = ["ConditionalImpute", "xform", "MakeXformGraph"]

# arguments the pandas engine has and the Spark engine does not (yet)
_PANDAS_ONLY_ARGS = {"linecolors": None, "preagg": False, "volume": None}


def _xform_engine(ds, kwargs):
    """
    Pick the xform module for ds, importing only that one, so pandas users
    never need PySpark installed.
    """
    import importlib

    ds_module = type(ds).__module__

    # pandas-on-Spark DataFrames are converted to Spark DataFrames
    if ds_module.startswith("pyspark.pandas"):
        ds = ds.to_spark()
        ds_module = type(ds).__module__

    # classic and Spark Connect DataFrames both live under pyspark.sql
    if ds_module.startswith("pyspark.sql"):
        module_name, needs, extra = "spark_xform", "PySpark and matplotlib", "spark"

        used = [k for k, default in _PANDAS_ONLY_ARGS.items() if kwargs.get(k, default) != default]

        if len(used) > 0:
            raise NotImplementedError(
                f"{', '.join(used)} {'is' if len(used) == 1 else 'are'} not supported for Spark DataFrames yet. "
                f"Convert with ds.toPandas() to use {'it' if len(used) == 1 else 'them'}."
            )

    else:
        import pandas as pd

        if not isinstance(ds, pd.DataFrame):
            raise TypeError(
                f"xform needs a pandas or Spark DataFrame, not {type(ds).__module__}.{type(ds).__name__}."
            )

        module_name, needs, extra = "pandas_xform", "matplotlib", "plot"

    try:
        module = importlib.import_module(f".{module_name}", __name__)
    except ImportError as err:
        raise ImportError(
            f"codelib.xform needs {needs} for this DataFrame. "
            f'Install with:  pip install "codelib[{extra}]"'
        ) from err

    return module, ds


def xform(ds, *args, **kwargs):
    """
    Plot binned feature-vs-target graphs from a pandas or Spark DataFrame.

    See codelib.pandas_xform.xform and codelib.spark_xform.xform for the arguments.
    """
    module, ds = _xform_engine(ds, kwargs)
    return module.xform(ds, *args, **kwargs)


def MakeXformGraph(ds, *args, **kwargs):
    """One graph from a pandas or Spark DataFrame; see xform."""
    module, ds = _xform_engine(ds, kwargs)
    return module.MakeXformGraph(ds, *args, **kwargs)
