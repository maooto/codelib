"""
codelib: a personal library of data-science helper functions.

    from codelib import ConditionalImpute      # pandas
    from codelib import xform, MakeXformGraph  # PySpark: pip install "codelib[spark]"
    from codelib import pandas_xform, MakePandasXformGraph  # pandas: pip install "codelib[plot]"
"""

from .conditional_impute import ConditionalImpute

__version__ = "0.1.0"

__all__ = ["ConditionalImpute", "xform", "MakeXformGraph", "pandas_xform", "MakePandasXformGraph"]

# The plotting functions are loaded only when first used, so the rest of the
# package works without PySpark or matplotlib installed.
_LAZY = {
    "xform": ("spark_xform", "PySpark and matplotlib", "spark"),
    "MakeXformGraph": ("spark_xform", "PySpark and matplotlib", "spark"),
    "pandas_xform": ("pandas_xform", "matplotlib", "plot"),
    "MakePandasXformGraph": ("pandas_xform", "matplotlib", "plot"),
}


def __getattr__(name):
    if name in _LAZY:
        import importlib
        module_name, needs, extra = _LAZY[name]
        try:
            module = importlib.import_module(f".{module_name}", __name__)
        except ImportError as err:
            raise ImportError(
                f"codelib.{name} needs {needs}. "
                f'Install with:  pip install "codelib[{extra}]"'
            ) from err
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
