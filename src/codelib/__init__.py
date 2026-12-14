"""
codelib: a personal library of data-science helper functions.

    from codelib import ConditionalImpute      # pandas
    from codelib import xform, MakeXformGraph  # PySpark: pip install "codelib[spark]"
"""

from .conditional_impute import ConditionalImpute

__version__ = "0.1.0"

__all__ = ["ConditionalImpute", "xform", "MakeXformGraph"]

# The Spark functions are loaded only when first used, so the rest of the
# package works without PySpark installed.
_LAZY = {"xform": "spark_xform", "MakeXformGraph": "spark_xform"}


def __getattr__(name):
    if name in _LAZY:
        import importlib
        try:
            module = importlib.import_module(f".{_LAZY[name]}", __name__)
        except ImportError as err:
            raise ImportError(
                f"codelib.{name} needs PySpark and matplotlib. "
                f'Install them with:  pip install "codelib[spark]"'
            ) from err
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
