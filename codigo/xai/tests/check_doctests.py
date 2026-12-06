"""Ejecutamos los ejemplos de los docstrings de la librería.

Ejecución: python codigo/xai/tests/check_doctests.py
"""

import doctest
import importlib

from _common import Checker

c = Checker("check_doctests")
for name in ("mapping", "aggregation", "targets", "adapters", "permutation", "masks", "summary", "rendering",
             "attribution", "plotting"):
    module = importlib.import_module(f"xai.{name}")
    result = doctest.testmod(module, optionflags=doctest.ELLIPSIS)
    c.check(f"doctest xai.{name}", result.failed == 0, f"{result.attempted} ejemplos, {result.failed} fallos")
c.finish()
