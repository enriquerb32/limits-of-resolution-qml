"""Former name of :mod:`benchres`, kept so that archived scripts and deposited plans still run.

New code should import :mod:`benchres`. Every submodule of :mod:`benchres` is also available here under its old name,
as the same module object (for example ``qml_resolution.resampling``), except ``qml_resolution.report``, a thin
module that re-exports :mod:`benchres.report` so that ``python -m qml_resolution.report`` still runs.

>>> import benchres, qml_resolution
>>> qml_resolution.cluster_robust_delta is benchres.cluster_robust_delta
True
>>> import qml_resolution.resampling, benchres.resampling
>>> qml_resolution.resampling is benchres.resampling
True
"""

import importlib
import sys

from benchres import *  # noqa: F403
from benchres import __all__ as __all__
from benchres import __version__ as __version__

for _name in ("_validation", "auc", "calibration", "decision", "power", "resampling"):
    _module = importlib.import_module(f"benchres.{_name}")
    sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module
