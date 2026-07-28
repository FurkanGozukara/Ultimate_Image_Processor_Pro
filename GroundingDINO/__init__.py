"""Vendored copy of IDEA-Research/GroundingDINO (Apache-2.0).

Only the pure-Python model code is kept: the optional CUDA extension has been
removed and multi-scale deformable attention always runs through the reference
PyTorch implementation, so nothing has to be compiled or cloned at runtime.

Upstream modules import each other absolutely (``import groundingdino.util...``),
so importing this package puts its own directory on ``sys.path``. That makes both
``from GroundingDINO.groundingdino...`` (used by this app) and the package's own
internal imports resolve from the vendored copy.
"""

import os
import sys

_VENDOR_DIR = os.path.dirname(os.path.abspath(__file__))
if _VENDOR_DIR not in sys.path:
    sys.path.insert(0, _VENDOR_DIR)
