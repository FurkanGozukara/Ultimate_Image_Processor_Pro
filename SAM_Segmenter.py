"""Compatibility launcher.

The standalone SAM Segmenter has been merged into the main application as the
**Segmentation** tab, where single-image and batch processing share one set of
prompts, thresholds and backend settings.  Running this file starts that same
application so existing shortcuts and .bat files keep working.
"""

from __future__ import annotations

import sys

from app import main

if __name__ == "__main__":
    print(
        "[SAM Segmenter] merged into the main app - opening the 'Segmentation' tab of "
        "Ultimate Image Processing Toolkit."
    )
    sys.exit(main())
