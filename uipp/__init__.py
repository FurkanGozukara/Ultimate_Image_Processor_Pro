"""Ultimate Image Processor Pro - shared application package.

Nothing in this package imports torch, ultralytics or any other CUDA-aware
library at import time.  Heavy dependencies are pulled in lazily by
:mod:`uipp.runtime` the first time a model is actually needed, which is what
keeps the Gradio process itself at zero VRAM.
"""

__version__ = "1.0"
