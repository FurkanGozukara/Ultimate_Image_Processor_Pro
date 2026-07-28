"""Detection / segmentation backends.

Importing this package is torch-free.  Each backend module imports its heavy
dependencies inside the loader functions, so probing availability for the UI
never touches CUDA.
"""

from .types import BoundingBox, Detection
from .status import (
    available_detection_methods,
    available_segmentation_backends,
    backend_status_html,
    default_detection_method,
    default_segmentation_backend,
    sam2_refine_status,
    sam2_status,
    sam3_status,
    yolo_status,
)

__all__ = [
    "BoundingBox",
    "Detection",
    "available_detection_methods",
    "available_segmentation_backends",
    "backend_status_html",
    "default_detection_method",
    "default_segmentation_backend",
    "sam2_refine_status",
    "sam2_status",
    "sam3_status",
    "yolo_status",
]
