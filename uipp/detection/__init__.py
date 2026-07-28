"""Detection / segmentation backends.

Importing this package is torch-free.  Each backend module imports its heavy
dependencies inside the loader functions, so probing availability for the UI
never touches CUDA.
"""

def eviction_allowed() -> bool:
    """Whether it is safe to unload a model right now.

    False while a second in-process job is running: its model may be mid
    forward pass, and unloading would pull the weights out from under it.  Both
    models then stay resident until a switch happens on a quiet process.
    """

    try:
        from ..jobs import other_jobs_running

        return not other_jobs_running()
    except Exception:
        return True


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
    "eviction_allowed",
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
