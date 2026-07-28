"""Plain-data constants shared by every tab.

This module must stay free of torch / ultralytics / cv2 imports: the Gradio
process imports it at start-up and must not touch CUDA.
"""

from __future__ import annotations

# --- Detection / segmentation backends --------------------------------------
BACKEND_SAM3 = "SAM 3.1 (concept prompts)"
BACKEND_SAM2 = "SAM 2.1 + GroundingDINO"
BACKEND_YOLO = "YOLO (class list)"

DETECTION_YOLO = BACKEND_YOLO
DETECTION_SAM3 = BACKEND_SAM3
DETECTION_SAM2 = BACKEND_SAM2

SAM3_DEFAULT_CONFIDENCE = 0.5
SAM3_RESOLUTION = 1008
GDINO_DEFAULT_BOX_THRESHOLD = 0.35
GDINO_DEFAULT_TEXT_THRESHOLD = 0.25

# --- Which detected instance a text prompt should act on --------------------
REGION_BEST = "Best instance"
REGION_UNION = "All instances (union)"
REGION_CHOICES = [REGION_BEST, REGION_UNION]

# --- Precision presets ------------------------------------------------------
PRECISION_BF16 = "bfloat16 (fastest, lowest VRAM)"
PRECISION_FP16 = "float16"
PRECISION_FP32 = "float32 (reference)"
PRECISION_CHOICES = [PRECISION_BF16, PRECISION_FP16, PRECISION_FP32]
PRECISION_TO_TORCH = {
    PRECISION_BF16: "bfloat16",
    PRECISION_FP16: "float16",
    PRECISION_FP32: "float32",
}

ATTENTION_AUTO = "auto"
ATTENTION_FLASH = "flash"
ATTENTION_EFFICIENT = "mem_efficient"
ATTENTION_MATH = "math"
ATTENTION_CHOICES = [ATTENTION_AUTO, ATTENTION_FLASH, ATTENTION_EFFICIENT, ATTENTION_MATH]

COMPILE_MODE_CHOICES = ["default", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune"]

MATMUL_PRECISION_CHOICES = ["highest", "high", "medium"]

# --- Image formats ----------------------------------------------------------
# Extensions Pillow / OpenCV can realistically decode in this environment.
IMG_FORMATS: tuple[str, ...] = (
    ".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".pjpeg", ".pjp",
    ".bmp", ".dib", ".gif", ".tiff", ".tif", ".webp", ".avif",
    ".ppm", ".pgm", ".pbm", ".pnm", ".ico", ".jp2", ".j2k",
    ".sgi", ".ras", ".xbm", ".tga", ".exr", ".hdr", ".pfm", ".qoi",
)

# Extra extensions users may keep in the same folder.  They are offered as an
# opt-in because most of them need a plugin (pillow-heif, rawpy, ...) and would
# otherwise show up as a wall of decode errors.
EXTRA_IMG_FORMATS: tuple[str, ...] = (
    ".heic", ".heif", ".raw", ".cr2", ".cr3", ".nef", ".arw", ".dng",
    ".orf", ".rw2", ".sr2", ".srf", ".3fr", ".psd", ".psb", ".svg",
)

ALL_IMG_FORMATS: tuple[str, ...] = IMG_FORMATS + EXTRA_IMG_FORMATS

# --- YOLO ------------------------------------------------------------------
# Selecting this entry in the class dropdown swaps in the dedicated face model.
FACE_MODEL_CHOICE = "yolov12l-face.pt"

# Where a YOLO mask comes from.  The shipped YOLO weights are detectors, so a
# mask is either the filled box or SAM 2.1's refinement of that box.  A YOLO
# *-seg* model brings its own polygons and is used directly when present.
YOLO_MASK_SAM = "SAM 2.1 refined (pixel-accurate)"
YOLO_MASK_BOX = "Filled boxes (fastest)"
YOLO_MASK_CHOICES = [YOLO_MASK_SAM, YOLO_MASK_BOX]

YOLO_CLASSES: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird",
    "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
    FACE_MODEL_CHOICE,
]

# --- Duplicate finder -------------------------------------------------------
HASH_ALGORITHMS = ["ahash", "dhash", "phash", "whash", "colorhash", "kaze", "multi-hash"]
MULTI_HASH_ALGORITHMS = ["ahash", "dhash", "phash", "whash", "colorhash", "kaze"]

# --- Misc -------------------------------------------------------------------
PADDING_UNITS = ["percent", "pixel"]
RESAMPLE_CHOICES = ["lanczos", "bicubic", "bilinear", "nearest", "box", "hamming"]
DETECTION_PICK_CHOICES = ["Highest confidence", "Largest area", "First detection"]

PROGRESS_PREFIX = "##UIPP_PROGRESS##"
RESULT_PREFIX = "##UIPP_RESULT##"
