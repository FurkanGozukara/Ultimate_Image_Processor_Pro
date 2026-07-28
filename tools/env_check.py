"""Environment check: what each backend needs and what this venv actually has.

    python tools/env_check.py            # full check
    python tools/env_check.py --fast     # skip the deep imports (no torch load)

Written because ``importlib.util.find_spec`` - which the backend banner uses to
stay torch-free - only proves a package can be *located*.  Packages like ``sam2``
run real code at import time (it calls ``hydra.initialize_config_module``), so a
missing transitive dependency stays invisible until a job actually starts and
degrades silently, e.g. "SAM 2.1 refinement unavailable (No module named
'hydra'); using filled boxes instead".  This script therefore *executes* the
imports the app performs, on the same interpreter the app runs on.

Grouped per backend: a missing SAM 2.1 dependency is not a reason to call a
YOLO-only install broken.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAST = "--fast" in sys.argv

# (import name, pip name, what it is for) - grouped by what breaks without it.
CORE = [
    ("gradio", "gradio", "the web UI"),
    ("numpy", "numpy", "every array path"),
    ("PIL", "pillow", "image loading and saving"),
    ("cv2", "opencv-python", "resizing, colour conversion, mask ops"),
    ("psutil", "psutil", "job subprocess supervision"),
    ("yaml", "PyYAML", "model configs"),
    ("tqdm", "tqdm", "progress output"),
]

TORCH = [
    ("torch", "torch", "every detection backend"),
    ("torchvision", "torchvision", "image transforms, NMS"),
]

BACKENDS: dict[str, list[tuple[str, str, str]]] = {
    "SAM 3.1": [
        ("safetensors", "safetensors", "reads the bf16 checkpoint"),
        ("transformers", "transformers", "text tokenizer"),
        ("ftfy", "ftfy", "prompt text normalisation"),
        ("einops", "einops", "tensor reshapes in the model"),
        ("scipy", "scipy", "Hungarian matching"),
        ("skimage", "scikit-image", "CPU connected components fallback"),
    ],
    "YOLO": [
        ("ultralytics", "ultralytics", "the detector itself"),
        ("pandas", "pandas", "ultralytics result tables"),
        ("matplotlib", "matplotlib", "ultralytics plotting import"),
    ],
    "SAM 2.1 + GroundingDINO": [
        ("hydra", "hydra-core", "sam2 composes its model config through hydra"),
        ("omegaconf", "omegaconf", "hydra's config backend"),
        ("iopath", "iopath", "sam2 checkpoint IO"),
        ("sam2", "SAM-2", "mask refinement"),
        ("timm", "timm", "GroundingDINO Swin backbone"),
        ("transformers", "transformers", "GroundingDINO BERT text encoder"),
        ("addict", "addict", "GroundingDINO config objects"),
        ("yapf", "yapf", "GroundingDINO config formatting"),
        ("supervision", "supervision", "GroundingDINO box utilities"),
        ("pycocotools", "pycocotools", "GroundingDINO box conversion"),
    ],
}

# Present = faster. Absent = the code takes a documented slower path, so these
# must never be reported as errors.
OPTIONAL = [
    ("triton", "triton (Linux) / triton-windows (Windows)", "torch.compile and fused kernels"),
    ("flash_attn", "flash-attn", "faster attention; falls back to SDPA"),
    ("xformers", "xformers", "alternative attention backend"),
    ("torch_generic_nms", "git+https://github.com/ronghanghu/torch_generic_nms", "CUDA mask NMS; falls back to triton/CPU"),
    ("cc_torch", "git+https://github.com/ronghanghu/cc_torch.git", "CUDA connected components; falls back to skimage"),
    ("decord", "decord", "video frame loading (unused by the image app)"),
    ("torchcodec", "torchcodec", "video decoding (unused by the image app)"),
    ("numba", "numba", "faster NMS helper in sam3.train (unused at inference)"),
    ("sklearn", "scikit-learn", "sam3 visualisation helpers (unused at inference)"),
    ("torchmetrics", "torchmetrics", "sam3 training losses only"),
    ("submitit", "submitit", "sam3 cluster training only"),
    ("termcolor", "termcolor", "GroundingDINO training logger only"),
]

# Modules whose *import* runs real work - the class of failure find_spec misses.
DEEP = [
    ("ultralytics", "YOLO"),
    ("sam2.build_sam", "SAM 2.1 + GroundingDINO"),
    ("sam2.sam2_image_predictor", "SAM 2.1 + GroundingDINO"),
    ("GroundingDINO.groundingdino.util.inference", "SAM 2.1 + GroundingDINO"),
    ("sam3.model_builder", "SAM 3.1"),
    ("sam3.model.sam3_image_processor", "SAM 3.1"),
]

GREEN, RED, YELLOW, DIM, OFF = "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[0m"
if os.name == "nt" and not os.environ.get("WT_SESSION"):
    GREEN = RED = YELLOW = DIM = OFF = ""

problems: list[str] = []
warnings: list[str] = []


def section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def version_of(name: str) -> str:
    try:
        module = importlib.import_module(name)
    except Exception:
        return ""
    return str(getattr(module, "__version__", "") or "")


def check_group(title: str, entries: list[tuple[str, str, str]], required: bool) -> None:
    section(title)
    for module, pip_name, purpose in entries:
        try:
            found = importlib.util.find_spec(module) is not None
        except Exception:
            found = False  # a broken parent package raises here
        if found:
            print(f"  {GREEN}ok{OFF}      {module:24} {DIM}{purpose}{OFF}")
        elif required:
            problems.append(f"{module} ({pip_name}) - {purpose}")
            print(f"  {RED}MISSING{OFF} {module:24} pip install {pip_name}  {DIM}({purpose}){OFF}")
        else:
            warnings.append(f"{module} - {purpose}")
            print(f"  {YELLOW}absent{OFF}  {module:24} {DIM}{purpose}{OFF}")


def check_torch() -> None:
    section("torch / GPU")
    try:
        import torch
    except Exception as exc:
        problems.append(f"torch does not import: {exc}")
        print(f"  {RED}FAIL{OFF}    torch: {exc}")
        return
    print(f"  {GREEN}ok{OFF}      torch {torch.__version__}")
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(index)
            total = torch.cuda.get_device_properties(index).total_memory / 1024**3
            print(f"  {GREEN}ok{OFF}      cuda:{index} {name} ({total:.1f} GB)")
        print(f"  {DIM}          built for CUDA {torch.version.cuda}{OFF}")
    else:
        # A CPU-only wheel is the single most common Linux install mistake here.
        warnings.append("torch cannot see a GPU - every backend will run on CPU")
        built = torch.version.cuda or "none (CPU-only build)"
        print(f"  {YELLOW}no CUDA{OFF} torch.cuda.is_available() is False; built for {built}")


def check_deep_imports() -> None:
    section("import-time execution (what find_spec cannot see)")
    if FAST:
        print(f"  {DIM}skipped (--fast){OFF}")
        return
    for module, backend in DEEP:
        try:
            importlib.import_module(module)
        except Exception as exc:
            detail = f"{exc.__class__.__name__}: {exc}"
            problems.append(f"{backend}: importing {module} fails - {detail}")
            print(f"  {RED}FAIL{OFF}    {module:44} {detail}")
        else:
            print(f"  {GREEN}ok{OFF}      {module:44} {DIM}{backend}{OFF}")


def check_models() -> None:
    from uipp.paths import (
        GROUNDING_DINO_CHECKPOINT,
        GROUNDING_DINO_CONFIG,
        MODELS_DIR,
        SAM2_CHECKPOINT,
        SAM2_MODEL_CONFIG,
        SAM3_BPE_PATH,
        SAM3_CHECKPOINT,
        YOLO_FACE_MODEL,
        YOLO_GENERAL_MODEL,
    )

    section(f"model files ({MODELS_DIR})")
    entries = [
        ("SAM 3.1", SAM3_CHECKPOINT, True),
        ("SAM 3.1", SAM3_BPE_PATH, True),
        ("YOLO", YOLO_GENERAL_MODEL, False),
        ("YOLO", YOLO_FACE_MODEL, False),
        ("SAM 2.1", SAM2_CHECKPOINT, True),
        ("SAM 2.1", SAM2_MODEL_CONFIG, True),
        ("GroundingDINO", GROUNDING_DINO_CONFIG, True),
        ("GroundingDINO", GROUNDING_DINO_CHECKPOINT, True),
    ]
    for backend, path, weighty in entries:
        name = Path(path).name
        if not Path(path).exists():
            warnings.append(f"{backend}: {name} is missing - that backend stays unavailable")
            print(f"  {YELLOW}absent{OFF}  {name:38} {DIM}{backend}{OFF}")
            continue
        size = Path(path).stat().st_size
        # Checkpoints are hundreds of MB; anything tiny is a truncated or
        # LFS-pointer download, which fails much later and far less clearly.
        if weighty and size < 1_000_000 and Path(path).suffix in {".pt", ".pth", ".safetensors"}:
            problems.append(f"{backend}: {name} is only {size} bytes - truncated download")
            print(f"  {RED}TRUNC{OFF}   {name:38} {size} bytes")
        else:
            print(f"  {GREEN}ok{OFF}      {name:38} {size / 1024**2:>9.1f} MB {DIM}{backend}{OFF}")


def check_backend_status() -> None:
    section("backend availability (as the app reports it)")
    from uipp.detection.status import (
        sam2_refine_status,
        sam2_status,
        sam3_status,
        yolo_status,
    )

    for label, status in (
        ("SAM 3.1", sam3_status()),
        ("YOLO", yolo_status()),
        ("SAM 2.1 + GroundingDINO", sam2_status()),
        ("YOLO -> SAM 2.1 mask refinement", sam2_refine_status()),
    ):
        if status is None:
            print(f"  {GREEN}ready{OFF}   {label}")
        else:
            print(f"  {YELLOW}no{OFF}      {label}: {status}")


def main() -> int:
    print(f"python   : {sys.version.split()[0]}  ({sys.executable})")
    print(f"platform : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"repo     : {ROOT}")
    if sys.prefix == sys.base_prefix:
        warnings.append("not running inside a virtual environment")
        print(f"  {YELLOW}note{OFF}   this is not a venv interpreter")

    check_group("core", CORE, required=True)
    check_group("torch stack", TORCH, required=True)
    for backend, entries in BACKENDS.items():
        check_group(f"backend: {backend}", entries, required=True)
    check_group("optional (absent = slower or unused, never an error)", OPTIONAL, required=False)

    check_torch()
    check_deep_imports()
    check_models()
    check_backend_status()

    section("summary")
    if problems:
        print(f"  {RED}{len(problems)} problem(s){OFF}")
        for problem in problems:
            print(f"    - {problem}")
    else:
        print(f"  {GREEN}no missing requirements{OFF}")
    if warnings:
        print(f"  {YELLOW}{len(warnings)} note(s){OFF}")
        for warning in warnings:
            print(f"    - {warning}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
