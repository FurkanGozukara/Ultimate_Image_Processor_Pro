"""Cross-tab state: global performance controls, cancel tokens, helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gradio as gr

from ..constants import (
    ATTENTION_CHOICES,
    COMPILE_MODE_CHOICES,
    MATMUL_PRECISION_CHOICES,
    PRECISION_BF16,
    PRECISION_CHOICES,
)
from ..presets import PresetRegistry
from ..runtime import PerfSettings, cpu_count, parse_gpu_ids, probe_gpus_without_torch
from ..subprocess_runner import CancelToken

# Order matters: these are passed to every run handler as a contiguous block.
PERF_KEYS: tuple[str, ...] = (
    "perf_precision",
    "perf_autocast",
    "perf_tf32",
    "perf_matmul_precision",
    "perf_cudnn_benchmark",
    "perf_channels_last",
    "perf_attention_backend",
    "perf_direct_gpu_load",
    "perf_torch_compile",
    "perf_compile_mode",
    "perf_compile_backbone",
    "perf_chunked_masks",
    "perf_mask_chunk",
    "perf_empty_cache",
    "perf_sam3_resolution",
)


def perf_from_values(values: list[Any]) -> PerfSettings:
    """Rebuild :class:`PerfSettings` from the ordered perf component values."""

    mapping = dict(zip(PERF_KEYS, values))
    return PerfSettings(
        precision=mapping.get("perf_precision", PRECISION_BF16),
        autocast=bool(mapping.get("perf_autocast", True)),
        tf32=bool(mapping.get("perf_tf32", True)),
        matmul_precision=str(mapping.get("perf_matmul_precision", "high")),
        cudnn_benchmark=bool(mapping.get("perf_cudnn_benchmark", True)),
        channels_last=bool(mapping.get("perf_channels_last", False)),
        attention_backend=str(mapping.get("perf_attention_backend", "auto")),
        direct_gpu_load=bool(mapping.get("perf_direct_gpu_load", True)),
        torch_compile=bool(mapping.get("perf_torch_compile", False)),
        compile_mode=str(mapping.get("perf_compile_mode", "default")),
        compile_target_backbone=bool(mapping.get("perf_compile_backbone", True)),
        chunked_mask_upsample=bool(mapping.get("perf_chunked_masks", True)),
        mask_chunk_size=int(mapping.get("perf_mask_chunk", 4) or 4),
        empty_cache_between_images=bool(mapping.get("perf_empty_cache", False)),
        sam3_resolution=int(mapping.get("perf_sam3_resolution", 1008) or 1008),
    )


@dataclass
class SharedUI:
    """Components and state every tab can reach."""

    registry: PresetRegistry
    cancel_tokens: dict[str, CancelToken] = field(default_factory=dict)
    components: dict[str, Any] = field(default_factory=dict)

    # -- registration ------------------------------------------------------
    def track(self, key: str, component: Any) -> Any:
        """Register a component with the preset system and return it."""

        self.registry.register(key, component)
        self.components[key] = component
        return component

    def get(self, key: str) -> Any:
        return self.components[key]

    def cancel_token(self, name: str) -> CancelToken:
        return self.cancel_tokens.setdefault(name, CancelToken())

    # -- global blocks -----------------------------------------------------
    @property
    def perf_components(self) -> list[Any]:
        return [self.components[key] for key in PERF_KEYS]

    @property
    def execution_components(self) -> list[Any]:
        return [self.components["use_subprocess"], self.components["gpu_ids"]]


def build_execution_controls(shared: SharedUI) -> None:
    """The two settings every heavy tab needs: subprocess mode and GPU ids."""

    gpus = probe_gpus_without_torch()
    if gpus:
        gpu_lines = "  \n".join(
            f"- **GPU {g.index}** — {g.name} ({g.total_gb} GB, {g.free_gb} GB free)"
            for g in gpus
        )
    else:
        gpu_lines = "- No NVIDIA GPU reported by `nvidia-smi` (jobs will fall back to CPU)."
    gr.Markdown(f"### Detected hardware\n{gpu_lines}", elem_classes=["uipp-help"])

    shared.track(
        "use_subprocess",
        gr.Checkbox(
            label="Run every task in a subprocess",
            value=False,
            info=(
                "Off by default: tasks run inside this process, so models stay resident "
                "between runs (faster repeated runs, and stack traces land right here) "
                "at the cost of VRAM and RAM held until you free it. Tick it and each "
                "run starts a fresh Python process, does the work, then exits - that "
                "returns 100% of the VRAM and RAM it used, models, CUDA context and all, "
                "the moment the task finishes, so long sessions never creep upwards."
            ),
        ),
    )
    shared.track(
        "gpu_ids",
        gr.Textbox(
            label="GPU IDs",
            value="0",
            placeholder="0 or 0,1",
            info=(
                "Comma-separated CUDA device indices. With several GPUs the image list "
                "is split across them - but each device loads its own copy of the model "
                "first, so a second GPU only pays for itself on folders of a few hundred "
                "images or more. Enter 'cpu' to force CPU processing."
            ),
        ),
    )
    shared.track(
        "workers_per_device",
        gr.Slider(
            minimum=1,
            maximum=8,
            step=1,
            value=1,
            label="Workers per GPU",
            info=(
                "Parallel model copies per GPU. Each worker loads its own copy of the "
                "model, so 2 workers ≈ 2× the VRAM. Raise it only if your GPU is idle "
                "between images and you have VRAM to spare; 1 is the right answer for "
                "SAM 3.1 on most cards."
            ),
        ),
    )


def build_performance_controls(shared: SharedUI) -> None:
    """The Performance tab body (also used as inputs by every other tab)."""

    with gr.Row():
        shared.track(
            "perf_precision",
            gr.Dropdown(
                choices=PRECISION_CHOICES,
                value=PRECISION_BF16,
                label="Model precision",
                info=(
                    "The shipped SAM 3.1 checkpoint is stored in bfloat16, so keeping the "
                    "weights in bfloat16 is bit-identical to the published values. "
                    "Measured here against the float32 path: 0.9992 mask IoU, 46% less "
                    "VRAM (1.9 GB vs 3.5 GB), ~7x faster model loading and ~5% faster per "
                    "image. float32 widens the same numbers back out (reference "
                    "behaviour); float16 is only for cards without bfloat16 support."
                ),
            ),
        )
        shared.track(
            "perf_attention_backend",
            gr.Dropdown(
                choices=ATTENTION_CHOICES,
                value="auto",
                label="Attention kernel",
                info=(
                    "'auto' lets PyTorch pick the fastest scaled-dot-product kernel it "
                    "can (usually FlashAttention). Pin 'math' only if you suspect a "
                    "kernel bug - it is exact but much slower."
                ),
            ),
        )
    with gr.Row():
        shared.track(
            "perf_autocast",
            gr.Checkbox(
                label="Mixed-precision autocast",
                value=True,
                info=(
                    "Runs matmuls and convolutions in the selected precision while "
                    "keeping normalisation and softmax in float32 - the configuration "
                    "Meta's own notebooks use. SAM 3.1 requires it (its fused ViT MLP is "
                    "hard-wired to bfloat16) and will keep it on regardless; the switch "
                    "only affects the SAM 2.1 + GroundingDINO path."
                ),
            ),
        )
        shared.track(
            "perf_tf32",
            gr.Checkbox(
                label="TensorFloat-32 matmuls",
                value=True,
                info=(
                    "Lets any remaining float32 matmul use Ampere+ TF32 tensor cores. "
                    "Roughly 10 bits of mantissa instead of 23 - invisible for "
                    "segmentation, measurably faster."
                ),
            ),
        )
        shared.track(
            "perf_cudnn_benchmark",
            gr.Checkbox(
                label="cuDNN autotuner",
                value=True,
                info=(
                    "Benchmarks convolution algorithms on the first call and reuses the "
                    "winner. SAM 3.1 always runs at a fixed 1008×1008, so the cost is "
                    "paid once and every later image is faster."
                ),
            ),
        )
    with gr.Row():
        shared.track(
            "perf_matmul_precision",
            gr.Dropdown(
                choices=MATMUL_PRECISION_CHOICES,
                value="high",
                label="float32 matmul precision",
                info=(
                    "torch.set_float32_matmul_precision. 'high' enables TF32-class "
                    "kernels, 'highest' forces true float32, 'medium' allows bfloat16 "
                    "accumulation."
                ),
            ),
        )
        shared.track(
            "perf_channels_last",
            gr.Checkbox(
                label="channels-last memory format",
                value=False,
                info=(
                    "Helps convolution-heavy models on tensor cores. SAM 3.1 is mostly "
                    "a transformer, so this rarely helps - measure before enabling."
                ),
            ),
        )
        shared.track(
            "perf_direct_gpu_load",
            gr.Checkbox(
                label="Load weights straight into VRAM",
                value=True,
                info=(
                    "Builds the model on the GPU and reads the safetensors file directly "
                    "into VRAM, skipping the ~3.4 GB float32 copy in system RAM and the "
                    "host-to-device transfer. Roughly 2.5× faster model loading. Turn "
                    "off if your GPU is very small and you prefer a lower peak."
                ),
            ),
        )
    with gr.Row():
        shared.track(
            "perf_chunked_masks",
            gr.Checkbox(
                label="Chunked mask upsampling",
                value=True,
                info=(
                    "Upsamples instance masks to full resolution a few at a time instead "
                    "of all at once. On a 24 MP photo with 20 instances this is the "
                    "difference between a ~1 GB spike and a few tens of MB. Results are "
                    "pixel-identical."
                ),
            ),
        )
        shared.track(
            "perf_mask_chunk",
            gr.Slider(
                minimum=1,
                maximum=64,
                step=1,
                value=4,
                label="Masks per chunk",
                info="Lower = less peak VRAM, marginally more overhead.",
            ),
        )
        shared.track(
            "perf_empty_cache",
            gr.Checkbox(
                label="Release cached VRAM after each image",
                value=False,
                info=(
                    "Calls torch.cuda.empty_cache() between images. Only useful when you "
                    "share the GPU with another application - it makes batches slower."
                ),
            ),
        )
    with gr.Row():
        shared.track(
            "perf_torch_compile",
            gr.Checkbox(
                label="torch.compile the vision backbone",
                value=False,
                info=(
                    "Compiles the heaviest module with TorchInductor/Triton. Adds a "
                    "one-off compile cost of roughly one to three minutes (cached under "
                    ".cache/uipp afterwards) in exchange for faster steady-state "
                    "inference. Worth it for large batches, not for a handful of images. "
                    "If compilation fails the model silently falls back to eager mode."
                ),
            ),
        )
        shared.track(
            "perf_compile_mode",
            gr.Dropdown(
                choices=COMPILE_MODE_CHOICES,
                value="default",
                label="Compile mode",
                info=(
                    "'default' compiles quickly. 'max-autotune' searches for the fastest "
                    "kernels and can take several minutes the first time."
                ),
            ),
        )
        shared.track(
            "perf_compile_backbone",
            gr.Checkbox(
                label="Target the image backbone",
                value=True,
                info="The ViT trunk is where almost all of the time goes.",
            ),
        )
    with gr.Row():
        shared.track(
            "perf_sam3_resolution",
            gr.Slider(
                minimum=504,
                maximum=1512,
                step=252,
                value=1008,
                label="SAM 3.1 inference resolution",
                info=(
                    "Every image is resized to this square before the backbone sees it. "
                    "1008 is what the model was trained at and is what you want; lower is "
                    "faster and lighter but loses small objects, higher costs quadratically "
                    "more and does not add detail the model was trained to use."
                ),
            ),
        )
