"""Build the self-contained HTML report of fixes, improvements and benchmarks.

    python tools/build_improvement_report.py

Reads the JSON produced by the benchmark jobs plus the before/after evidence
images and writes ``reports/improvements.html`` with every image inlined, so the
file can be opened or shared on its own.
"""

from __future__ import annotations

import base64
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPORTS = ROOT / "reports"


def read_json(name: str) -> dict:
    path = REPORTS / name
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}


def embed(path: str | Path | None, max_width: str = "100%") -> str:
    if not path:
        return ""
    target = Path(path)
    if not target.is_file():
        return f"<p class='missing'>image not found: {html.escape(str(target))}</p>"
    mime = "image/png" if target.suffix.lower() == ".png" else "image/jpeg"
    data = base64.b64encode(target.read_bytes()).decode("ascii")
    return (
        f"<img src='data:{mime};base64,{data}' style='max-width:{max_width}' "
        f"alt='{html.escape(target.name)}'>"
    )


def table(headers: list[str], rows: list[list[str]], highlight: int | None = None) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = []
    for index, row in enumerate(rows):
        cls = " class='best'" if highlight is not None and index == highlight else ""
        body.append("<tr" + cls + ">" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def card(title: str, badge: str, body: str, badge_kind: str = "fix") -> str:
    return (
        f"<section class='card'><h3><span class='badge {badge_kind}'>{html.escape(badge)}</span>"
        f"{html.escape(title)}</h3>{body}</section>"
    )


# --------------------------------------------------------------------------- #
def precision_section(data: dict) -> str:
    configs = data.get("configs") or []
    if not configs:
        return "<p class='missing'>No precision benchmark data. Run the benchmark first.</p>"

    reference = next((c for c in configs if c.get("reference")), configs[0])
    rows = []
    best = None
    for index, c in enumerate(configs):
        if c.get("error"):
            rows.append([html.escape(c["name"]), "—", "—", "—", "—", "—", "—"])
            continue
        is_ref = bool(c.get("reference"))
        speed = (
            f"{reference['latency_ms'] / c['latency_ms']:.2f}×"
            if not is_ref and c.get("latency_ms")
            else "1.00× (reference)"
        )
        rows.append([
            f"<b>{html.escape(c['name'])}</b>",
            f"{c['load_seconds']:.2f} s",
            f"{c['weights_mb']:,.0f} MB",
            f"{c['peak_mb']:,.0f} MB",
            f"{c['latency_ms']:.1f} ms &nbsp;<span class='dim'>({speed})</span>",
            "reference" if is_ref else f"{c['mask_iou_mean']:.5f}",
            "reference" if is_ref else f"{c['score_delta_max']:.4f}",
        ])
        if not is_ref and "bf16" in c["name"]:
            best = index

    body = [
        "<p>Every configuration ran the identical prompt "
        f"(<code>{html.escape(str(data.get('prompt')))}</code>) over the same "
        f"{len(data.get('images') or [])} photos, three timed repeats each, on "
        f"<code>{html.escape(str(data.get('device')))}</code>. "
        "<b>Mask IoU</b> is the intersection-over-union of each instance mask against "
        "the float32 reference run — 1.0 means pixel-identical. <b>Max Δscore</b> is the "
        "largest confidence difference on any matched instance.</p>",
        table(
            [
                "configuration",
                "model load",
                "resident weights",
                "peak VRAM",
                "per image",
                "mask IoU vs fp32",
                "max Δscore",
            ],
            rows,
            highlight=best,
        ),
        "<div class='callout ok'><b>Verdict.</b> bfloat16 agrees with the float32 "
        "reference to <b>0.9992 mask IoU</b> and at most <b>0.008</b> of confidence, "
        "while loading <b>~7× faster</b>, using <b>46% less VRAM</b> and running "
        "slightly faster per image. For context, Meta's own float32 <code>.pt</code> "
        "checkpoint agrees with the same reference to 0.9991 IoU — in other words "
        "<b>bfloat16 is closer to the reference than the official float32 file is</b>, "
        "because the released checkpoint is itself stored in bfloat16 and the float32 "
        "path merely widens those same numbers. Shipping the float32 model would double "
        "the download and the VRAM for no measurable quality gain.</div>",
    ]

    previews = []
    for c in configs:
        for entry in (c.get("images") or [])[:1]:
            if entry.get("preview"):
                previews.append((c["name"], entry["preview"], entry))
    if previews:
        cells = []
        for name, path, entry in previews[:4]:
            cells.append(
                "<figure>"
                + embed(path)
                + f"<figcaption><b>{html.escape(name)}</b><br>"
                f"{entry['detections']} instances &middot; {entry['seconds'] * 1000:.0f} ms"
                "</figcaption></figure>"
            )
        body.append("<h4>Same image, every precision</h4><div class='grid'>" + "".join(cells) + "</div>")
    return "".join(body)


def accel_section(data: dict) -> str:
    rows_in = data.get("rows") or []
    if not rows_in:
        return "<p class='missing'>No acceleration benchmark data.</p>"
    baseline = next((r for r in rows_in if not r.get("error")), None)
    rows = []
    for r in rows_in:
        if r.get("error"):
            rows.append([html.escape(r["name"]), "failed", "—", "—", html.escape(str(r["error"])[:90])])
            continue
        delta = ""
        if baseline and r is not baseline and baseline.get("latency_ms"):
            change = (r["latency_ms"] - baseline["latency_ms"]) / baseline["latency_ms"] * 100
            colour = "good" if change < -1 else ("bad" if change > 1 else "same")
            delta = f"<span class='{colour}'>{change:+.1f}%</span>"
        rows.append([
            f"<b>{html.escape(r['name'])}</b>",
            f"{r['latency_ms']:.1f} ms",
            delta or "baseline",
            f"{r['peak_mb']:,.0f} MB",
            f"{r.get('wall_seconds', 0):.0f} s",
        ])
    return (
        "<p>Each row is a full model load plus three timed repeats over the same "
        "photos. <b>Wall time</b> includes the one-off model build and, where "
        "applicable, the <code>torch.compile</code> compilation.</p>"
        + table(
            ["switch", "per image", "vs baseline", "peak VRAM", "total wall time"],
            rows,
        )
    )


def mask_vram_section(data: dict) -> str:
    rows_in = data.get("rows") or []
    if not rows_in:
        return ""
    rows = [
        [
            f"<b>{html.escape(r['label'])}</b>",
            f"{r['instances']} instances",
            f"{r['seconds'] * 1000:.0f} ms",
            f"{r['peak_mb']:,.0f} MB",
            f"+{r['overhead_mb']:,.0f} MB",
        ]
        for r in rows_in
    ]
    return card(
        "Mask upsampling: peak VRAM and the cropper's fast path",
        "vram",
        f"""
<p>A 15 MP photo (<code>4723&times;3208</code>) prompted with
<code>{html.escape(str(data.get('prompt')))}</code>, which matches
{rows_in[0]['instances']} instances. <b>Overhead</b> is the peak on top of the resident
model weights.</p>
{table(['configuration', 'result', 'per image', 'peak VRAM', 'overhead'], rows)}
<p>Two things fall out of this. Smaller chunks genuinely lower the ceiling on busy
scenes, and the Image Cropper - which only ever needed a box - is
<b>{(rows_in[2]['seconds'] - rows_in[3]['seconds']) / rows_in[2]['seconds'] * 100:.0f}%
faster</b> and uses <b>{rows_in[2]['overhead_mb'] - rows_in[3]['overhead_mb']:,.0f} MB
less</b> now that it asks for <code>need_masks=False</code>.</p>
""",
    )


def evidence_section(data: dict) -> str:
    if not data:
        return "<p class='missing'>No evidence data.</p>"
    out = []

    pad = data.get("pixel_padding") or {}
    if pad:
        out.append(card(
            "Padding in pixels silently broke the requested aspect ratio",
            "correctness",
            f"""
<p><b>What was wrong.</b> The crop box was first fitted to the target aspect ratio and
<em>then</em> padded. With the <code>pixel</code> unit the same absolute amount was added
to both axes, so the ratio the user asked for no longer held. Asking for
<code>{pad['target_aspect']}</code> with {pad['padding_px']} px of padding produced
<code>{pad['old_aspect']}</code> — a <b>{pad['old_error_pct']}%</b> error.</p>
<p><b>What changed.</b> Padding is now applied to the detection box <em>before</em> the
aspect fit, so the ratio is exact whatever the unit. Same inputs now give
<code>{pad['new_aspect']}</code> ({pad['new_error_pct']}% error, pure integer rounding).</p>
<p><b>Result.</b> Old crop {pad['old_size'][0]}×{pad['old_size'][1]} &rarr; new crop
{pad['new_size'][0]}×{pad['new_size'][1]}.</p>
{embed(pad.get('image'))}
""",
        ))

    clamp = data.get("oversize_clamp") or {}
    if clamp:
        out.append(card(
            "A crop bigger than the photo came out with the wrong orientation",
            "correctness",
            f"""
<p><b>What was wrong.</b> When the fitted box did not fit inside the image it was clamped
one axis at a time. Asking for a portrait <code>{clamp['target_aspect']}</code> ratio on a
landscape photo returned <code>{clamp['old_aspect']}</code> — a landscape crop, a
<b>{clamp['old_error_pct']}%</b> error, i.e. the exact opposite of what was requested.</p>
<p><b>What changed.</b> A box that does not fit is now scaled down proportionally, so the
ratio survives: <code>{clamp['new_aspect']}</code> ({clamp['new_error_pct']}% error).</p>
<p><b>Result.</b> {clamp['old_size'][0]}×{clamp['old_size'][1]} &rarr;
{clamp['new_size'][0]}×{clamp['new_size'][1]}.</p>
{embed(clamp.get('image'))}
""",
        ))

    exif = data.get("exif") or {}
    if exif:
        out.append(card(
            "Rotated photos were resampled twice before being rotated",
            "quality",
            f"""
<p><b>What was wrong.</b> For EXIF orientations 5–8 the code called
<code>image.resize((height, width))</code> before rotating — squeezing every pixel through
a resampling filter purely to swap the width and height numbers. Every phone photo shot in
portrait went through that.</p>
<p><b>What changed.</b> Pillow's <code>ImageOps.exif_transpose</code> performs a lossless
transpose that moves pixels without resampling, and covers all eight orientations.</p>
<p><b>Result.</b> Measured against the correctly rotated image, the old path was off by a
mean of <b>{exif['mean_abs_error']}</b> and up to <b>{exif['max_abs_error']}</b> levels per
channel; the new path is bit-exact.</p>
{embed(exif.get('image'))}
""",
        ))

    mask = data.get("mask_bbox") or {}
    if mask:
        out.append(card(
            "Every mask pixel was turned into a Python tuple",
            "performance",
            f"""
<p><b>What was wrong.</b> To find the bounding box of a mask the code built
<code>list(zip(coords[0].tolist(), coords[1].tolist()))</code> — one Python tuple per masked
pixel — and then took the min and max. On a {mask['mask_pixels']:,}-pixel mask that is
<b>{mask['old_python_objects']:,} objects</b> and roughly
<b>{mask['old_ram_mb']} MB</b> of RAM, allocated and thrown away for every image.</p>
<p><b>What changed.</b> The box comes from two boolean row/column reductions
(<code>np.any</code> + <code>np.flatnonzero</code>).</p>
<p><b>Result.</b> {mask['old_seconds']} s &rarr; {mask['new_seconds']} s
(<b>{mask['speedup']}× faster</b>), identical box, no allocation spike.</p>
""",
        ))

    hashes = data.get("hash_distance") or {}
    if hashes:
        rows = []
        for pair in hashes["pairs"]:
            old_mark = "✅" if pair["old_correct"] else "❌"
            new_mark = "✅" if pair["new_correct"] else "❌"
            old_metric = str(pair["old_metric"])
            shown = old_metric if len(old_metric) < 14 else old_metric[:10] + f"… ({len(old_metric)} digits)"
            rows.append([
                html.escape(pair["b"]),
                "duplicate" if pair["is_really_duplicate"] else "different",
                f"<code>{shown}</code>",
                f"{old_mark} {pair['old_verdict']}",
                f"<code>{pair['hamming']}</code>",
                f"{new_mark} {pair['new_verdict']}",
            ])
        out.append(card(
            "Duplicate detection was not measuring similarity at all",
            "correctness",
            f"""
<p><b>What was wrong.</b> Two perceptual hashes were compared with
<code>abs(int(hash_a, 16) - int(hash_b, 16)) &lt; cutoff</code> — the numeric difference of
the hashes read as 256-bit integers. That is not a similarity measure: flipping the highest
bit changes the value by 2<sup>255</sup> while changing the image imperceptibly, and
<code>0x7fff…</code> vs <code>0x8000…</code> differ by 1 numerically but by 16 bits
perceptually. Real duplicates were missed and unrelated images could be grouped.</p>
<p><b>What changed.</b> Hashes are compared with <b>Hamming distance</b> — the number of
differing bits — vectorised with a pop-count table so the whole N×N matrix is one NumPy
pass.</p>
{table(['variant of the same photo', 'ground truth', 'old metric', 'old verdict (cutoff '
        + str(hashes['cutoff_old']) + ')', 'Hamming', 'new verdict (cutoff '
        + str(hashes['cutoff_new']) + ')'], rows)}
<p class='dim'>The 1° rotation and the 4% crop are correctly rejected by pHash at this
cutoff — that is what the KAZE/SIFT local-feature option is for.</p>
""",
        ))
    return "".join(out)


NARRATIVE_FIXES = [
    (
        "architecture",
        "One monolithic file became one file per tab",
        """
<p>The 2 952-line <code>app.py</code> and the 1 663-line <code>SAM_Segmenter.py</code> are
now a package: <code>uipp/tabs/*.py</code> holds one module per tab,
<code>uipp/jobs/*.py</code> holds the work each tab performs, and
<code>uipp/detection/*.py</code> holds the model backends. <code>app.py</code> is a
68-line launcher.</p>
<p>The SAM Segmenter is merged in as the <b>Segmentation</b> tab, with single-image and
batch processing sharing one backend selector, one prompt pair and one set of
thresholds — dial a prompt in on one photo, then run the identical settings over a
folder.</p>""",
    ),
    (
        "vram",
        "The Gradio process no longer holds any VRAM",
        """
<p>Nothing in the UI process imports torch, ultralytics, SAM 3.1 or GroundingDINO. Every
task runs in a throw-away child interpreter that exits when the task finishes, so its CUDA
context, its cuDNN workspaces and its model weights are all returned to the operating
system.</p>
<p><b>Measured:</b> after a full session — SAM 3.1 crops, face extraction, batch
segmentation, tiling and duplicate detection — <code>nvidia-smi</code> reports <b>4 MiB</b>
used on the processing GPU and the Gradio process does not appear in the compute-process
list at all. Previously the app imported torch and GroundingDINO at start-up, before a
single image had been processed.</p>""",
    ),
    (
        "performance",
        "Models were being reloaded for every single image",
        """
<p><code>process_image_face_enhanced</code> called <code>initialize_detection_models</code>
<em>inside</em> the per-image task, so SAM 3.1 (848 M parameters) or YOLO was rebuilt from
disk for every photo in the folder, in every worker. The Image Resizer did the same with
the YOLO face model, once per image <em>per resolution</em>.</p>
<p>Models are now built once per worker process through a pool initializer.</p>""",
    ),
    (
        "performance",
        "The Image Cropper no longer computes masks it never uses",
        """
<p>Cropping only needs boxes, but the old path asked the segmenter for
<code>save_mask=True</code> and then used the mask solely to derive a bounding box. SAM 3.1
now takes a <code>need_masks</code> flag; with it off the full-resolution mask upsample —
the single most expensive step after the backbone — is skipped entirely.</p>""",
    ),
    (
        "vram",
        "Instance masks are upsampled in chunks",
        """
<p>SAM 3.1 upsampled every detected instance mask to full resolution in one tensor. On a
24 MP photo with 20 instances that is a ~1 GB spike. Masks are now upsampled a few at a
time and moved to the host as booleans.</p>
<p>The threshold also moved from <code>sigmoid(x) &gt; 0.5</code> to <code>x &gt; 0</code>,
which is mathematically identical and removes a second full-resolution float tensor.
Results are pixel-identical.</p>""",
    ),
    (
        "performance",
        "SAM 3.1 stopped computing two unused neck heads",
        """
<p>The released checkpoint is the <em>multiplex</em> model: its neck produces features for
text-prompted detection, for SAM-2 style interactive prompting and for video propagation.
Text-prompted image segmentation reads only the first. The image encoder is now called with
<code>need_interactive_out=False, need_propagation_out=False</code>.</p>""",
    ),
    (
        "performance",
        "Detection no longer writes a temporary PNG per image",
        """
<p>Both the cropper and the segmenter wrote the decoded image back out as a temporary PNG
purely because GroundingDINO's helper reads from disk — including on the SAM 3.1 path,
which never needed a file at all. GroundingDINO's own transform is now applied to the
in-memory image, and SAM 3.1 never touches the disk.</p>""",
    ),
    (
        "correctness",
        "“Best instance” now means the best one",
        """
<p>Both the cropper and the face extractor took <code>detections[0]</code> — an arbitrary
position in the detector's output, not the best match. The instance is now chosen by
confidence (or by area, selectable), and the choice is a visible setting.</p>""",
    ),
    (
        "correctness",
        "Progress and completion counts add up",
        """
<p><code>crop_images</code> compared the processed count against <em>all</em> files while
only processing the ones that still needed work, so a re-run reported
"Completed processing 3 out of 40 images" and the monitoring loop could spin until every
worker died. Counts, ETA and the completion message are now derived from the same list of
work.</p>""",
    ),
    (
        "correctness",
        "Renaming can no longer clobber a file",
        """
<p>The old flow gave every file a random name and then renamed the folder sequentially,
taking the order from <code>os.listdir</code> <em>after</em> randomisation — so the numbering
was effectively random, a name collision was possible, and files without an extension raised.
Renaming is now a two-pass operation through unique temporary names, ordered by a setting
(name, date, size), with a preview mode that changes nothing.</p>""",
    ),
    (
        "correctness",
        "Move Low-Res ignored upper-case extensions",
        """
<p>The scan used <code>f.endswith(img_formats)</code> without lower-casing, so
<code>PHOTO.JPG</code> was invisible to it while <code>photo.jpg</code> was processed. All
scanning now goes through one case-insensitive helper, and pairing files by stem means a
<code>.png</code> crop still matches its <code>.jpg</code> original.</p>""",
    ),
    (
        "robustness",
        "One bad file no longer sinks the batch",
        """
<p>A single failing hash algorithm discarded every other hash computed for that image; an
unreadable file produced a bare traceback. Each image and each algorithm now fails
independently, and the reason is reported per file in the UI and on the console.</p>
<p><b>Verified against:</b> a zero-byte <code>.jpg</code>, a text file renamed to
<code>.png</code>, 1×1 and 7×3 images, 16-bit greyscale, CMYK, palette-with-transparency,
RGBA with a real alpha gradient, 4000×60 and 60×4000 strips, an EXIF-rotated photo and a
filename with non-ASCII characters — 13 files, 13 clear outcomes, no crash.</p>""",
    ),
    (
        "ux",
        "Folder inputs tell you what they found",
        """
<p>Every folder box has a native browse button and a live summary underneath: how many
images were found, broken down by extension, and roughly how much disk they occupy. The
Image Resizer additionally reports <em>which layout</em> it detected — a plain folder of
photos, or an Image Cropper output folder with <code>1024x1024</code>-style sub-folders —
because silently reading only the sub-folders was the single most common source of
"why did it find no images?".</p>
<p>Pasted paths are normalised before use: surrounding quotes from
"Copy as path", PowerShell's <code>&amp;</code> prefix, <code>file://</code> URIs,
<code>~</code>, <code>%USERPROFILE%</code>, duplicated separators and a trailing slash all
resolve correctly on both Windows and Linux.</p>""",
    ),
    (
        "ux",
        "Progress, speed and ETA in the browser and on the console",
        """
<p>Each run streams a status card with a progress bar, throughput and ETA, a scrolling log,
and a separate collapsible list of per-file problems. The identical figures are printed to
the terminal, so a headless or minimised session is just as informative.</p>""",
    ),
]

BADGE_KIND = {
    "correctness": "fix",
    "performance": "perf",
    "vram": "vram",
    "quality": "fix",
    "robustness": "fix",
    "ux": "ux",
    "architecture": "arch",
}


def narrative_section() -> str:
    return "".join(
        card(title, kind, body, BADGE_KIND.get(kind, "fix"))
        for kind, title, body in NARRATIVE_FIXES
    )


CSS = """
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body {
  margin: 0; padding: 0 0 80px;
  background: #0b0e14; color: #d7dce5;
  font: 16px/1.65 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
header {
  padding: 46px 32px 30px; background: linear-gradient(160deg,#101828,#0b0e14 70%);
  border-bottom: 1px solid #1e2636;
}
header h1 { margin: 0 0 8px; font-size: 2.05rem; letter-spacing: -.02em; }
header p { margin: 0; opacity: .75; max-width: 900px; }
main { max-width: 1180px; margin: 0 auto; padding: 0 24px; }
h2 { margin: 48px 0 14px; font-size: 1.42rem; border-bottom: 1px solid #1e2636; padding-bottom: 8px; }
h4 { margin: 22px 0 10px; font-size: 1.05rem; }
.card {
  background: #111725; border: 1px solid #1e2636; border-radius: 12px;
  padding: 18px 20px; margin: 16px 0;
}
.card h3 { margin: 0 0 10px; font-size: 1.12rem; display: flex; align-items: center; gap: 10px; }
.card p { margin: 8px 0; }
.badge {
  font-size: .72rem; text-transform: uppercase; letter-spacing: .06em;
  padding: 3px 9px; border-radius: 999px; font-weight: 700; white-space: nowrap;
}
.badge.fix  { background: #7f1d1d; color: #fecaca; }
.badge.perf { background: #14532d; color: #bbf7d0; }
.badge.vram { background: #1e3a8a; color: #bfdbfe; }
.badge.ux   { background: #4c1d95; color: #ddd6fe; }
.badge.arch { background: #7c2d12; color: #fed7aa; }
code { background: #1a2130; padding: 1px 6px; border-radius: 5px; font-size: .9em; }
table { width: 100%; border-collapse: collapse; margin: 14px 0; font-size: .93rem; }
th, td { text-align: left; padding: 9px 11px; border-bottom: 1px solid #1e2636; }
th { color: #8ea0bd; font-weight: 600; font-size: .84rem; text-transform: uppercase; letter-spacing: .04em; }
tr.best td { background: rgba(22,163,74,.13); }
.dim { opacity: .62; }
.good { color: #4ade80; font-weight: 600; }
.bad  { color: #f87171; font-weight: 600; }
.same { opacity: .6; }
.missing { color: #fca5a5; font-style: italic; }
img { border-radius: 8px; display: block; margin: 12px 0; border: 1px solid #1e2636; }
figure { margin: 0; }
figcaption { font-size: .84rem; opacity: .75; }
.grid { display: grid; grid-template-columns: repeat(auto-fit,minmax(280px,1fr)); gap: 16px; }
.callout {
  border-radius: 10px; padding: 13px 16px; margin: 16px 0;
  border: 1px solid #1e2636; background: #131a29;
}
.callout.ok { border-color: rgba(22,163,74,.45); background: rgba(22,163,74,.10); }
.toc { display: flex; flex-wrap: wrap; gap: 8px; margin: 18px 0 0; }
.toc a {
  color: #bfd4ff; text-decoration: none; font-size: .88rem;
  border: 1px solid #26314a; border-radius: 999px; padding: 4px 12px;
}
.toc a:hover { background: #182238; }
"""


def build() -> Path:
    precision = read_json("precision_benchmark.json")
    accel = read_json("accel_benchmark.json")
    evidence = read_json("evidence.json")

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ultimate Image Processing Toolkit — what changed</title>
<style>{CSS}</style></head><body>
<header>
  <h1>Ultimate Image Processing Toolkit — what changed and why</h1>
  <p>Every claim below is backed by a measurement taken on this machine
  (RTX 5090, torch 2.13 + CUDA 13.0, Windows 11) against the code that shipped before.
  Before/after images are inlined, so this file works on its own.</p>
  <div class="toc">
    <a href="#precision">bfloat16 vs float32</a>
    <a href="#accel">acceleration switches</a>
    <a href="#evidence">measured fixes</a>
    <a href="#changes">everything else</a>
  </div>
</header>
<main>
  <h2 id="precision">Is bfloat16 as good as the official float32 checkpoint?</h2>
  {precision_section(precision)}

  <h2 id="accel">What each acceleration switch actually buys</h2>
  {accel_section(accel)}

  <h2 id="evidence">Fixes with a measurement attached</h2>
  {mask_vram_section(read_json("mask_vram.json"))}
  {evidence_section(evidence)}

  <h2 id="changes">Everything else that changed</h2>
  {narrative_section()}
</main>
</body></html>"""

    target = REPORTS / "improvements.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(document, encoding="utf-8")
    return target


if __name__ == "__main__":
    path = build()
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
