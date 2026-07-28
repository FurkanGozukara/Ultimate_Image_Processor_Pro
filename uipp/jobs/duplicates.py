"""Find Duplicates job.

The headline fix: perceptual hashes are now compared with **Hamming distance**,
which is what a perceptual hash is for.  The previous implementation did
``abs(int(hash_a, 16) - int(hash_b, 16)) < cutoff`` - the numeric difference of
the two hashes read as big integers.  That is not a similarity measure at all:
``0x7fff`` and ``0x8000`` differ by 1 numerically but by 16 bits perceptually, so
completely different images were reported as duplicates while genuine near
duplicates were missed.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..constants import MULTI_HASH_ALGORITHMS
from ..imaging import list_images
from .pool import init_plain_worker, map_pool, worker_extra

_BIT_HASHES = ("ahash", "dhash", "phash", "whash")
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)

# OpenCV keeps moving its local-feature detectors between the main and contrib
# builds (KAZE and AKAZE are gone from the OpenCV 5 main module entirely).  The
# "kaze" option therefore means "the best local-feature detector this build
# offers", resolved once at runtime.
_FEATURE_CANDIDATES = (
    ("KAZE", "KAZE_create", "l2"),
    ("AKAZE", "AKAZE_create", "hamming"),
    ("SIFT", "SIFT_create", "l2"),
    ("BRISK", "BRISK_create", "hamming"),
    ("ORB", "ORB_create", "hamming"),
)


def feature_detector():
    """Return ``(name, detector, norm)`` for local-feature matching, or None."""

    import cv2

    for name, factory, norm in _FEATURE_CANDIDATES:
        maker = getattr(cv2, factory, None)
        if maker is None:
            continue
        try:
            return name, maker(), norm
        except Exception:
            continue
    return None


def feature_backend_name() -> str:
    """Human-readable name of the local-feature detector in this build."""

    try:
        found = feature_detector()
    except Exception:
        return "unavailable"
    return found[0] if found else "unavailable"


class UnionFind:
    """Disjoint-set with path compression, used to group duplicates."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def find(self, item: str) -> str:
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0
            return item
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return
        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


def hash_one(path: str) -> dict[str, Any]:
    """Compute every requested hash for a single image (worker body)."""

    import cv2
    import imagehash
    from PIL import Image

    params = worker_extra()
    algorithms = params["algorithms"]
    hash_size = int(params.get("hash_size", 16))
    color_bins = int(params.get("color_bins", 8))
    name = os.path.basename(path)

    try:
        with Image.open(path) as handle:
            handle.load()
            image = handle.convert("RGB")
    except Exception as exc:
        return {"ok": False, "name": name, "path": path, "error": f"could not read: {exc}"}

    out: dict[str, Any] = {"ok": True, "name": name, "path": path, "hashes": {}, "notes": []}
    for algorithm in algorithms:
        # One algorithm failing must not throw away the hashes that did work.
        try:
            if algorithm == "ahash":
                value = imagehash.average_hash(image, hash_size=hash_size)
            elif algorithm == "dhash":
                value = imagehash.dhash(image, hash_size=hash_size)
            elif algorithm == "phash":
                value = imagehash.phash(image, hash_size=hash_size)
            elif algorithm == "whash":
                value = imagehash.whash(image, hash_size=_pow2(hash_size))
            elif algorithm == "colorhash":
                array = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
                hist = cv2.calcHist(
                    [array],
                    [0, 1, 2],
                    None,
                    [color_bins] * 3,
                    [0, 256, 0, 256, 0, 256],
                )
                out["hashes"]["colorhash"] = cv2.normalize(hist, hist).flatten().astype(np.float32)
                continue
            elif algorithm == "kaze":
                found = feature_detector()
                if found is None:
                    out["notes"].append("local-feature matching unavailable in this OpenCV build")
                    continue
                _feature_name, detector, norm = found
                gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
                _keypoints, descriptors = detector.detectAndCompute(gray, None)
                out["hashes"]["kaze"] = descriptors if descriptors is not None else None
                out["feature_norm"] = norm
                continue
            else:
                continue
            out["hashes"][algorithm] = np.packbits(value.hash.flatten())
        except Exception as exc:
            out["notes"].append(f"{algorithm}: {exc}")
    if not out["hashes"]:
        detail = "; ".join(out["notes"]) or "no algorithm produced a hash"
        return {"ok": False, "name": name, "path": path, "error": f"hashing failed: {detail}"}
    return out


def _pow2(value: int) -> int:
    """wHash needs a power-of-two hash size."""

    value = max(2, int(value))
    power = 1
    while power * 2 <= value:
        power *= 2
    return power


def _bit_distance_matrix(packed: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances for packed bit hashes, in blocks."""

    count = packed.shape[0]
    result = np.zeros((count, count), dtype=np.uint16)
    block = 256
    for start in range(0, count, block):
        stop = min(count, start + block)
        xor = np.bitwise_xor(packed[start:stop, None, :], packed[None, :, :])
        result[start:stop] = _POPCOUNT[xor].sum(axis=2)
    return result


def _chi_square_matrix(hists: np.ndarray) -> np.ndarray:
    """OpenCV-compatible chi-square distance between normalised histograms."""

    count = hists.shape[0]
    result = np.zeros((count, count), dtype=np.float32)
    block = 128
    for start in range(0, count, block):
        stop = min(count, start + block)
        a = hists[start:stop, None, :]
        b = hists[None, :, :]
        diff = a - b
        denominator = a
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(denominator != 0, (diff * diff) / denominator, 0.0)
        result[start:stop] = term.sum(axis=2)
    return result


def run(payload: dict[str, Any], ctx) -> dict[str, Any]:
    source = str(payload.get("source_folder") or "").strip()
    destination = str(payload.get("destination_folder") or "").strip()
    if not source or not os.path.isdir(source):
        return {"ok": False, "error": f"Source folder does not exist: {source or '(empty)'}"}
    if not destination:
        return {"ok": False, "error": "Please set a destination folder for the duplicates."}
    if os.path.abspath(destination) == os.path.abspath(source):
        return {"ok": False, "error": "Destination folder must be different from the source folder."}

    algorithm = str(payload.get("algorithm") or "phash")
    algorithms = list(MULTI_HASH_ALGORITHMS) if algorithm == "multi-hash" else [algorithm]
    cutoffs = dict(payload.get("cutoffs") or {})
    min_agreement = max(1, int(payload.get("min_agreement", 1)))

    ctx.status(f"Scanning {source}", force=True)
    files = list_images(
        source,
        recursive=bool(payload.get("recursive", True)),
        include_exotic=bool(payload.get("include_exotic", False)),
    )
    if not files:
        return {"ok": False, "error": f"No images found in {source}"}

    max_images = int(payload.get("max_images", 0))
    truncated = 0
    if max_images and len(files) > max_images:
        truncated = len(files) - max_images
        files = files[:max_images]
        ctx.status(
            f"Limiting to the first {max_images} images ({truncated} skipped by the safety cap)",
            level="warning",
            force=True,
        )

    params = {
        "algorithms": algorithms,
        "hash_size": int(payload.get("hash_size", 16)),
        "color_bins": int(payload.get("color_bins", 8)),
    }
    ctx.status(f"Hashing {len(files)} image(s) with {', '.join(algorithms)}", force=True)
    started = time.time()
    results = map_pool(
        hash_one,
        files,
        ctx=ctx,
        workers=int(payload.get("workers", 4)),
        initializer=init_plain_worker,
        initargs=(params,),
        label="hash",
    )

    usable = [r for r in results if r.get("ok") and r.get("hashes")]
    failures = [r for r in results if not r.get("ok")]
    if len(usable) < 2:
        return {
            "ok": True,
            "groups": 0,
            "duplicates": 0,
            "failed": len(failures),
            "message": f"Only {len(usable)} image(s) could be hashed; nothing to compare.",
            "errors": [f"{r.get('name')}: {r.get('error')}" for r in failures[:200]],
        }

    ctx.status(f"Comparing {len(usable)} image(s)", force=True)
    paths = [r["path"] for r in usable]
    votes = np.zeros((len(usable), len(usable)), dtype=np.uint8)

    notes: list[str] = []
    for name in algorithms:
        ctx.check_cancel()
        if name in _BIT_HASHES or name == "colorhash":
            indices = [i for i, r in enumerate(usable) if r["hashes"].get(name) is not None]
            if len(indices) < 2:
                notes.append(f"{name}: too few images produced this hash, skipped")
                continue
            stacked = np.stack([usable[i]["hashes"][name] for i in indices])
            if name == "colorhash":
                cutoff = float(cutoffs.get("colorhash", 50))
                distances = _chi_square_matrix(stacked)
            else:
                cutoff = int(cutoffs.get(name, 8))
                distances = _bit_distance_matrix(stacked)
            hits = distances <= cutoff
            index_array = np.asarray(indices)
            votes[np.ix_(index_array, index_array)] += hits.astype(np.uint8)
            ctx.status(f"{name}: {int(hits.sum() - len(indices)) // 2} candidate pair(s)")
        elif name == "kaze":
            if not any(r["hashes"].get("kaze") is not None for r in usable):
                notes.append("local-feature matching unavailable, skipped")
                continue
            votes += _kaze_votes(usable, int(cutoffs.get("kaze", 40)), ctx)

    np.fill_diagonal(votes, 0)
    union = UnionFind()
    pairs: list[tuple[str, str, int]] = []
    rows, cols = np.nonzero(votes >= min_agreement)
    for i, j in zip(rows.tolist(), cols.tolist()):
        if i >= j:
            continue
        union.union(paths[i], paths[j])
        pairs.append((paths[i], paths[j], int(votes[i, j])))

    groups: dict[str, list[str]] = {}
    for path in paths:
        groups.setdefault(union.find(path), []).append(path)
    duplicate_groups = [sorted(members) for members in groups.values() if len(members) > 1]

    os.makedirs(destination, exist_ok=True)
    moved: list[str] = []
    if payload.get("move_duplicates", True):
        import shutil

        for members in duplicate_groups:
            keeper = _pick_keeper(members, payload.get("keep_rule", "First alphabetically"))
            for member in members:
                if member == keeper:
                    continue
                try:
                    relative = os.path.relpath(member, source)
                    target = Path(destination) / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(member, target)
                    moved.append(str(target))
                except Exception as exc:
                    failures.append({"name": os.path.basename(member), "error": str(exc)})

    report_path = Path(destination) / "duplicates.txt"
    _write_report(report_path, source, duplicate_groups, pairs, payload.get("keep_rule"))

    total_duplicates = sum(len(g) - 1 for g in duplicate_groups)
    elapsed = time.time() - started
    warnings = sorted({note for r in usable for note in (r.get("notes") or [])})
    return {
        "ok": True,
        "groups": len(duplicate_groups),
        "duplicates": total_duplicates,
        "moved": len(moved),
        "failed": len(failures),
        "report": str(report_path),
        "errors": [f"{r.get('name')}: {r.get('error')}" for r in failures[:200]]
        + [f"note: {n}" for n in (notes + warnings)[:20]],
        "seconds": round(elapsed, 2),
        "message": (
            f"Found {total_duplicates} duplicate(s) in {len(duplicate_groups)} group(s) "
            f"across {len(usable)} image(s) in {elapsed:.1f}s. "
            f"Moved {len(moved)}. Report: {report_path}"
            + (f" ({truncated} image(s) skipped by the safety cap)" if truncated else "")
        ),
    }


def _kaze_votes(usable: list[dict], min_matches: int, ctx) -> np.ndarray:
    import cv2

    count = len(usable)
    votes = np.zeros((count, count), dtype=np.uint8)
    descriptors = [r["hashes"].get("kaze") for r in usable]
    norm = next((r.get("feature_norm") for r in usable if r.get("feature_norm")), "l2")
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING if norm == "hamming" else cv2.NORM_L2)
    for i in range(count):
        ctx.check_cancel()
        if descriptors[i] is None or len(descriptors[i]) < 2:
            continue
        for j in range(i + 1, count):
            if descriptors[j] is None or len(descriptors[j]) < 2:
                continue
            try:
                matches = matcher.knnMatch(descriptors[i], descriptors[j], k=2)
            except cv2.error:
                continue
            good = sum(
                1
                for pair in matches
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
            )
            if good >= min_matches:
                votes[i, j] = 1
                votes[j, i] = 1
        if count > 40 and i % 10 == 0:
            ctx.status(f"KAZE matching {i}/{count}")
    return votes


def _pick_keeper(members: list[str], rule: str | None) -> str:
    rule = str(rule or "First alphabetically")
    if rule.startswith("Largest file"):
        return max(members, key=lambda p: _safe_size(p))
    if rule.startswith("Highest resolution"):
        return max(members, key=_safe_pixels)
    if rule.startswith("Oldest"):
        return min(members, key=lambda p: _safe_mtime(p))
    return sorted(members)[0]


def _safe_size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _safe_mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def _safe_pixels(path: str) -> int:
    try:
        from PIL import Image

        with Image.open(path) as handle:
            return handle.width * handle.height
    except Exception:
        return 0


def _write_report(
    path: Path,
    source: str,
    groups: Iterable[list[str]],
    pairs: Iterable[tuple[str, str, int]],
    keep_rule: str | None,
) -> None:
    lines = [
        "Duplicate report",
        f"Source folder: {source}",
        f"Kept per group: {keep_rule or 'First alphabetically'}",
        "",
        "Matching pairs (path A | path B | algorithms in agreement):",
    ]
    for a, b, votes in pairs:
        lines.append(f"  {a} | {b} | {votes}")
    lines.extend(["", "Groups:"])
    for index, members in enumerate(groups, 1):
        lines.append(f"  Group {index} (kept: {members[0]})")
        for member in members[1:]:
            lines.append(f"    duplicate: {member}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
