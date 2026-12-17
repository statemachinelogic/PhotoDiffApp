"""Compare two photos in memory.

The pipeline decodes once, aligns the comparison onto the original, and
returns regions in the working-image coordinate space.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 150_000_000

WORKING_EDGES = {"fast": 1280, "balanced": 2048, "full": 4096}
ALIGN_EDGE = 1600
MAX_REGIONS = 300


class ImageRejected(Exception):
    """The upload is not a usable image."""


class CompareCancelled(Exception):
    """The caller asked the compare to stop between stages."""


@dataclass
class Settings:
    sensitivity: int = 50
    ignore_lighting: bool = True
    working: str = "balanced"
    allow_unaligned: bool = False
    alignment_mode: str = "auto"
    noise: int = 50
    edge_tolerance: int = 1
    exclude: list[tuple[float, float, float, float]] = field(default_factory=list)
    max_bytes: int = 25 * 1024 * 1024
    max_edge: int = 12000

    @property
    def working_edge(self) -> int:
        return WORKING_EDGES.get(self.working, WORKING_EDGES["balanced"])


@dataclass
class Alignment:
    method: str
    applied: bool
    inliers: int
    inlier_ratio: float
    confidence: float
    message: str
    transform: str = ""


@dataclass
class Region:
    id: int
    x: int
    y: int
    width: int
    height: int
    area: int
    score: float


@dataclass
class CompareResult:
    alignment: Alignment
    working_width: int
    working_height: int
    source_original: tuple[int, int]
    source_comparison: tuple[int, int]
    resized: bool
    regions: list[Region]
    truncated: bool
    original_rgb: np.ndarray
    aligned_rgb: np.ndarray
    overlay_rgb: np.ndarray
    heatmap_rgb: np.ndarray
    crops: dict[int, np.ndarray]
    changed_percent: float = 0.0
    ssim: float = 1.0


ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "HEIF"}
HEIF_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"}


def _heif_brand(data: bytes) -> bytes | None:
    if len(data) < 12 or data[4:8] != b"ftyp":
        return None
    return data[8:12]


def _register_heif() -> bool:
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        return False
    register_heif_opener()
    return True


def decode_image(data: bytes, settings: Settings) -> np.ndarray:
    """Return an upright RGB array, or raise ImageRejected."""
    if not data or len(data) > settings.max_bytes:
        raise ImageRejected("file is empty or larger than the upload limit")
    brand = _heif_brand(data)
    if brand is not None and brand not in HEIF_BRANDS:
        raise ImageRejected("Use a JPEG, PNG, WEBP, BMP, or HEIC image.")
    if brand in HEIF_BRANDS and not _register_heif():
        raise ImageRejected("HEIC support is not installed.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.seek(0)
            fmt = (image.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise ImageRejected("Use a JPEG, PNG, WEBP, BMP, or HEIC image.")
            width, height = image.size
            if width < 2 or height < 2:
                raise ImageRejected("image is too small")
            if max(width, height) > settings.max_edge or width * height > Image.MAX_IMAGE_PIXELS:
                raise ImageRejected("image dimensions exceed the limit")
            upright = ImageOps.exif_transpose(image)
            return np.asarray(upright.convert("RGB"), dtype=np.uint8)
    except ImageRejected:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageRejected("file is not a readable image") from exc


def compare(
    original_bytes: bytes,
    comparison_bytes: bytes,
    settings: Settings,
    progress=None,
) -> CompareResult:
    def report(stage: str, percent: int) -> None:
        if progress is not None:
            progress(stage, percent)

    report("decode", 8)
    original = decode_image(original_bytes, settings)
    if original_bytes == comparison_bytes:
        return _identical(original, settings, report)

    comparison = decode_image(comparison_bytes, settings)
    report("decode", 18)
    if original.shape == comparison.shape and np.array_equal(original, comparison):
        return _identical(original, settings, report)

    source_original = (int(original.shape[1]), int(original.shape[0]))
    source_comparison = (int(comparison.shape[1]), int(comparison.shape[0]))
    edge = settings.working_edge
    original_work = _resize_long_edge(original, edge)
    comparison_work = _resize_long_edge(comparison, edge)
    resized = original_work.shape != original.shape or comparison_work.shape != comparison.shape

    report("align", 32)
    if settings.alignment_mode == "in_place":
        aligned, valid, alignment = _in_place(original_work, comparison_work)
    else:
        aligned, valid, alignment = _align(original_work, comparison_work, settings.alignment_mode)
    if not alignment.applied:
        if not settings.allow_unaligned:
            blank = np.zeros_like(original_work)
            report("done", 100)
            return CompareResult(
                alignment=alignment,
                working_width=int(original_work.shape[1]),
                working_height=int(original_work.shape[0]),
                source_original=source_original,
                source_comparison=source_comparison,
                resized=resized,
                regions=[],
                truncated=False,
                original_rgb=original_work,
                aligned_rgb=blank,
                overlay_rgb=original_work.copy(),
                heatmap_rgb=np.zeros_like(original_work),
                crops={},
            )
        aligned, valid = _letterbox(comparison_work, original_work.shape[0], original_work.shape[1])
        alignment = Alignment(
            method="none",
            applied=False,
            inliers=0,
            inlier_ratio=0.0,
            confidence=0.0,
            message="These could not be lined up.",
        )

    report("normalize", 55)
    mask, lightness = _difference_mask(original_work, aligned, valid, settings)
    report("diff", 74)
    regions, truncated = _regions(mask, lightness, settings)
    report("encode", 90)
    overlay = _overlay(aligned, mask)
    heatmap = _heatmap(lightness, valid)
    crops = _crops(overlay, regions)
    changed_percent, score = _summary_scores(original_work, aligned, mask, valid)
    report("done", 100)
    return CompareResult(
        alignment=alignment,
        working_width=int(original_work.shape[1]),
        working_height=int(original_work.shape[0]),
        source_original=source_original,
        source_comparison=source_comparison,
        resized=resized,
        regions=regions,
        truncated=truncated,
        original_rgb=original_work,
        aligned_rgb=aligned,
        overlay_rgb=overlay,
        heatmap_rgb=heatmap,
        crops=crops,
        changed_percent=changed_percent,
        ssim=score,
    )


def _identical(original: np.ndarray, settings: Settings, report) -> CompareResult:
    work = _resize_long_edge(original, settings.working_edge)
    report("done", 100)
    return CompareResult(
        alignment=Alignment("identical", True, 0, 1.0, 1.0, "These already share a frame."),
        working_width=int(work.shape[1]),
        working_height=int(work.shape[0]),
        source_original=(int(original.shape[1]), int(original.shape[0])),
        source_comparison=(int(original.shape[1]), int(original.shape[0])),
        resized=work.shape != original.shape,
        regions=[],
        truncated=False,
        original_rgb=work,
        aligned_rgb=work.copy(),
        overlay_rgb=work.copy(),
        heatmap_rgb=np.zeros_like(work),
        crops={},
    )


def _resize_long_edge(rgb: np.ndarray, edge: int) -> np.ndarray:
    height, width = rgb.shape[:2]
    long_edge = max(height, width)
    if long_edge <= edge:
        return rgb
    scale = edge / long_edge
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def _gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _aspect(rgb: np.ndarray) -> float:
    height, width = rgb.shape[:2]
    return width / height


def _align(original: np.ndarray, comparison: np.ndarray, mode: str = "auto"):
    """Pick the warp that leaves the smallest lighting-normalized residual."""
    message = "These could not be lined up."
    failed = Alignment("none", False, 0, 0.0, 0.0, message)
    candidates: list[tuple[float, np.ndarray, np.ndarray, Alignment]] = []

    if mode == "auto" and original.shape == comparison.shape:
        valid = cv2.erode(np.full(original.shape[:2], 255, np.uint8), np.ones((3, 3), np.uint8), iterations=1)
        identity = Alignment("identity", True, 0, 1.0, 1.0, "")
        candidates.append((_residual(original, comparison, valid), comparison.copy(), valid, identity))

    orig_small = _resize_long_edge(original, ALIGN_EDGE)
    comp_small = _resize_long_edge(comparison, ALIGN_EDGE)
    feature = _feature_homography(_gray(orig_small), _gray(comp_small))
    if feature is not None and mode in {"auto", "homography"}:
        name, homography, inliers, ratio = feature
        homography = _scale_homography(homography, orig_small, original, comp_small, comparison)
        aligned, valid = _warp_perspective(comparison, homography, original.shape)
        if _valid_fraction(valid) >= 0.4:
            info = Alignment(name, True, inliers, ratio, ratio, "These were lined up.", "homography")
            candidates.append((_residual(original, aligned, valid), aligned, valid, info))

    if mode in {"auto", "affine", "translation"} and abs(_aspect(original) - _aspect(comparison)) <= 0.02:
        matched = cv2.resize(
            comp_small,
            (orig_small.shape[1], orig_small.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
        ecc = _ecc_affine(_gray(orig_small), _gray(matched))
        if mode in {"auto", "affine"} and ecc is not None and ecc[0] >= 0.8:
            confidence, warp = ecc
            warp = _scale_affine(warp, orig_small, original, comparison)
            aligned, valid = _warp_affine(comparison, warp, original.shape)
            if _valid_fraction(valid) >= 0.4:
                info = Alignment("ecc", True, 0, 0.0, confidence, "These were lined up.", "affine")
                candidates.append((_residual(original, aligned, valid), aligned, valid, info))
        phase = _phase_shift(_gray(orig_small), _gray(matched))
        if mode in {"auto", "translation"} and phase is not None and phase[0] >= 0.25:
            confidence, shift = phase
            warp = _scale_translation(shift, orig_small, original, comparison)
            aligned, valid = _warp_affine(comparison, warp, original.shape)
            if _valid_fraction(valid) >= 0.4:
                shift_text = f"shift {warp[0, 2]:.0f} px, {warp[1, 2]:.0f} px"
                info = Alignment("phase", True, 0, 0.0, confidence, "These were lined up.", shift_text)
                candidates.append((_residual(original, aligned, valid), aligned, valid, info))

    if not candidates:
        return None, None, failed

    identity_score = next((score for score, _, _, info in candidates if info.method == "identity"), None)
    scored = []
    for score, aligned, valid, info in candidates:
        if info.method != "identity" and identity_score is not None and score > identity_score - 3.0:
            continue
        scored.append((score, aligned, valid, info))
    if not scored:
        scored = [item for item in candidates if item[3].method == "identity"]
    score, aligned, valid, info = min(scored, key=lambda item: item[0])
    if info.method == "identity":
        info = Alignment("identity", True, 0, 1.0, 1.0, "These already share a frame.", "in place")
    return aligned, valid, info


def _residual(original: np.ndarray, aligned: np.ndarray, valid: np.ndarray) -> float:
    if _valid_fraction(valid) < 0.4:
        return 1e9
    original_l = cv2.cvtColor(original, cv2.COLOR_RGB2LAB)[:, :, 0]
    aligned_l = _match_channel(cv2.cvtColor(aligned, cv2.COLOR_RGB2LAB)[:, :, 0], original_l)
    diff = cv2.absdiff(original_l, aligned_l)
    usable = valid >= 128
    if not np.any(usable):
        return 1e9
    return float(diff[usable].mean())


def _feature_homography(original_gray: np.ndarray, comparison_gray: np.ndarray):
    if hasattr(cv2, "AKAZE_create"):
        detector = cv2.AKAZE_create()
        norm = cv2.NORM_HAMMING
        name = "akaze"
    else:
        detector = cv2.SIFT_create()
        norm = cv2.NORM_L2
        name = "sift"
    keypoints_o, desc_o = detector.detectAndCompute(original_gray, None)
    keypoints_c, desc_c = detector.detectAndCompute(comparison_gray, None)
    if desc_o is None or desc_c is None or len(keypoints_o) < 8 or len(keypoints_c) < 8:
        return None
    pairs = cv2.BFMatcher(norm).knnMatch(desc_c, desc_o, k=2)
    good = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        best, second = pair
        if best.distance < 0.75 * second.distance:
            good.append(best)
    if len(good) < 12:
        return None
    src = np.float32([keypoints_c[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([keypoints_o[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    homography, mask = cv2.findHomography(src, dst, method, 4.0, maxIters=5000, confidence=0.995)
    if homography is None or mask is None:
        return None
    inliers = int(mask.ravel().sum())
    ratio = inliers / float(len(good))
    if inliers < 15 or ratio < 0.30:
        return None
    determinant = abs(float(np.linalg.det(homography[:2, :2])))
    if not 0.25 <= determinant <= 4.0:
        return None
    return name, homography, inliers, ratio


def _scale_homography(homography, orig_small, original, comp_small, comparison):
    scale_ox = orig_small.shape[1] / original.shape[1]
    scale_oy = orig_small.shape[0] / original.shape[0]
    scale_cx = comp_small.shape[1] / comparison.shape[1]
    scale_cy = comp_small.shape[0] / comparison.shape[0]
    source = np.diag([scale_cx, scale_cy, 1.0])
    destination = np.diag([1.0 / scale_ox, 1.0 / scale_oy, 1.0])
    return destination @ homography @ source


def _ecc_affine(original_gray: np.ndarray, comparison_gray: np.ndarray):
    if original_gray.shape != comparison_gray.shape:
        return None
    original_f = cv2.GaussianBlur(original_gray, (5, 5), 0).astype(np.float32) / 255.0
    comparison_f = cv2.GaussianBlur(comparison_gray, (5, 5), 0).astype(np.float32) / 255.0
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
    try:
        confidence, warp = cv2.findTransformECC(
            original_f, comparison_f, warp, cv2.MOTION_AFFINE, criteria, None, 5
        )
    except cv2.error:
        return None
    if float(confidence) < 0.55:
        return None
    return float(confidence), warp


def _scale_affine(warp, orig_small, original, comparison):
    scale_o = orig_small.shape[1] / original.shape[1]
    scale_c = orig_small.shape[1] / comparison.shape[1]
    scaled = warp.astype(np.float64).copy()
    scaled[0, 0] *= scale_c / scale_o
    scaled[0, 1] *= scale_c / scale_o
    scaled[1, 0] *= scale_c / scale_o
    scaled[1, 1] *= scale_c / scale_o
    scaled[0, 2] /= scale_o
    scaled[1, 2] /= scale_o
    return scaled


def _phase_shift(original_gray: np.ndarray, comparison_gray: np.ndarray):
    if original_gray.shape != comparison_gray.shape:
        return None
    height, width = original_gray.shape
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    shift, response = cv2.phaseCorrelate(
        original_gray.astype(np.float32),
        comparison_gray.astype(np.float32),
        window,
    )
    if float(response) < 0.2:
        return None
    return float(response), (float(shift[0]), float(shift[1]))


def _scale_translation(shift, orig_small, original, comparison):
    scale_o = orig_small.shape[1] / original.shape[1]
    scale_c = orig_small.shape[1] / comparison.shape[1]
    dx, dy = shift
    return np.array(
        [[scale_c / scale_o, 0.0, dx / scale_o], [0.0, scale_c / scale_o, dy / scale_o]],
        dtype=np.float64,
    )


def _warp_perspective(comparison, homography, out_shape):
    height, width = out_shape[:2]
    aligned = cv2.warpPerspective(comparison, homography, (width, height), flags=cv2.INTER_LINEAR)
    valid = _warp_valid(comparison.shape, homography, width, height, perspective=True)
    return aligned, valid


def _warp_affine(comparison, warp, out_shape):
    height, width = out_shape[:2]
    aligned = cv2.warpAffine(comparison, warp, (width, height), flags=cv2.INTER_LINEAR)
    valid = _warp_valid(comparison.shape, warp, width, height, perspective=False)
    return aligned, valid


def _warp_valid(shape, transform, width, height, perspective: bool):
    white = np.full(shape[:2], 255, np.uint8)
    if perspective:
        valid = cv2.warpPerspective(white, transform, (width, height), flags=cv2.INTER_NEAREST)
    else:
        valid = cv2.warpAffine(white, transform, (width, height), flags=cv2.INTER_NEAREST)
    return cv2.erode(valid, np.ones((3, 3), np.uint8), iterations=1)


def _valid_fraction(valid: np.ndarray) -> float:
    return float(valid.mean()) / 255.0


def _in_place(original: np.ndarray, comparison: np.ndarray):
    if original.shape[:2] == comparison.shape[:2]:
        valid = cv2.erode(np.full(original.shape[:2], 255, np.uint8), np.ones((3, 3), np.uint8), iterations=1)
        return comparison.copy(), valid, Alignment("identity", True, 0, 1.0, 1.0, "Compared in place.", "in place")
    aligned, valid = _letterbox(comparison, original.shape[0], original.shape[1])
    return aligned, valid, Alignment("none", False, 0, 0.0, 0.0, "Compared in place. The frames are different sizes.")


def _letterbox(comparison: np.ndarray, out_height: int, out_width: int):
    height, width = comparison.shape[:2]
    scale = min(out_width / width, out_height / height)
    resized_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    resized = cv2.resize(comparison, resized_size, interpolation=cv2.INTER_AREA)
    canvas = np.zeros((out_height, out_width, 3), np.uint8)
    valid = np.zeros((out_height, out_width), np.uint8)
    x = (out_width - resized_size[0]) // 2
    y = (out_height - resized_size[1]) // 2
    canvas[y : y + resized_size[1], x : x + resized_size[0]] = resized
    valid[y : y + resized_size[1], x : x + resized_size[0]] = 255
    return canvas, valid


def _match_channel(source: np.ndarray, template: np.ndarray) -> np.ndarray:
    source_hist = np.bincount(source.ravel(), minlength=256).astype(np.float64)
    template_hist = np.bincount(template.ravel(), minlength=256).astype(np.float64)
    if source_hist.sum() == 0 or template_hist.sum() == 0:
        return source
    source_cdf = np.cumsum(source_hist)
    source_cdf /= source_cdf[-1]
    template_cdf = np.cumsum(template_hist)
    template_cdf /= template_cdf[-1]
    mapping = np.zeros(256, np.uint8)
    template_index = 0
    for value in range(256):
        while template_index < 255 and template_cdf[template_index] < source_cdf[value]:
            template_index += 1
        mapping[value] = template_index
    return mapping[source]


def _thresholds(sensitivity: int, ignore_lighting: bool) -> tuple[int, int]:
    amount = min(100, max(0, int(sensitivity))) / 100.0
    lightness = int(round(50 - amount * 40))
    if ignore_lighting:
        color = int(round(90 - amount * 30))
    else:
        color = int(round(50 - amount * 30))
    return lightness, color


def _blur_size(noise: int) -> int:
    amount = min(100, max(0, int(noise)))
    if amount < 34:
        return 3
    if amount < 67:
        return 5
    return 9


def _minimum_area(height: int, width: int, noise: int) -> int:
    amount = min(100, max(0, int(noise)))
    pixels = height * width
    if amount < 34:
        return max(16, int(0.00001 * pixels))
    if amount < 67:
        return max(64, int(0.00004 * pixels))
    return max(160, int(0.00012 * pixels))


def _difference_mask(original, aligned, valid, settings: Settings):
    original_lab = cv2.cvtColor(original, cv2.COLOR_RGB2LAB)
    aligned_lab = cv2.cvtColor(aligned, cv2.COLOR_RGB2LAB)
    if settings.ignore_lighting:
        aligned_lab[:, :, 0] = _match_channel(aligned_lab[:, :, 0], original_lab[:, :, 0])
    blur = _blur_size(settings.noise)
    lightness = cv2.GaussianBlur(cv2.absdiff(original_lab[:, :, 0], aligned_lab[:, :, 0]), (blur, blur), 0)
    channel_a = cv2.GaussianBlur(cv2.absdiff(original_lab[:, :, 1], aligned_lab[:, :, 1]), (blur, blur), 0)
    channel_b = cv2.GaussianBlur(cv2.absdiff(original_lab[:, :, 2], aligned_lab[:, :, 2]), (blur, blur), 0)
    limit_l, limit_c = _thresholds(settings.sensitivity, settings.ignore_lighting)
    mask = ((lightness > limit_l) | (channel_a > limit_c) | (channel_b > limit_c)).astype(np.uint8) * 255
    mask[valid < 128] = 0
    _apply_exclude(mask, settings.exclude)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    tolerance = min(3, max(0, int(settings.edge_tolerance)))
    if tolerance:
        halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tolerance * 2 + 1, tolerance * 2 + 1))
        mask = cv2.erode(mask, halo)
    return mask, lightness


def _apply_exclude(mask: np.ndarray, exclude) -> None:
    height, width = mask.shape[:2]
    for x, y, rect_w, rect_h in exclude:
        left = int(np.clip(x, 0.0, 1.0) * width)
        top = int(np.clip(y, 0.0, 1.0) * height)
        right = int(np.clip(x + rect_w, 0.0, 1.0) * width)
        bottom = int(np.clip(y + rect_h, 0.0, 1.0) * height)
        if right > left and bottom > top:
            mask[top:bottom, left:right] = 0


def _regions(mask: np.ndarray, lightness: np.ndarray, settings: Settings):
    height, width = mask.shape[:2]
    minimum = _minimum_area(height, width, settings.noise)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    grouped = cv2.dilate(mask, kernel, iterations=2)
    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found: list[Region] = []
    for contour in contours:
        x, y, rect_w, rect_h = cv2.boundingRect(contour)
        changed = mask[y : y + rect_h, x : x + rect_w]
        area = int(np.count_nonzero(changed))
        if area < minimum:
            continue
        sample = lightness[y : y + rect_h, x : x + rect_w][changed > 0]
        score = float(sample.mean()) / 255.0 if sample.size else 0.0
        found.append(Region(0, int(x), int(y), int(rect_w), int(rect_h), area, round(score, 4)))
    found.sort(key=lambda region: region.area, reverse=True)
    truncated = len(found) > MAX_REGIONS
    found = found[:MAX_REGIONS]
    for index, region in enumerate(found):
        region.id = index
    return found, truncated


def _summary_scores(original: np.ndarray, aligned: np.ndarray, mask: np.ndarray, valid: np.ndarray):
    usable = int(np.count_nonzero(valid >= 128)) or 1
    changed = float(np.count_nonzero((mask > 0) & (valid >= 128))) / usable
    gray_a = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gray_b = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gray_a = gray_a[valid >= 128]
    gray_b = gray_b[valid >= 128]
    if gray_a.size == 0:
        return round(changed, 4), 1.0
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_a = gray_a.mean()
    mu_b = gray_b.mean()
    var_a = gray_a.var()
    var_b = gray_b.var()
    cov = ((gray_a - mu_a) * (gray_b - mu_b)).mean()
    score = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return round(changed, 4), round(float(score), 4)


def _overlay(aligned: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = aligned.copy()
    red = np.zeros_like(overlay)
    red[:, :, 0] = 255
    changed = mask > 0
    blended = (overlay.astype(np.float32) * 0.65 + red.astype(np.float32) * 0.35).astype(np.uint8)
    overlay[changed] = blended[changed]
    return overlay


def _heatmap(lightness: np.ndarray, valid: np.ndarray) -> np.ndarray:
    source = lightness.copy()
    source[valid < 128] = 0
    colored = cv2.applyColorMap(source, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def _crops(overlay: np.ndarray, regions: list[Region]) -> dict[int, np.ndarray]:
    height, width = overlay.shape[:2]
    crops: dict[int, np.ndarray] = {}
    for region in regions:
        pad = 8
        left = max(0, region.x - pad)
        top = max(0, region.y - pad)
        right = min(width, region.x + region.width + pad)
        bottom = min(height, region.y + region.height + pad)
        crop = overlay[top:bottom, left:right]
        if crop.size == 0:
            continue
        crop_h, crop_w = crop.shape[:2]
        long_edge = max(crop_h, crop_w)
        if long_edge > 160:
            crop = _resize_long_edge(crop, 160)
        crops[region.id] = crop
    return crops
