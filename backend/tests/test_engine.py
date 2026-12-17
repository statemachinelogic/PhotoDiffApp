import io

import numpy as np
from PIL import Image

from photodiff.engine import ImageRejected, Settings, compare, decode_image


def png(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def texture(height: int, width: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    base = 100 + 35 * np.sin(xx / 11.0) + 25 * np.sin(yy / 8.0) + rng.normal(0, 6, (height, width))
    base = np.clip(base, 40, 170)
    image = np.zeros((height, width, 3), np.uint8)
    image[:, :, 0] = base
    image[:, :, 1] = np.clip(base * 0.85 + 15, 0, 255)
    image[:, :, 2] = np.clip(110 + 20 * np.cos(xx / 18.0), 0, 255)
    for index in range(18):
        block = int(rng.integers(6, 14))
        x = int(rng.integers(0, max(1, width - block)))
        y = int(rng.integers(0, max(1, height - block)))
        image[y : y + block, x : x + block] = int(rng.integers(15, 210))
    return image


def area_of(result) -> int:
    return sum(region.area for region in result.regions)


def overlaps(region, x, y, width, height) -> bool:
    return not (
        region.x + region.width < x
        or x + width < region.x
        or region.y + region.height < y
        or y + height < region.y
    )


def test_identical_bytes_have_no_differences():
    image = texture(180, 180, seed=1)
    data = png(image)
    result = compare(data, data, Settings())
    assert result.alignment.method == "identical"
    assert result.regions == []


def test_added_rectangle_is_found():
    original = texture(220, 220, seed=2)
    comparison = original.copy()
    comparison[70:130, 80:150] = (10, 10, 10)
    result = compare(png(original), png(comparison), Settings(sensitivity=70))
    assert result.alignment.applied
    assert result.regions
    largest = max(result.regions, key=lambda region: region.area)
    assert overlaps(largest, 80, 70, 70, 60)
    assert len(result.regions) <= 8


def test_translation_aligns_and_stays_quiet():
    big = texture(300, 280, seed=3)
    original = big[20:240, 20:240]
    comparison = big[40:260, 20:240]
    result = compare(png(original), png(comparison), Settings())
    assert result.alignment.applied
    assert result.alignment.method in {"akaze", "sift", "ecc", "phase"}
    assert area_of(result) < 0.12 * original.shape[0] * original.shape[1]


def test_brightness_shift_follows_the_lighting_toggle():
    original = texture(200, 200, seed=4)
    comparison = np.clip(original.astype(np.int16) + 35, 0, 255).astype(np.uint8)
    ignored = compare(png(original), png(comparison), Settings(ignore_lighting=True, sensitivity=40))
    kept = compare(png(original), png(comparison), Settings(ignore_lighting=False, sensitivity=40))
    assert area_of(ignored) < 0.08 * original.size / 3
    assert area_of(kept) > area_of(ignored)
    assert area_of(kept) > 0.25 * original.shape[0] * original.shape[1]


def test_unalignable_pair_is_a_structured_result():
    yy, xx = np.mgrid[0:200, 0:200]
    original = np.zeros((200, 200, 3), np.uint8)
    original[:, :, 1] = np.clip(40 + yy * 0.5, 0, 255)
    original[:, :, 2] = 90
    comparison = np.zeros((90, 150, 3), np.uint8)
    comparison[:, :, 0] = np.clip(20 + xx[:90, :150] * 0.4, 0, 255)
    comparison[:, :, 1] = 70
    result = compare(png(original), png(comparison), Settings(allow_unaligned=False))
    assert result.alignment.applied is False
    assert result.alignment.method == "none"
    assert result.regions == []
    assert result.alignment.message


def test_allow_unaligned_still_compares():
    original = texture(160, 160, seed=5)
    comparison = texture(90, 140, seed=9)
    result = compare(png(original), png(comparison), Settings(allow_unaligned=True, sensitivity=80))
    assert result.alignment.applied is False
    assert result.regions


def test_exclude_rectangle_suppresses_that_change():
    original = texture(200, 200, seed=6)
    comparison = original.copy()
    comparison[60:120, 70:140] = (5, 5, 5)
    excluded = compare(
        png(original),
        png(comparison),
        Settings(sensitivity=80, exclude=[(70 / 200, 60 / 200, 70 / 200, 60 / 200)]),
    )
    plain = compare(png(original), png(comparison), Settings(sensitivity=80))
    assert area_of(plain) > area_of(excluded)
    assert area_of(excluded) < 500


def test_higher_sensitivity_finds_a_faint_change():
    original = texture(180, 180, seed=7)
    comparison = original.copy()
    comparison[50:110, 50:110] = np.clip(comparison[50:110, 50:110].astype(np.int16) + 22, 0, 255)
    low = compare(png(original), png(comparison), Settings(sensitivity=0, ignore_lighting=False))
    high = compare(png(original), png(comparison), Settings(sensitivity=100, ignore_lighting=False))
    assert area_of(high) >= area_of(low)
    assert area_of(high) > 0


def test_exif_orientation_is_applied():
    image = Image.new("RGB", (40, 80), (0, 0, 180))
    pixels = image.load()
    for y in range(80):
        for x in range(10):
            pixels[x, y] = (220, 20, 20)
    exif = Image.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif, quality=95)
    decoded = decode_image(buffer.getvalue(), Settings())
    assert decoded.shape[0] == 40
    assert decoded.shape[1] == 80
    assert decoded[:8, :, 0].mean() > 120


def test_in_place_skips_a_warp():
    big = texture(240, 220, seed=12)
    original = big[10:190, 10:190]
    comparison = big[30:210, 10:190]
    result = compare(png(original), png(comparison), Settings(alignment_mode="in_place"))
    assert result.alignment.method == "identity"
    assert result.alignment.message == "Compared in place."
    assert area_of(result) > 0.15 * original.shape[0] * original.shape[1]


def test_noise_suppresses_jpeg_grit_and_keeps_a_real_change():
    original = texture(180, 180, seed=11)
    encoded = io.BytesIO()
    Image.fromarray(original).save(encoded, format="JPEG", quality=40)
    recompressed = np.asarray(Image.open(io.BytesIO(encoded.getvalue())).convert("RGB"))
    fine = compare(png(original), png(recompressed), Settings(noise=0, sensitivity=100, ignore_lighting=False))
    quiet = compare(png(original), png(recompressed), Settings(noise=100, sensitivity=100, ignore_lighting=False))
    assert area_of(quiet) < area_of(fine)
    edited = recompressed.copy()
    edited[40:110, 50:130] = (8, 8, 8)
    found = compare(png(original), png(edited), Settings(noise=50, sensitivity=80))
    assert found.regions
    largest = max(found.regions, key=lambda region: region.area)
    assert overlaps(largest, 50, 40, 80, 70)


def test_rejects_a_non_image_and_an_oversized_file():
    try:
        decode_image(b"not an image", Settings())
        raise AssertionError("expected rejection")
    except ImageRejected:
        pass
    try:
        decode_image(b"x" * 64, Settings(max_bytes=16))
        raise AssertionError("expected rejection")
    except ImageRejected:
        pass
