"""Camera-motion correction for the stabilized crop window (numpy only).

PTZ cameras land a few pixels off between two visits of a pose, so a static
object drifts inside a tube's fixed crop window and reads as motion. Each frame's
translation against the tube's first observed frame is estimated on the terrain
around the tube (the tube itself is masked out, so smoke drift is not aligned
away), and the fixed window follows the camera: ``crop_i = window + shift_i``,
with ``window`` the union of the boxes in reference coordinates.

Shared by the inference crop (``inference.tube_crop_boxes``) and the training
crop (``train.crop_patches.process_tube``) so both crop the same regions.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .stabilize import tube_window

__all__ = ["estimate_shift", "aligned_tube_windows"]

Box = tuple[float, float, float, float]  # normalized (cx, cy, w, h)

# Registration ROI: the tube window grown by ROI_FACTOR, at least ROI_MIN_PX
# (full-resolution pixels) per side so a tiny target still has terrain around it.
ROI_FACTOR = 4.0
ROI_MIN_PX = 384
# The masked target region: the window grown by MASK_FACTOR (covers the crop
# context and the camera displacement), with a cosine taper of MASK_TAPER_PX
# (registration pixels) so the mask edge adds no structure of its own.
MASK_FACTOR = 2.0
MASK_TAPER_PX = 8
# Rejected estimates (shift 0): a shift above MAX_SHIFT_FRAC of the image width
# (~38 px on 1280: PTZ misses of 1-2 deg reach this), a correlation peak below
# MIN_PEAK_RATIO times the strongest competing peak, or a textureless ROI.
MAX_SHIFT_FRAC = 0.03
MIN_PEAK_RATIO = 2.0
MIN_GRADIENT = 1.0  # mean gradient magnitude, gray levels per registration pixel
PEAK_EXCLUSION_PX = 3


def _gray_half(source) -> np.ndarray:
    """Grayscale at half resolution: JPEG DCT scaling makes the decode cheap."""
    with Image.open(source) as im:
        w, h = im.size
        im.draft("L", (w // 2, h // 2))
        g = np.asarray(im.convert("L"), dtype=np.float32)
    if g.shape[1] > (w + 1) // 2:  # not a JPEG: draft was a no-op
        g = g[: g.shape[0] // 2 * 2, : g.shape[1] // 2 * 2]
        g = g.reshape(g.shape[0] // 2, 2, g.shape[1] // 2, 2).mean(axis=(1, 3))
    return g


def _gradient(g: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(g)
    return np.hypot(gx, gy)


def _taper(n: int, lo: float, hi: float) -> np.ndarray:
    """1 inside [lo, hi], cosine ramp to 0 over MASK_TAPER_PX outside."""
    x = np.arange(n, dtype=np.float32)
    d = np.maximum(lo - x, x - hi).clip(min=0) / MASK_TAPER_PX
    return np.where(d < 1, 0.5 * (1 + np.cos(np.pi * d.clip(max=1))), 0).astype(
        np.float32
    )


def _roi(window: Box, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """ROI (x0, y0, x1, y1) in registration pixels, kept inside the image."""
    cx, cy, w, h = window
    rw = min(img_w, max(ROI_FACTOR * w * img_w, ROI_MIN_PX / 2))
    rh = min(img_h, max(ROI_FACTOR * h * img_h, ROI_MIN_PX / 2))
    x0 = int(round(min(max(cx * img_w - rw / 2, 0), img_w - rw)))
    y0 = int(round(min(max(cy * img_h - rh / 2, 0), img_h - rh)))
    return x0, y0, x0 + int(rw), y0 + int(rh)


def _weights(window: Box, roi: tuple[int, int, int, int], img_w, img_h):
    """Hanning apodization times the inverted, tapered target mask."""
    cx, cy, w, h = window
    x0, y0, x1, y1 = roi
    mx = _taper(
        x1 - x0,
        (cx - MASK_FACTOR * w / 2) * img_w - x0,
        (cx + MASK_FACTOR * w / 2) * img_w - x0,
    )
    my = _taper(
        y1 - y0,
        (cy - MASK_FACTOR * h / 2) * img_h - y0,
        (cy + MASK_FACTOR * h / 2) * img_h - y0,
    )
    hann = np.outer(np.hanning(y1 - y0), np.hanning(x1 - x0)).astype(np.float32)
    return hann * (1 - np.outer(my, mx))


def _subpixel(c_m: float, c_0: float, c_p: float) -> float:
    denom = c_m - 2 * c_0 + c_p
    return 0.0 if denom == 0 else 0.5 * (c_m - c_p) / denom


def estimate_shift(
    ref: np.ndarray, img: np.ndarray, max_shift: float
) -> tuple[float, float] | None:
    """Translation (dx, dy) of ``img`` content against ``ref``, or None if unreliable.

    Both are weighted gradient maps of the same ROI. Phase correlation with a
    parabolic sub-pixel peak; (dx, dy) > 0 means the content moved right/down.
    """
    fr, fi = np.fft.rfft2(ref), np.fft.rfft2(img)
    cross = fi * np.conj(fr)
    cross /= np.abs(cross) + 1e-12
    corr = np.fft.irfft2(cross, s=ref.shape)
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak = corr[py, px]
    rolled = np.roll(corr, (-py, -px), axis=(0, 1))
    e = PEAK_EXCLUSION_PX
    rolled[: e + 1, : e + 1] = rolled[: e + 1, -e:] = -np.inf
    rolled[-e:, : e + 1] = rolled[-e:, -e:] = -np.inf
    if peak < MIN_PEAK_RATIO * max(float(rolled.max()), 1e-12):
        return None
    h, w = corr.shape
    dy = py + _subpixel(corr[py - 1, px], peak, corr[(py + 1) % h, px])
    dx = px + _subpixel(corr[py, px - 1], peak, corr[py, (px + 1) % w])
    dy = dy - h if dy > h / 2 else dy
    dx = dx - w if dx > w / 2 else dx
    if max(abs(dx), abs(dy)) > max_shift:
        return None
    return float(dx), float(dy)


def aligned_tube_windows(
    boxes: list[tuple[Box | None, bool]], sources: list
) -> list[Box]:
    """Per-entry crop window of a tube, following the camera.

    ``boxes`` is one ``(box, is_gap)`` pair per entry (as ``tube_window`` takes)
    and ``sources`` the matching ``PIL.Image.open`` sources. Entries whose shift
    cannot be measured keep the reference position (shift 0).
    """
    observed = [i for i, (b, gap) in enumerate(boxes) if b is not None and not gap]
    available = [i for i, (b, _) in enumerate(boxes) if b is not None]
    ref_idx = (observed or available)[0]
    window = tube_window(boxes)

    # ponytail: a frame repeated by padding is decoded once per copy; dedupe if
    # short padded sequences ever matter on the device.
    grays = [_gray_half(src) for src in sources]
    img_h, img_w = grays[ref_idx].shape
    roi = _roi(window, img_w, img_h)
    weights = _weights(window, roi, img_w, img_h)
    x0, y0, x1, y1 = roi

    def weighted(g: np.ndarray) -> np.ndarray | None:
        if g.shape != (img_h, img_w):
            return None
        grad = _gradient(g)[y0:y1, x0:x1]
        if float((grad * weights).sum() / weights.sum()) < MIN_GRADIENT:
            return None
        return grad * weights

    ref = weighted(grays[ref_idx])
    shifts: list[tuple[float, float]] = []
    for i in range(len(boxes)):
        s = None
        if ref is not None and i != ref_idx:
            img = weighted(grays[i])
            if img is not None:
                s = estimate_shift(ref, img, MAX_SHIFT_FRAC * img_w)
        dx, dy = s or (0.0, 0.0)
        shifts.append((dx / img_w, dy / img_h))

    ref_boxes = [
        (None if b is None else (b[0] - dx, b[1] - dy, b[2], b[3]), gap)
        for (b, gap), (dx, dy) in zip(boxes, shifts, strict=True)
    ]
    cx, cy, w, h = tube_window(ref_boxes)
    return [(cx + dx, cy + dy, w, h) for dx, dy in shifts]
