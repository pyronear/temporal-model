"""Camera-motion correction of the stabilized window (``core.align``)."""

import numpy as np
import pytest
from PIL import Image

from temporal_model.core.align import aligned_tube_windows
from temporal_model.core.inference import tube_crop_boxes, tube_crop_windows
from temporal_model.core.protocol import Frame
from temporal_model.core.types import Detection, Tube, TubeEntry

W, H = 1280, 720


def _terrain(seed: int = 0) -> np.ndarray:
    """Textured gray terrain, larger than the frame so it can be shifted."""
    rng = np.random.default_rng(seed)
    small = (rng.random((H // 8 + 16, W // 8 + 16)) * 255).astype(np.uint8)
    big = Image.fromarray(small).resize((W + 128, H + 128), Image.BICUBIC)
    return np.asarray(big)


def _frames(tmp_path, shifts, terrain=None, blob=None):
    """One JPEG per (dx, dy): the camera view of ``terrain`` moved by that shift.

    ``blob(i, img)`` may draw on frame ``i`` after the shift (moving smoke).
    """
    terrain = _terrain() if terrain is None else terrain
    paths = []
    for i, (dx, dy) in enumerate(shifts):
        img = terrain[64 - dy : 64 - dy + H, 64 - dx : 64 - dx + W].copy()
        if blob is not None:
            blob(i, img)
        p = tmp_path / f"f{i}.jpg"
        Image.fromarray(img).convert("RGB").save(p, quality=90)
        paths.append(p)
    return paths


def _box(cx_px, cy_px, size=12):
    return (cx_px / W, cy_px / H, size / W, size / H)


def test_window_follows_the_camera(tmp_path):
    shifts = [(0, 0), (6, -4), (-5, 3), (11, 9), (-2, -10)]
    paths = _frames(tmp_path, shifts)
    # A static object: its box moves with the camera.
    boxes = [(_box(900 + dx, 500 + dy), False) for dx, dy in shifts]
    windows = aligned_tube_windows(boxes, paths)
    for (dx, dy), win in zip(shifts, windows, strict=True):
        assert (win[0] - windows[0][0]) * W == pytest.approx(dx, abs=0.5)
        assert (win[1] - windows[0][1]) * H == pytest.approx(dy, abs=0.5)
    # Every window is the same box once the camera shift is removed.
    for (b, _), win in zip(boxes, windows, strict=True):
        assert win[2] == pytest.approx(b[2], abs=0.5 / W)
        assert win[3] == pytest.approx(b[3], abs=0.5 / H)
        assert win[0] == pytest.approx(b[0], abs=0.6 / W)


def test_smoke_moving_on_a_still_camera_is_not_aligned_away(tmp_path):
    def smoke(i, img):  # a bright plume drifting 6 px right per frame
        x = 900 + 6 * i
        img[480:520, x - 15 : x + 15] = 255

    shifts = [(0, 0)] * 5
    paths = _frames(tmp_path, shifts, blob=smoke)
    boxes = [(_box(900 + 6 * i, 500, size=40), False) for i in range(5)]
    windows = aligned_tube_windows(boxes, paths)
    for win in windows:
        assert win[:2] == pytest.approx(windows[0][:2], abs=0.5 / W)


def test_textureless_view_keeps_the_fixed_window(tmp_path):
    flat = np.full((H + 128, W + 128), 128, dtype=np.uint8)
    paths = _frames(tmp_path, [(0, 0), (5, 5), (-5, 2)], terrain=flat)
    boxes = [(_box(640, 360), False)] * 3
    windows = aligned_tube_windows(boxes, paths)
    assert windows == [windows[0]] * 3


def test_shift_beyond_the_limit_is_rejected(tmp_path):
    # 60 px > 3% of 1280: treated as an unreliable estimate, window not moved.
    paths = _frames(tmp_path, [(0, 0), (60, 0)])
    boxes = [(_box(640, 360), False), (_box(700, 360), False)]
    windows = aligned_tube_windows(boxes, paths)
    assert windows[1][:2] == pytest.approx(windows[0][:2])


def test_gap_entries_follow_the_camera_but_do_not_widen_the_window(tmp_path):
    shifts = [(0, 0), (8, 0), (0, 0)]
    paths = _frames(tmp_path, shifts)
    boxes = [
        (_box(640, 360), False),
        (_box(1100, 100, size=80), True),  # interpolated, far away
        (_box(640, 360), False),
    ]
    windows = aligned_tube_windows(boxes, paths)
    assert windows[0][2:] == pytest.approx(boxes[0][0][2:])
    assert (windows[1][0] - windows[0][0]) * W == pytest.approx(8, abs=0.5)


def test_precomputed_windows_give_the_same_crops(tmp_path):
    # The pipeline computes each tube's windows once and reuses them for the crop
    # and for the details; both must match a crop that recomputes them.
    shifts = [(0, 0), (6, -4), (-5, 3)]
    paths = _frames(tmp_path, shifts)
    tube = Tube(
        tube_id=0,
        entries=[
            TubeEntry(
                frame_idx=i,
                detection=Detection(0, *_box(900 + dx, 500 + dy), confidence=0.9),
                is_gap=False,
            )
            for i, (dx, dy) in enumerate(shifts)
        ],
        start_frame=0,
        end_frame=2,
    )
    frames = [Frame(frame_id=f"f{i}", image_path=p) for i, p in enumerate(paths)]
    windows = tube_crop_windows(tube, frames, align=True)
    assert windows is not None and windows[1] != windows[0]
    kw = dict(context_factor=1.5, max_frames=5, align=True)
    assert tube_crop_boxes(tube, frames, windows=windows, **kw) == tube_crop_boxes(
        tube, frames, **kw
    )
