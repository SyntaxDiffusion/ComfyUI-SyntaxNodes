"""Motion-context patch tests against core's real PackedLayout (no GPU).
Run: & "G:\comfyui build\venv\Scripts\python.exe" tests\test_motion_patch.py
"""
import os
import sys

_PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PACK)
sys.path.insert(0, r"G:\comfyui build\ComfyUI")

import torch
import comfy.ldm.minimax.model as mm

from minimax_h3_shared import FRAME_PER_TOKEN, FRAME_RESCALE, pixel_tail_offsets, video_latent_t
from minimax_h3_motion_patch import MC_KEY, MC_AUDIO_KEY, ensure_patched


def test_shared_constants_mirror_core():
    assert tuple(mm.FRAME_PER_TOKEN) == FRAME_PER_TOKEN
    assert abs(mm.FRAME_RESCALE - FRAME_RESCALE) < 1e-12


def test_pixel_tail_offsets():
    assert pixel_tail_offsets(2) == [0, 1]                       # 5-frame context
    assert pixel_tail_offsets(7) == [0, 1, 5, 9, 13, 17, 18]     # 22-frame context
    assert sum(FRAME_PER_TOKEN[j % 5] for j in range(7)) == 22
    assert video_latent_t(22) == 7 and video_latent_t(56) == 17


def test_patch_installs_and_selftests():
    ensure_patched()   # runs its own no-op-identity + pin + audio-shift self-test
    ensure_patched()   # idempotent


def test_full_pinned_layout():
    ensure_patched()
    text_len, lt, lh, lw, at, fc = 12, 22, 30, 54, 122, 73
    k_lat = video_latent_t(22)
    pins = [{"resolved_frame_index": 0, MC_KEY: off, "latent": None}
            for off in pixel_tail_offsets(k_lat)]
    layout = mm.PackedLayout(text_len, lt, lh, lw, at, keyframes=pins, frame_count=fc)

    cond_segs = [(a, b) for a, b, k in layout.segments if k == "cond"]
    assert len(cond_segs) == k_lat
    # pinned cond rows sit exactly on the target video grid's first k_lat frame times
    video_seg = [(a, b) for a, b, k in layout.segments if k == "video"][0]
    target_video_t0 = float(layout.position_ids[video_seg[0], 0])
    grid = mm._video_t_grid(lt, target_video_t0)
    for j, (a, b) in enumerate(cond_segs):
        got = float(layout.position_ids[a, 0])
        assert abs(got - float(grid[j])) < 1e-9, f"pin {j}: {got} vs grid {float(grid[j])}"

    # audio pin: 44 latent frames ending at pixel 22 on the unified clock
    ar = [{"kind": "audio", "ref_audio_t": 44, "audio_latent": None, MC_AUDIO_KEY: 22}]
    layout2 = mm.PackedLayout(text_len, lt, lh, lw, at, keyframes=pins, refs=ar, frame_count=fc)
    ra = [(a, b) for a, b, k in layout2.segments if k == "ref_audio"][0]
    tgt = [(a, b) for a, b, k in layout2.segments if k == "audio"][0]
    origin = float(layout2.position_ids[tgt[0], 0])
    end = float(layout2.position_ids[ra[0], 0]) + 44
    assert abs(end - (origin + FRAME_RESCALE * 22)) < 1e-9
    # 40 units/s clock: pinned audio END == pinned video region end
    assert abs((FRAME_RESCALE * 22) - (22 / 24 * 40)) < 1e-9

    # 'before' mode: negative pins sit just before frame 0 on the same clock
    neg = [{"resolved_frame_index": 0, MC_KEY: off - 22, "latent": None}
           for off in pixel_tail_offsets(k_lat)]
    layout3 = mm.PackedLayout(text_len, lt, lh, lw, at, keyframes=neg, frame_count=fc)
    cond3 = [(a, b) for a, b, k in layout3.segments if k == "cond"]
    first_t = float(layout3.position_ids[cond3[0][0], 0])
    assert abs(first_t - (text_len + FRAME_RESCALE * -22)) < 1e-9
    # last pin covers pixels -4..-1: strictly before the target's frame-0 time
    last_t = float(layout3.position_ids[cond3[-1][0], 0])
    assert last_t < float(text_len)


if __name__ == "__main__":
    test_shared_constants_mirror_core()
    test_pixel_tail_offsets()
    test_patch_installs_and_selftests()
    test_full_pinned_layout()
    print("test_motion_patch: ALL PASS")
