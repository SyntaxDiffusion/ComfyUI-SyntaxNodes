"""Prove the carrier trick against core's PackedLayout (no GPU, no server).
Run: & "G:\comfyui build\venv\Scripts\python.exe" tests\test_carrier_layout.py
"""
import os
import sys

_PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PACK)
sys.path.insert(0, r"G:\comfyui build\ComfyUI")

import torch
from comfy.ldm.minimax.model import PackedLayout

from minimax_h3_shared import build_carrier_blocks


def segments_kinds(layout):
    return [k for _, _, k in layout.segments]


def test_carriers_are_invisible_to_layout():
    kfs = [{"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 28, 48)}]
    carriers = build_carrier_blocks(kfs, latent_h=28, latent_w=48)
    ctx = {"kind": "video", "latent_t": 7, "latent_h": 28, "latent_w": 48,
           "ref_audio_t": 0, "latent": None, "audio_latent": None}

    base = PackedLayout(10, 7, 28, 48, 65, keyframes=kfs, frame_count=124)
    combo = PackedLayout(10, 7, 28, 48, 65, keyframes=kfs,
                         refs=carriers + [ctx], frame_count=124)
    assert segments_kinds(base) == ["text", "cond", "audio", "video"], segments_kinds(base)
    assert segments_kinds(combo) == ["text", "cond", "ref_img", "audio", "video"], segments_kinds(combo)

    segs = {k: (b - a) for a, b, k in combo.segments}
    frame_rows = (28 // 2) * (48 // 2)
    assert segs["cond"] == frame_rows
    assert segs["ref_img"] == 7 * frame_rows
    assert segs["audio"] == 65 * 2

    # consumption-order contract with model_base.py:2090-2098
    harvested = [r["latent"] for r in (carriers + [ctx]) if r.get("latent") is not None]
    assert harvested[0] is kfs[0]["latent"], "keyframe latent must be first (cond rows fill first)"


def test_carrier_with_audio_refs():
    kfs = [{"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 28, 48)}]
    carriers = build_carrier_blocks(kfs, 28, 48)
    va = {"kind": "video_audio", "latent_t": 7, "latent_h": 28, "latent_w": 48,
          "ref_audio_t": 37, "latent": None, "audio_latent": None}
    ra = {"kind": "audio", "ref_audio_t": 65, "audio_latent": None}
    layout = PackedLayout(10, 7, 28, 48, 65, keyframes=kfs,
                          refs=carriers + [va, ra], frame_count=124)
    kinds = segments_kinds(layout)
    assert kinds == ["text", "cond", "ref_audio", "ref_img", "ref_audio", "audio", "video"], kinds
    segs = [(b - a, k) for a, b, k in layout.segments]
    assert (37 * 2, "ref_audio") in segs and (65 * 2, "ref_audio") in segs


if __name__ == "__main__":
    test_carriers_are_invisible_to_layout()
    test_carrier_with_audio_refs()
    print("test_carrier_layout: ALL PASS")
