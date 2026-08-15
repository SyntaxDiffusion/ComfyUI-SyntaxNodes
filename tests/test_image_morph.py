"""Unit tests for the image-morph pure helpers. Plain asserts, torch only.
Run: & "G:\comfyui build\venv\Scripts\python.exe" tests\test_image_morph.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from minimax_h3_shared import (slerp, morph_schedule, morph_interior_keyframes,
                               morph_copresence_keyframes)


def test_slerp_endpoints():
    a = torch.randn(1, 16, 2, 30, 54)
    b = torch.randn(1, 16, 2, 30, 54)
    assert torch.allclose(slerp(0.0, a, b), a, atol=1e-5)   # alpha 0 -> a
    assert torch.allclose(slerp(1.0, a, b), b, atol=1e-5)   # alpha 1 -> b
    mid = slerp(0.5, a, b)
    assert mid.shape == a.shape
    assert not torch.allclose(mid, a) and not torch.allclose(mid, b)


def test_morph_schedule():
    s = morph_schedule(3, 22, "linear")
    pos = [p for p, _ in s]
    al = [a for _, a in s]
    assert len(s) == 3
    assert all(0 < p < 21 for p in pos)     # strictly interior
    assert pos == sorted(set(pos))          # distinct, ascending
    assert al == sorted(al)                 # alpha monotonic
    se = morph_schedule(3, 22, "ease")
    assert all(0.0 < a < 1.0 for _, a in se)
    assert morph_schedule(0, 22, "ease") == []   # no waypoints
    assert morph_schedule(3, 2, "ease") == []    # clip too short


def test_morph_interior_keyframes():
    a = torch.randn(1, 16, 2, 30, 54)
    b = torch.randn(1, 16, 2, 30, 54)
    kfs = morph_interior_keyframes(a, b, 22, 3, "ease", "syntax_motion_index")
    assert len(kfs) == 3
    for kf in kfs:
        assert "image" not in kf                       # latent-only (not a <Picture>)
        assert kf["resolved_frame_index"] == 0
        assert "syntax_motion_index" in kf
        assert kf["latent"].shape == a.shape
    positions = [kf["syntax_motion_index"] for kf in kfs]
    assert positions == sorted(set(positions))


def test_morph_copresence_keyframes():
    a = torch.randn(1, 16, 2, 30, 54)
    b = torch.randn(1, 16, 2, 30, 54)
    kfs = morph_copresence_keyframes(a, b, 22, 6, 0.5, "syntax_motion_index")

    from collections import defaultdict
    by_pos = defaultdict(list)
    for kf in kfs:
        assert "image" not in kf                       # latent-only (not a <Picture>)
        assert kf["resolved_frame_index"] == 0
        assert "syntax_motion_index" in kf
        # CLEAN latents only - never a blend/slerp
        assert torch.equal(kf["latent"], a) or torch.equal(kf["latent"], b)
        by_pos[kf["syntax_motion_index"]].append(kf["latent"])

    positions = sorted(by_pos)

    def has(lat, lats):
        return any(torch.equal(lat, x) for x in lats)

    # a central position carries BOTH a and b (co-presence, same frame)
    assert any(has(a, by_pos[p]) and has(b, by_pos[p]) for p in positions)
    # earliest anchor is A-only, latest is B-only (the transition direction)
    assert all(torch.equal(x, a) for x in by_pos[positions[0]])
    assert all(torch.equal(x, b) for x in by_pos[positions[-1]])

    # overlap 0 -> no position carries both (hard handoff); 1 -> every anchor both
    none_both = morph_copresence_keyframes(a, b, 22, 6, 0.0, "syntax_motion_index")
    bp = defaultdict(list)
    for kf in none_both:
        bp[kf["syntax_motion_index"]].append(kf["latent"])
    assert not any(has(a, bp[p]) and has(b, bp[p]) for p in bp)
    assert morph_copresence_keyframes(a, b, 22, 0, 0.5, "syntax_motion_index") == []


if __name__ == "__main__":
    test_slerp_endpoints()
    test_morph_schedule()
    test_morph_interior_keyframes()
    test_morph_copresence_keyframes()
    print("test_image_morph: ALL PASS")
