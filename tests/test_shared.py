"""Unit tests for minimax_h3_shared. Plain asserts, no pytest.
Run: & "G:\comfyui build\venv\Scripts\python.exe" tests\test_shared.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from minimax_h3_shared import (
    fit_waveform, fit_audio_latent, front_trim_to_grid, build_carrier_blocks,
    parse_positions,
)


def test_fit_waveform():
    w = torch.randn(1, 2, 64000)  # 2s @ 32k
    out = fit_waveform(w, 32000, 32000, 64000)
    assert out.shape == (1, 2, 64000) and torch.equal(out, w)
    out = fit_waveform(w, 32000, 32000, 52000)
    assert out.shape == (1, 2, 52000) and torch.equal(out, w[..., :52000])
    out = fit_waveform(w, 32000, 32000, 70000)
    assert out.shape == (1, 2, 70000)
    assert torch.equal(out[..., :64000], w) and out[..., 64000:].abs().sum() == 0
    out = fit_waveform(torch.randn(1, 2, 44100), 44100, 32000, 32000)
    assert out.shape == (1, 2, 32000)
    try:
        fit_waveform(w, 32000, 32000, 52000, fit="error_on_mismatch")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_fit_audio_latent():
    z = torch.randn(1, 32, 2, 80)
    assert torch.equal(fit_audio_latent(z, 80), z)
    assert fit_audio_latent(z, 65).shape == (1, 32, 2, 65)
    padded = fit_audio_latent(z, 90)
    assert padded.shape == (1, 32, 2, 90) and padded[..., 80:].abs().sum() == 0


def test_front_trim_to_grid():
    assert front_trim_to_grid(22) == 22      # the sweet spot: untouched
    assert front_trim_to_grid(39) == 39
    assert front_trim_to_grid(30) == 22      # largest valid <= n
    assert front_trim_to_grid(5) == 5
    assert front_trim_to_grid(4) == 0        # too short
    assert front_trim_to_grid(100, max_frames=39) == 39
    assert front_trim_to_grid(100, max_frames=22) == 22


def test_build_carrier_blocks():
    kfs = [{"resolved_frame_index": 0, "latent": torch.randn(1, 24, 1, 28, 48)}]
    blocks = build_carrier_blocks(kfs, latent_h=28, latent_w=48)
    assert len(blocks) == 1
    b = blocks[0]
    assert b["kind"] == "syntax_kf_carrier"
    assert b["latent"] is kfs[0]["latent"]
    assert b["latent_t"] == 1 and b["latent_h"] == 28 and b["latent_w"] == 48
    assert b["ref_audio_t"] == 0


def test_parse_positions():
    assert parse_positions("44, 87, end", 124) == [44, 87, 123]
    assert parse_positions("", 124) == []
    assert parse_positions("0", 124) == [0]
    try:
        parse_positions("124", 124)
        raise AssertionError("expected ValueError for out-of-range")
    except ValueError:
        pass


if __name__ == "__main__":
    test_fit_waveform()
    test_fit_audio_latent()
    test_front_trim_to_grid()
    test_build_carrier_blocks()
    test_parse_positions()
    print("test_shared: ALL PASS")
