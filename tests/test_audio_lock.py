"""Unit test for SyntaxMiniMaxH3AudioLock with a stub audio VAE.
Needs the ComfyUI root on sys.path for comfy.nested_tensor (torch-only import).
Run: & "G:\comfyui build\venv\Scripts\python.exe" tests\test_audio_lock.py
"""
import os
import sys

_PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PACK)
sys.path.insert(0, r"G:\comfyui build\ComfyUI")

import torch
import comfy.nested_tensor

from minimax_h3_audio_lock import SyntaxMiniMaxH3AudioLock


class StubAudioVAE:
    audio_sample_rate = 32000

    def encode(self, x):  # x: [1, L, C] (movedim'd waveform)
        t = int(round(x.shape[1] / 32000 * 40))
        g = torch.Generator().manual_seed(0)
        return torch.randn(1, 32, 2, t, generator=g)


def _av_latent(audio_t=80):
    video = torch.zeros(1, 24, 7, 28, 48)
    audio = torch.zeros(1, 32, 2, audio_t)
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}


def test_lock_full():
    node = SyntaxMiniMaxH3AudioLock()
    audio = {"waveform": torch.randn(1, 2, 3 * 44100), "sample_rate": 44100}  # 3s stereo
    out_latent, fitted = node.lock(_av_latent(80), audio, StubAudioVAE(), lock_strength=1.0)

    video, z = out_latent["samples"].unbind()
    assert video.shape == (1, 24, 7, 28, 48) and video.abs().sum() == 0  # video untouched
    assert z.shape == (1, 32, 2, 80)                                     # audio replaced, fitted

    mask = out_latent["noise_mask"]
    assert getattr(mask, "is_nested", False)
    vm, am = mask.unbind()
    assert vm.shape == video.shape and torch.all(vm == 1.0)   # video: denoise
    assert am.shape == z.shape and torch.all(am == 0.0)       # audio: frozen

    assert fitted["sample_rate"] == 32000
    assert fitted["waveform"].shape[-1] == 64000              # 80/40 = 2.0s at 32k


def test_partial_lock_and_errors():
    node = SyntaxMiniMaxH3AudioLock()
    audio = {"waveform": torch.randn(1, 2, 64000), "sample_rate": 32000}
    out_latent, _ = node.lock(_av_latent(80), audio, StubAudioVAE(), lock_strength=0.7)
    _, am = out_latent["noise_mask"].unbind()
    assert torch.allclose(am, torch.full_like(am, 0.3), atol=1e-6)

    try:
        node.lock({"samples": torch.zeros(1, 24, 7, 28, 48)}, audio, StubAudioVAE())
        raise AssertionError("expected ValueError for non-nested latent")
    except ValueError as e:
        assert "AV latent" in str(e)

    short = {"waveform": torch.randn(1, 2, 16000), "sample_rate": 32000}  # 0.5s vs 2.0s
    try:
        node.lock(_av_latent(80), short, StubAudioVAE(), fit="error_on_mismatch")
        raise AssertionError("expected ValueError for duration mismatch")
    except ValueError:
        pass


if __name__ == "__main__":
    test_lock_full()
    test_partial_lock_and_errors()
    print("test_audio_lock: ALL PASS")
