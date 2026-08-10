"""Shared pure helpers for the MiniMax H3 Syntax nodes.

Deliberately imports only torch (torchaudio lazily) so unit tests run
without booting the ComfyUI app. Constants mirror
comfy_extras/nodes_minimax_h3.py (FPS=24, AUDIO_LATENT_FPS=40).
"""
import torch

FPS = 24
AUDIO_LATENT_FPS = 40
DEFAULT_AUDIO_SR = 32000


def fit_waveform(waveform, current_sr, target_sr, target_samples, fit="trim_pad"):
    """[B, C, L] -> [B, C, target_samples] at target_sr (trim / zero-pad the tail)."""
    if current_sr != target_sr:
        import torchaudio
        waveform = torchaudio.functional.resample(waveform, current_sr, target_sr)
    n = waveform.shape[-1]
    if n == target_samples:
        return waveform
    if fit == "error_on_mismatch":
        raise ValueError(
            f"reference audio is {n / target_sr:.3f}s but the latent expects "
            f"{target_samples / target_sr:.3f}s (use fit=trim_pad to auto-fit)")
    if n > target_samples:
        return waveform[..., :target_samples]
    return torch.nn.functional.pad(waveform, (0, target_samples - n))


def fit_audio_latent(z, audio_t):
    """[B, 32, 2, T] -> [B, 32, 2, audio_t] (trim / zero-pad the last axis)."""
    t = z.shape[-1]
    if t == audio_t:
        return z
    if t > audio_t:
        return z[..., :audio_t]
    return torch.nn.functional.pad(z, (0, audio_t - t))


def front_trim_to_grid(n_frames, max_frames=None):
    """Frames to KEEP from the END of a context batch: largest k <= n_frames
    (and <= max_frames) with k % 17 == 5 (the H3 frame grid). 0 if impossible.
    Trimming from the front keeps the frames nearest the cut."""
    n = n_frames if max_frames is None else min(n_frames, max_frames)
    while n >= 5 and n % 17 != 5:
        n -= 1
    return n if n >= 5 else 0


def build_carrier_blocks(keyframes, latent_h, latent_w):
    """Ref blocks of an unknown kind. PackedLayout's refs loop skips kinds it
    doesn't recognize (comfy/ldm/minimax/model.py:336-377), but
    model_base.MiniMaxH3.extra_conds still harvests each block's 'latent' into
    cond_video_latents (model_base.py:2098) — restoring the keyframe latents
    that the minimax_refs branch otherwise overwrites, in the exact order the
    layout consumes them (keyframe cond rows before ref rows). Dim fields are
    defensive defaults for third-party consumers that inspect ref blocks."""
    return [{"kind": "syntax_kf_carrier", "latent": kf["latent"],
             "latent_t": 1, "latent_h": latent_h, "latent_w": latent_w,
             "ref_audio_t": 0} for kf in keyframes]
