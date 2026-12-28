"""Shared pure helpers for the MiniMax H3 Syntax nodes.

Deliberately imports only torch (torchaudio lazily) so unit tests run
without booting the ComfyUI app. Constants mirror
comfy_extras/nodes_minimax_h3.py (FPS=24, AUDIO_LATENT_FPS=40).
"""
import torch

FPS = 24
AUDIO_LATENT_FPS = 40
DEFAULT_AUDIO_SR = 32000

# Mirrors comfy/ldm/minimax/model.py:29-30 — the temporal coordinate system.
# One video latent frame covers FRAME_PER_TOKEN[k % 5] pixel frames; each pixel
# frame is FRAME_RESCALE time units, so 24 fps * 5/3 = 40 units/s == the audio
# latent rate (one unit per 40 Hz audio frame). Video and audio share one clock.
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0


def align_frame_count(n):
    """Snap a frame count up to the H3 17k+5 grid (mirrors nodes_minimax_h3.py:33)."""
    while n % 17 != 5:
        n += 1
    return n


def video_latent_t(frame_count):
    """Pixel frames -> video latent frames (mirrors nodes_minimax_h3.py:39)."""
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def pixel_tail_offsets(k_lat):
    """Pixel-frame offset of each latent frame in a grid-aligned tail slice.

    A tail of k_lat latent frames from a 17k+5-grid clip always starts on a
    FRAME_PER_TOKEN pattern boundary (clip latent length is 5m+2 and valid
    context latent lengths are 5j+2, so the slice start 5(m-j) is 0 mod 5).
    Returns the exclusive cumsum of spans, e.g. k_lat=7 -> [0,1,5,9,13,17,18].
    """
    offsets, acc = [], 0
    for j in range(k_lat):
        offsets.append(acc)
        acc += FRAME_PER_TOKEN[j % 5]
    return offsets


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


def parse_positions(s, frame_count):
    """'44, 87, end' -> [44, 87, frame_count-1]; validates range."""
    out = []
    for tok in (s or "").split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        p = frame_count - 1 if tok == "end" else int(tok)
        if not 0 <= p < frame_count:
            raise ValueError(f"inject position {p} outside 0..{frame_count - 1}")
        out.append(p)
    return out


def slerp(alpha, low, high):
    """Spherical interpolation of two tensors (flattened), recombining the
    original magnitudes so alpha 0 -> low and 1 -> high exactly. Falls back to
    linear interpolation when the endpoints are near-colinear."""
    shape = low.shape
    lo = low.reshape(-1).float()
    hi = high.reshape(-1).float()
    lo_n = lo / (torch.norm(lo) + 1e-7)
    hi_n = hi / (torch.norm(hi) + 1e-7)
    dot = torch.clamp(torch.dot(lo_n, hi_n), -1.0, 1.0)
    if torch.abs(dot) > 0.9995:
        out = (1.0 - alpha) * lo + alpha * hi
        return out.reshape(shape).to(low.dtype)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    s0 = torch.sin((1.0 - alpha) * theta) / sin_theta
    s1 = torch.sin(alpha * theta) / sin_theta
    out = s0 * lo + s1 * hi
    return out.reshape(shape).to(low.dtype)


def morph_schedule(waypoints, frame_count, curve="ease"):
    """Interior morph anchors between frame 0 and frame_count-1. Returns
    [(pixel_pos, alpha), ...]: positions evenly spaced (linear in t) so the
    anchors sit at even frames; alpha follows `curve` ('linear' or 'ease' =
    smoothstep) so the BLEND eases while placement stays even. Positions are
    strictly interior, de-duplicated, alpha monotonic increasing."""
    if waypoints <= 0 or frame_count < 3:
        return []
    out, seen = [], set()
    for i in range(1, waypoints + 1):
        t = i / (waypoints + 1)
        pos = int(round(t * (frame_count - 1)))
        alpha = t * t * (3.0 - 2.0 * t) if curve == "ease" else t
        if pos <= 0 or pos >= frame_count - 1 or pos in seen:
            continue
        seen.add(pos)
        out.append((pos, alpha))
    return out


def morph_interior_keyframes(lat_a, lat_b, frame_count, waypoints, curve, mc_key):
    """Latent-only keyframes for the interior of a morph: each is a slerp of the
    two endpoint latents pinned at an interior pixel-frame via `mc_key`. No
    'image' key -> contributes its latent through the keyframe/carrier path
    without being tokenized as a <Picture> reference."""
    return [{"resolved_frame_index": 0, mc_key: pos,
             "latent": slerp(alpha, lat_a, lat_b)}
            for pos, alpha in morph_schedule(waypoints, frame_count, curve)]


def morph_copresence_keyframes(lat_a, lat_b, frame_count, anchors, overlap, mc_key):
    """Dual-anchor co-presence keyframes for a two-image transition. Instead of
    blending A and B into one muddy anchor (a dissolve), pin the two CLEAN
    latents as SEPARATE keyframes across the clip so that, in a central overlap
    band, the SAME output frames are conditioned by BOTH. Separate token rows at
    the same RoPE t coexist -- H3 does not average them (model.py:314-331) -- so
    the video model renders both elements and hands off over time: A -> both -> B.

    Latent-only (no 'image'): pinned via `mc_key`, not tokenized as a <Picture>.

    anchors: interior anchor positions sampled evenly in (0, frame_count-1).
    overlap: central fraction of the clip where BOTH latents are pinned (0..1).
    """
    if anchors <= 0 or frame_count < 3:
        return []
    span = max(0.0, min(1.0, overlap))
    lo, hi = 0.5 - span / 2.0, 0.5 + span / 2.0
    kfs, seen = [], set()
    for i in range(1, anchors + 1):
        t = i / (anchors + 1)
        pos = int(round(t * (frame_count - 1)))
        if pos <= 0 or pos >= frame_count - 1 or pos in seen:
            continue
        seen.add(pos)
        latents = []
        if t <= hi:                       # A present from the start through the band
            latents.append(lat_a)
        if t >= lo:                       # B present from the band through the end
            latents.append(lat_b)
        for lat in latents:
            kfs.append({"resolved_frame_index": 0, mc_key: pos, "latent": lat})
    return kfs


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
