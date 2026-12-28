"""Pure tensor math for ID-V2V conditioning.

This module MUST stay importable with only ``torch`` available (no comfy
imports) so the pytest suite can exercise it without a ComfyUI install.

Conventions used throughout:
    - pixel frames:  T = 4*k + 1 frames, ComfyUI IMAGE space (float 0..1, HWC/BHWC)
    - latent frames: T_lat = (T - 1) // 4 + 1  (identical to diffsynth's (T + 3) // 4
      for the enforced T = 4k+1)
    - VACE mask:     1.0 = white = reactive = "regenerate this pixel",
                     0.0 = black = inactive = "keep / passthrough"
"""

import torch
import torch.nn.functional as F


def latent_frame_count(num_pixel_frames):
    """T_lat = (T - 1) // 4 + 1 (Wan2.1 causal VAE temporal stride 4)."""
    return (num_pixel_frames - 1) // 4 + 1


def _validate_length(num_pixel_frames):
    if num_pixel_frames < 1 or (num_pixel_frames - 1) % 4 != 0:
        raise ValueError(
            f"num_pixel_frames must be 4*k+1 (5, 9, ..., 81, ...), got {num_pixel_frames}"
        )


def build_i2v_mask(num_pixel_frames, lat_h, lat_w):
    """Build the model-level 4-channel packed I2V mask (diffsynth layout).

    Contract (verified against diffsynth wan_video_new_multiVace_svi.py):
        msk = ones(1, T, lat_h, lat_w); msk[:, 1:] = 0            # frame 0 only
        first frame repeat_interleave x4 -> (1, T+3, lat_h, lat_w)
        .view(1, T_lat, 4, lat_h, lat_w).transpose(1, 2)          # -> (1, 4, T_lat, lat_h, lat_w)

    Result: latent frame 0 has ALL 4 channels == 1, every other latent
    frame is all zeros. These are the 4 mask channels of the 20-channel
    ``y`` tensor (y = cat([msk4, vae16])); DiT input x = cat([latent16, y20]) = 36ch.

    NOTE: this is the MODEL-level tensor. ComfyUI nodes instead attach the
    node-level ``concat_mask`` from :func:`build_comfy_concat_mask`; core's
    ``WAN21.concat_cond`` (1-mask, repeat to 4 channels) transforms it into
    exactly this tensor (asserted by the test suite).
    """
    _validate_length(num_pixel_frames)
    t_lat = latent_frame_count(num_pixel_frames)

    msk = torch.ones(1, num_pixel_frames, lat_h, lat_w)
    msk[:, 1:] = 0.0
    msk = torch.cat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
    msk = msk.view(1, t_lat, 4, lat_h, lat_w)
    msk = msk.transpose(1, 2)  # (1, 4, T_lat, lat_h, lat_w)
    return msk


def build_comfy_concat_mask(num_pixel_frames, lat_h, lat_w):
    """Node-level ``concat_mask`` in ComfyUI convention (see WanImageToVideo).

    Shape (1, 1, T_lat, lat_h, lat_w); value 0.0 at latent frame 0 (the
    preserved I2V anchor), 1.0 everywhere else. comfy.model_base.WAN21.concat_cond
    computes ``1 - mask`` and repeats the single channel to 4 channels, which
    reproduces :func:`build_i2v_mask` exactly.
    """
    _validate_length(num_pixel_frames)
    t_lat = latent_frame_count(num_pixel_frames)
    mask = torch.ones(1, 1, t_lat, lat_h, lat_w)
    mask[:, :, 0] = 0.0
    return mask


def build_svi_pixel_stack(first_frame, ref_frame, num_frames, ref_pad_num=-1):
    """Build the pixel stack that is VAE-encoded into the 16 image channels of ``y``.

    SVI anti-drift rule (verified, diffsynth ``ref_pad_num``):
        ref_pad_num == -1 ("svi_full"): frame 0 = ``first_frame`` (the I2V anchor)
            and ALL remaining num_frames-1 frames = ``ref_frame`` (the ORIGINAL
            stylized first frame) instead of zeros. The 4 mask channels are NOT
            modified - still 1 only for frame 0 (see :func:`build_i2v_mask`).
        ref_pad_num == 0 ("zeros" / classic I2V): remaining frames are zeros in
            diffsynth's [-1, 1] pixel space. ComfyUI IMAGE space is 0..1, so the
            equivalent constant here is 0.5 (mid gray), matching what core's
            WanImageToVideo fills empty frames with (``torch.ones(...) * 0.5``).

    Args:
        first_frame: (H, W, C) or (1, H, W, C) float 0..1 - the I2V anchor
            (per-clip: clip 0 uses the stylized first frame; clip N>0 uses the
            previous clip's splice frame).
        ref_frame:   (H, W, C) or (1, H, W, C) float 0..1 - the ORIGINAL
            stylized first frame (always, in every clip).
        num_frames:  T = 4k+1 pixel frames.
        ref_pad_num: -1 or 0 (see above).

    Returns:
        (T, H, W, C) float tensor in ComfyUI IMAGE space, ready for vae.encode().
    """
    _validate_length(num_frames)
    if ref_pad_num not in (-1, 0):
        raise ValueError(f"ref_pad_num must be -1 (svi_full) or 0 (zeros), got {ref_pad_num}")

    if first_frame.ndim == 4:
        first_frame = first_frame[0]
    if ref_frame.ndim == 4:
        ref_frame = ref_frame[0]
    if first_frame.shape != ref_frame.shape:
        raise ValueError(
            f"first_frame {tuple(first_frame.shape)} and ref_frame {tuple(ref_frame.shape)} must match"
        )

    h, w, c = first_frame.shape
    stack = torch.empty((num_frames, h, w, c), dtype=first_frame.dtype)
    stack[0] = first_frame
    if num_frames > 1:
        if ref_pad_num == -1:
            stack[1:] = ref_frame.unsqueeze(0)
        else:
            # zero in [-1, 1] pixel space == 0.5 in ComfyUI 0..1 IMAGE space
            stack[1:] = 0.5
    return stack


def build_vace_mask_latent(mask_thw):
    """64-channel 8x8 pixel-shuffled + temporally interpolated VACE mask latent.

    Contract (verified against diffsynth AND core's WanVaceToVideo - identical math):
        input:  (T, H, W) float mask, 1=reactive(regenerate) / 0=inactive(keep),
                H and W divisible by 8.
        rearrange 'T (h 8) (w 8) -> (8 8) T h w': pixel (t, hh*8+i, ww*8+j)
                lands in channel i*8+j at spatial (hh, ww)  -> (64, T, H/8, W/8)
        F.interpolate nearest-exact along time to T_lat=(T-1)//4+1
                -> (64, T_lat, H/8, W/8)

    The caller concatenates this after the 32 video channels
    (16 inactive + 16 reactive latents) for the 96-channel vace_context.
    """
    if mask_thw.ndim != 3:
        raise ValueError(f"mask must be (T, H, W), got shape {tuple(mask_thw.shape)}")
    t, h, w = mask_thw.shape
    if h % 8 != 0 or w % 8 != 0:
        raise ValueError(f"mask H/W must be divisible by 8, got {h}x{w}")

    lat_h, lat_w = h // 8, w // 8
    t_lat = latent_frame_count(t)

    m = mask_thw.view(t, lat_h, 8, lat_w, 8)
    m = m.permute(2, 4, 0, 1, 3)               # (8, 8, T, H/8, W/8)
    m = m.reshape(8 * 8, t, lat_h, lat_w)       # channel = i*8 + j
    m = F.interpolate(m.unsqueeze(0), size=(t_lat, lat_h, lat_w), mode="nearest-exact").squeeze(0)
    return m


def build_keyframe_mask(num_frames, keyframe_indices, h, w):
    """Per-frame VACE mask batch for keyframe pinning.

    White (1.0 = reactive = regenerate) everywhere, black (0.0 = inactive =
    keep/passthrough) at each keyframe index. Keyframe indices must be >= 1
    (frame 0 is anchored by the I2V branch, not by VACE) and < num_frames.

    Returns (num_frames, h, w) float tensor.
    """
    mask = torch.ones((num_frames, h, w), dtype=torch.float32)
    for idx in keyframe_indices:
        idx = int(idx)
        if idx < 1 or idx >= num_frames:
            raise ValueError(
                f"keyframe index {idx} out of range: must be >= 1 and < num_frames ({num_frames})"
            )
        mask[idx] = 0.0
    return mask


def compute_clip_schedule(total_frames, frames_per_clip):
    """Multi-clip schedule, ported EXACTLY from the verified ID-V2V algorithm.

    stride = frames_per_clip - 1 (1-frame overlap); clips are appended while
    start + frames_per_clip < total_frames; the last clip is anchored at
    total_frames - frames_per_clip.

    Stitch rule (for the caller): on overlapping frames keep the LATER clip's
    frames. Clip N>0 uses the previous clip's frame at the splice offset as its
    new I2V anchor image; SVI ref padding always uses the ORIGINAL stylized
    first frame.

    Example: compute_clip_schedule(222, 81) == [(0, 81), (80, 161), (141, 222)]
    """
    if total_frames <= frames_per_clip:
        return [(0, total_frames)]

    stride = frames_per_clip - 1
    clips = []
    start = 0
    while start + frames_per_clip < total_frames:
        clips.append((start, start + frames_per_clip))
        start += stride
    clips.append((total_frames - frames_per_clip, total_frames))
    return clips
