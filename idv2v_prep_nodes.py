"""ID-V2V preprocessing + long-video utility nodes.

Companion nodes for running the Eyeline-Labs ID-V2V (identity-preserving
video-to-video) pipeline inside ComfyUI:

- IDV2VForegroundOnGray  replicates preprocess/orig_pixel.py: keep person
  pixels, fill everything else with flat gray 127. Optional mask cleanup
  replicates preprocess/secret_panda.py (hole fill -> morph close -> bridge
  close -> hole fill), which ID-V2V applies to SAM3 masks (sam3.py, incl.
  --joint_mask_post_proc on the union mask).
- IDV2VClipSchedule / IDV2VClipSlice / IDV2VStitchClips / IDV2VSpliceFrame
  implement ID-V2V's overlapping-clip strategy for videos longer than one
  model window (default 81 frames): stride = frames_per_clip - 1 with the
  last clip anchored at total - frames_per_clip, e.g. total=222, per=81
  -> (0,81), (80,161), (141,222).

Exact orig_pixel.py recipe (verified):
    gray_value = 127 (uint8)  ->  127/255 in float
    mask is HARD BINARY (mask > 0 on the saved 0/255 PNG; SAM3 float masks
    are binarized upstream at 0.5). No blur / feather / dilation at
    composite time:
        out = full(gray); out[mask] = source[mask]

Pure tensor math lives in module-level functions so tests can exercise it
without a running ComfyUI (comfy is stubbed, see tests/test_idv2v_prep.py).
"""

import json

import numpy as np
import torch
import torch.nn.functional as F

from comfy.utils import ProgressBar

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:  # pragma: no cover - pack normally ships with opencv
    CV2_AVAILABLE = False
    print("[SyntaxNodes/IDV2V] opencv-python not available - "
          "IDV2VForegroundOnGray mask cleanup (fill_holes/close/bridge) is disabled; "
          "plain thresholded compositing still works.")


# ID-V2V orig_pixel.py fills the background with uint8 127.
IDV2V_GRAY_VALUE = 127


# =============================================================================
# Pure helpers (importable without ComfyUI)
# =============================================================================

def compute_clip_schedule(total_frames, frames_per_clip):
    """ID-V2V overlapping clip schedule.

    stride = frames_per_clip - 1 (1-frame overlap for I2V anchor continuity);
    emit clips while start + frames_per_clip < total_frames; the final clip
    is anchored at total_frames - frames_per_clip so it ends exactly at the
    last frame (it may overlap the previous clip by more than 1 frame).

    Canonical example: total=222, per=81 -> [(0,81), (80,161), (141,222)].
    Edge cases: total <= per -> [(0, total)].
    Ranges are half-open [start, end).
    """
    total_frames = int(total_frames)
    frames_per_clip = int(frames_per_clip)
    if total_frames <= 0:
        raise ValueError(f"total_frames must be > 0, got {total_frames}")
    if frames_per_clip <= 1:
        raise ValueError(f"frames_per_clip must be > 1, got {frames_per_clip}")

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


def parse_schedule_json(schedule_json):
    """Parse the schedule JSON string into a list of (start, end) int tuples."""
    try:
        raw = json.loads(schedule_json)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"schedule_json is not valid JSON: {exc}") from exc
    if not isinstance(raw, list) or len(raw) == 0:
        raise ValueError("schedule_json must be a non-empty JSON list of [start, end] pairs")
    schedule = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Bad schedule entry {item!r}; expected [start, end]")
        start, end = int(item[0]), int(item[1])
        if end <= start or start < 0:
            raise ValueError(f"Bad schedule entry [{start}, {end}]")
        schedule.append((start, end))
    return schedule


def slice_with_pad(batch, start, end):
    """batch[start:end] along dim 0, padded by repeating the last available
    frame when the batch is shorter than `end`."""
    n = batch.shape[0]
    length = end - start
    sliced = batch[start:min(end, n)]
    if sliced.shape[0] == 0:
        # start is beyond the batch entirely: repeat the very last frame.
        sliced = batch[-1:]
    if sliced.shape[0] < length:
        pad_shape = [length - sliced.shape[0]] + [1] * (batch.dim() - 1)
        sliced = torch.cat([sliced, sliced[-1:].repeat(*pad_shape)], dim=0)
    return sliced


def stitch_clips(clip_a, clip_b, overlap):
    """Concatenate two clips, dropping clip_a's trailing `overlap` frames so
    the overlapping region keeps clip_b's (fresher) frames."""
    overlap = max(0, min(int(overlap), clip_a.shape[0]))
    return torch.cat([clip_a[:clip_a.shape[0] - overlap], clip_b], dim=0)


def splice_frame_offset(schedule, next_clip_index):
    """Offset (within the previous clip) of the frame that seeds the next
    clip's I2V anchor: next clip's start minus previous clip's start."""
    next_clip_index = int(next_clip_index)
    if next_clip_index < 1 or next_clip_index >= len(schedule):
        raise ValueError(
            f"next_clip_index must be in [1, {len(schedule) - 1}], got {next_clip_index}")
    return schedule[next_clip_index][0] - schedule[next_clip_index - 1][0]


def align_mask_to_images(mask, images):
    """Return mask as (B, H, W) float matching the image batch.

    Batch: a single mask broadcasts to every frame (ID-V2V uses per-frame
    masks, but a static matte is common in Comfy workflows); shorter batches
    repeat the last mask; longer batches are truncated.
    Spatial: mismatched masks are nearest-resized (orig_pixel.py errors here
    instead; resizing is friendlier inside a graph).
    """
    b, h, w = images.shape[0], images.shape[1], images.shape[2]
    m = mask.float()
    if m.dim() == 2:
        m = m.unsqueeze(0)
    if m.shape[1] != h or m.shape[2] != w:
        m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="nearest").squeeze(1)
    if m.shape[0] != b:
        if m.shape[0] == 1:
            m = m.expand(b, -1, -1)
        elif m.shape[0] > b:
            m = m[:b]
        else:
            pad = m[-1:].expand(b - m.shape[0], -1, -1)
            m = torch.cat([m, pad], dim=0)
    return m


def composite_on_gray(images, mask, gray_value=IDV2V_GRAY_VALUE):
    """Exact orig_pixel.py composite in float: foreground keeps source
    pixels, background becomes gray_value/255. `mask` is (B,H,W) float;
    where it is exactly 1 the source pixel is preserved bit-exactly, where 0
    the output is exactly gray. Soft (feathered) values blend linearly."""
    m = mask.to(images.dtype).clamp(0.0, 1.0).unsqueeze(-1)  # B,H,W,1
    gray = float(gray_value) / 255.0
    return images * m + gray * (1.0 - m)


def feather_mask(mask, radius):
    """Cheap pure-torch feather: normalized box blur (replicate padding) of
    radius `radius`. 0 = off (orig_pixel.py uses no feathering)."""
    radius = int(radius)
    if radius <= 0:
        return mask
    k = 2 * radius + 1
    kernel = torch.ones(1, 1, k, k, dtype=mask.dtype, device=mask.device) / (k * k)
    x = mask.unsqueeze(1)
    x = F.pad(x, (radius, radius, radius, radius), mode="replicate")
    x = F.conv2d(x, kernel)
    return x.squeeze(1).clamp(0.0, 1.0)


def _fill_holes_np(mask_bool):
    """binary_fill_holes without scipy: flood-fill the background from the
    (padded) border; anything background-labelled but unreachable is a hole."""
    h, w = mask_bool.shape
    inv = (~mask_bool).astype(np.uint8)
    padded = np.pad(inv, 1, constant_values=1)
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 2)
    outside = padded[1:-1, 1:-1] == 2
    holes = inv.astype(bool) & ~outside
    return mask_bool | holes


def clean_mask_np(mask_bool, fill_holes=False, close_kernel=0, bridge_kernel=0):
    """secret_panda.py mask cleanup with cv2 (same op order):
    1. fill internal holes (if fill_holes)
    2. morphological close, square kernel `close_kernel` (secret_panda default 10)
    3. morphological close, square kernel `bridge_kernel` to bridge wider
       gaps between regions (secret_panda default 15)
    4. final hole fill (if fill_holes)
    All ops binary. Defaults leave the mask untouched, matching
    orig_pixel.py's behavior on already-cleaned SAM3 masks.
    """
    result = mask_bool
    if fill_holes:
        result = _fill_holes_np(result)
    for k in (int(close_kernel), int(bridge_kernel)):
        if k > 0:
            kernel = np.ones((k, k), np.uint8)
            result = cv2.morphologyEx(
                result.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    if fill_holes:
        result = _fill_holes_np(result)
    return result


# =============================================================================
# Nodes
# =============================================================================

class IDV2VForegroundOnGray:
    """ID-V2V conditioning video builder (preprocess/orig_pixel.py):
    foreground (person) pixels kept, background replaced with flat gray 127."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "Source video frames (BHWC 0-1). ID-V2V feeds the result "
                               "as the pixel-condition video: person on flat gray."}),
                "mask": ("MASK", {
                    "tooltip": "Person mask(s) (B,H,W). A batch of 1 broadcasts to all "
                               "frames. Binarized at `threshold` like ID-V2V (SAM3 masks "
                               "are binary 0/255; float masks use > 0.5)."}),
            },
            "optional": {
                "gray_value": ("INT", {
                    "default": IDV2V_GRAY_VALUE, "min": 0, "max": 255, "step": 1,
                    "tooltip": "Background gray level (uint8). ID-V2V's orig_pixel.py "
                               "uses exactly 127."}),
                "threshold": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Mask binarization threshold. orig_pixel.py treats any "
                               "non-zero mask pixel as foreground; SAM3 float masks are "
                               "binarized at 0.5 upstream."}),
                "fill_holes": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "secret_panda step 1/4: fill internal mask holes before "
                               "and after the morphological closes. Enable to replicate "
                               "ID-V2V's SAM3 mask cleanup on raw masks. Needs cv2."}),
                "close_kernel": ("INT", {
                    "default": 0, "min": 0, "max": 64, "step": 1,
                    "tooltip": "secret_panda step 2: morphological close kernel to seal "
                               "small gaps (ID-V2V default 10; 0 = off). Needs cv2."}),
                "bridge_kernel": ("INT", {
                    "default": 0, "min": 0, "max": 128, "step": 1,
                    "tooltip": "secret_panda step 3: larger close kernel bridging wider "
                               "gaps between regions, incl. joint_mask_post_proc on the "
                               "union mask (ID-V2V default 15; 0 = off). Needs cv2."}),
                "feather": ("INT", {
                    "default": 0, "min": 0, "max": 64, "step": 1,
                    "tooltip": "Box-blur radius softening the mask edge AFTER cleanup. "
                               "0 = hard binary edge, exactly like ID-V2V."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("images", "mask")
    FUNCTION = "process"
    CATEGORY = "SyntaxNodes/IDV2V"
    DESCRIPTION = ("Replicates ID-V2V orig_pixel.py: keep pixels inside the person mask, "
                   "fill the rest with gray 127. Optional secret_panda-style mask cleanup.")

    def process(self, images, mask, gray_value=IDV2V_GRAY_VALUE, threshold=0.5,
                fill_holes=False, close_kernel=0, bridge_kernel=0, feather=0):
        m = align_mask_to_images(mask, images)
        # Hard binary semantics, exactly like orig_pixel.py.
        m = (m > threshold).float()

        needs_cleanup = fill_holes or close_kernel > 0 or bridge_kernel > 0
        if needs_cleanup:
            if not CV2_AVAILABLE:
                print("[IDV2VForegroundOnGray] cv2 unavailable - skipping "
                      "fill_holes/close_kernel/bridge_kernel cleanup.")
            else:
                pbar = ProgressBar(m.shape[0])
                cleaned = []
                for i in range(m.shape[0]):
                    frame_mask = m[i].cpu().numpy() > 0.5
                    frame_mask = clean_mask_np(
                        frame_mask,
                        fill_holes=fill_holes,
                        close_kernel=close_kernel,
                        bridge_kernel=bridge_kernel,
                    )
                    cleaned.append(torch.from_numpy(frame_mask.astype(np.float32)))
                    pbar.update_absolute(i + 1)
                m = torch.stack(cleaned, dim=0).to(images.device)

        m = feather_mask(m, feather)
        out = composite_on_gray(images, m, gray_value=gray_value)
        return (out, m)


class IDV2VClipSchedule:
    """Plans ID-V2V's overlapping clip windows for long videos."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "total_frames": ("INT", {
                    "default": 81, "min": 1, "max": 100000, "step": 1,
                    "tooltip": "Total number of frames in the source video."}),
                "frames_per_clip": ("INT", {
                    "default": 81, "min": 5, "max": 1025, "step": 4,
                    "tooltip": "Model window length. Must be 4k+1 (Wan video latent "
                               "constraint); ID-V2V uses 81. Stride between clips is "
                               "frames_per_clip - 1 (1-frame overlap), the last clip is "
                               "anchored at total - frames_per_clip."}),
            },
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("schedule_json", "num_clips")
    FUNCTION = "schedule"
    CATEGORY = "SyntaxNodes/IDV2V"
    DESCRIPTION = ("ID-V2V long-video clip planner. total=222, per=81 -> "
                   "[(0,81),(80,161),(141,222)]. Feed schedule_json to "
                   "IDV2VClipSlice / IDV2VSpliceFrame.")

    def schedule(self, total_frames, frames_per_clip):
        if (frames_per_clip - 1) % 4 != 0:
            raise ValueError(
                f"frames_per_clip must be 4k+1 (e.g. 77, 81, 85); got {frames_per_clip}")
        clips = compute_clip_schedule(total_frames, frames_per_clip)
        return (json.dumps([[s, e] for s, e in clips]), len(clips))


class IDV2VClipSlice:
    """Cuts one scheduled clip out of the full frame batch (plus its masks)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "Full-length frame batch to slice a clip from."}),
                "schedule_json": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Clip schedule from IDV2VClipSchedule."}),
                "clip_index": ("INT", {
                    "default": 0, "min": 0, "max": 10000, "step": 1,
                    "tooltip": "Which scheduled clip to extract (0-based)."}),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Optional mask batch sliced identically to the images "
                               "(a batch of 1 passes through unchanged). If absent, a "
                               "full-foreground (all ones) mask is emitted."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT", "MASK", "INT")
    RETURN_NAMES = ("clip_images", "start", "end", "clip_mask", "overlap_with_prev")
    FUNCTION = "slice"
    CATEGORY = "SyntaxNodes/IDV2V"
    DESCRIPTION = ("Extract frames[start:end] for one ID-V2V clip, repeating the last "
                   "frame if the batch runs short. overlap_with_prev feeds "
                   "IDV2VStitchClips when reassembling.")

    def slice(self, images, schedule_json, clip_index, mask=None):
        schedule = parse_schedule_json(schedule_json)
        clip_index = int(clip_index)
        if clip_index < 0 or clip_index >= len(schedule):
            raise ValueError(
                f"clip_index {clip_index} out of range; schedule has {len(schedule)} clips")
        start, end = schedule[clip_index]
        clip = slice_with_pad(images, start, end)

        if mask is None:
            clip_mask = torch.ones(
                (clip.shape[0], clip.shape[1], clip.shape[2]),
                dtype=torch.float32, device=clip.device)
        elif mask.shape[0] == 1:
            clip_mask = mask
        else:
            clip_mask = slice_with_pad(mask, start, end)

        overlap_with_prev = 0
        if clip_index > 0:
            overlap_with_prev = max(0, schedule[clip_index - 1][1] - start)
        return (clip, start, end, clip_mask, overlap_with_prev)


class IDV2VStitchClips:
    """Reassembles generated clips into one long video (chainable)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip_a": ("IMAGE", {
                    "tooltip": "Earlier clip (or the running stitched result when "
                               "chaining N clips)."}),
                "clip_b": ("IMAGE", {
                    "tooltip": "Next generated clip. Its frames win in the overlap "
                               "region (they were re-generated with the newer I2V "
                               "anchor, so they carry the fresher identity)."}),
                "overlap": ("INT", {
                    "default": 1, "min": 0, "max": 10000, "step": 1,
                    "tooltip": "Number of overlapping frames = clip_a's schedule end "
                               "minus clip_b's schedule start (IDV2VClipSlice outputs "
                               "this as overlap_with_prev). clip_a's trailing overlap "
                               "frames are dropped."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("stitched",)
    FUNCTION = "stitch"
    CATEGORY = "SyntaxNodes/IDV2V"
    DESCRIPTION = ("Concatenate two ID-V2V clips, keeping clip_b's frames in the "
                   "overlap. Chain outputs to stitch N clips.")

    def stitch(self, clip_a, clip_b, overlap):
        return (stitch_clips(clip_a, clip_b, overlap),)


class IDV2VSpliceFrame:
    """Picks the frame of a generated clip that anchors the NEXT clip's I2V pass."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "The generated frames of clip next_clip_index - 1."}),
                "schedule_json": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Clip schedule from IDV2VClipSchedule."}),
                "next_clip_index": ("INT", {
                    "default": 1, "min": 1, "max": 10000, "step": 1,
                    "tooltip": "Index of the upcoming clip. The anchor frame sits at "
                               "offset start[next] - start[next-1] inside this clip."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("anchor_frame", "splice_offset")
    FUNCTION = "splice"
    CATEGORY = "SyntaxNodes/IDV2V"
    DESCRIPTION = ("ID-V2V long-video continuity: the next clip starts I2V from the "
                   "frame of the previous generated clip located at next clip's start "
                   "minus this clip's start (e.g. schedule (80,161)->(141,222) uses "
                   "offset 61).")

    def splice(self, images, schedule_json, next_clip_index):
        schedule = parse_schedule_json(schedule_json)
        offset = splice_frame_offset(schedule, next_clip_index)
        if offset >= images.shape[0]:
            print(f"[IDV2VSpliceFrame] splice offset {offset} beyond clip length "
                  f"{images.shape[0]}; clamping to last frame.")
            offset = images.shape[0] - 1
        return (images[offset:offset + 1], offset)


NODE_CLASS_MAPPINGS = {
    "IDV2VForegroundOnGray": IDV2VForegroundOnGray,
    "IDV2VClipSchedule": IDV2VClipSchedule,
    "IDV2VClipSlice": IDV2VClipSlice,
    "IDV2VStitchClips": IDV2VStitchClips,
    "IDV2VSpliceFrame": IDV2VSpliceFrame,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "IDV2VForegroundOnGray": "IDV2V Foreground on Gray",
    "IDV2VClipSchedule": "IDV2V Clip Schedule",
    "IDV2VClipSlice": "IDV2V Clip Slice",
    "IDV2VStitchClips": "IDV2V Stitch Clips",
    "IDV2VSpliceFrame": "IDV2V Splice Frame (I2V Anchor)",
}
