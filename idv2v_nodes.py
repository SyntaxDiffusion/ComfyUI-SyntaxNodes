"""ID-V2V conditioning nodes (Eyeline-Labs identity-preserving video-to-video).

Wires the fused Wan2.1 I2V-14B + VACE-14B fine-tune into native ComfyUI:
importing this module registers the IDV2V model config into
comfy.supported_models.models so the native "Load Diffusion Model" node loads
idv2v_fused.safetensors directly (see idv2v/model.py and idv2v/convert.py).

IDV2VToVideo builds BOTH conditioning branches at once:
  - I2V branch: concat_latent_image = VAE(SVI pixel stack), concat_mask
    (frame 0 preserved), clip_vision_output -> clip_fea
  - VACE branch: 32ch inactive/reactive video latents + 64ch shuffled mask
    with keyframe pinning (keyframe frames injected into the control video and
    masked BLACK = keep).

Recipe from the paper's infer.sh: ModelSamplingSD3 shift=5.0 (also the
registered default), KSampler cfg 5.0, 30 steps, Wan2.1 Chinese negative prompt.
"""

import torch

from .idv2v import tensor_ops

_COMFY_AVAILABLE = True
try:
    import comfy.utils
    import comfy.model_management
    import node_helpers
    from .idv2v.model import register_idv2v
except ImportError as _e:  # keeps this module importable in the pytest sandbox
    _COMFY_AVAILABLE = False
    print(f"[Syntax Nodes] IDV2V: ComfyUI core not importable ({_e}); node disabled")
else:
    # Model registration happens at import time (no node needed) and is idempotent.
    register_idv2v()

try:
    from nodes import MAX_RESOLUTION
except Exception:
    MAX_RESOLUTION = 16384


def _fit(image, width, height, method="bicubic"):
    """Center-crop-resize a BHWC image batch to (width, height).

    comfy.utils.common_upscale with crop='center' replicates diffsynth's
    center_crop_and_resize semantics (crop to target aspect, then resample).
    """
    return comfy.utils.common_upscale(image.movedim(-1, 1), width, height, method, "center").movedim(1, -1)


def _parse_keyframe_indices(keyframe_indices, length):
    indices = []
    for part in keyframe_indices.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            idx = int(part)
        except ValueError:
            raise ValueError(f"IDV2VToVideo: keyframe index '{part}' is not an integer")
        if idx < 1 or idx >= length:
            raise ValueError(
                f"IDV2VToVideo: keyframe index {idx} out of range (must be >= 1 and < length={length}; "
                "frame 0 is anchored by the I2V branch)")
        indices.append(idx)
    return indices


class IDV2VToVideo:
    """Central ID-V2V conditioning node (fused I2V + VACE, SVI anti-drift, keyframes)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING", {"tooltip": "Positive text conditioning."}),
                "negative": ("CONDITIONING", {"tooltip": "Negative text conditioning (paper uses the standard Wan2.1 Chinese quality prompt)."}),
                "vae": ("VAE", {"tooltip": "Wan2.1 VAE."}),
                "stylized_first_frame": ("IMAGE", {"tooltip": "Stylized first frame: the I2V anchor and (in svi_full mode) the SVI reference padded into every remaining frame."}),
                "control_video": ("IMAGE", {"tooltip": "VACE control frames (foreground-on-gray condition video). If shorter than length, the last frame is repeated (reference slice_frames behavior)."}),
                "width": ("INT", {"default": 832, "min": 16, "max": MAX_RESOLUTION, "step": 16}),
                "height": ("INT", {"default": 480, "min": 16, "max": MAX_RESOLUTION, "step": 16}),
                "length": ("INT", {"default": 81, "min": 5, "max": MAX_RESOLUTION, "step": 4, "tooltip": "Number of pixel frames; must be 4k+1 (81 = one clip)."}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
            },
            "optional": {
                "clip_vision_output": ("CLIP_VISION_OUTPUT", {"tooltip": "CLIP vision encode of the stylized first frame; prepended as image tokens for the main blocks' cross-attn."}),
                "control_masks": ("MASK", {"tooltip": "Per-frame VACE mask override (white=1=regenerate, black=0=keep). Default: all white. A batch of 1 broadcasts to every frame; shorter batches repeat their last mask. Keyframe frames are forced black."}),
                "keyframe_images": ("IMAGE", {"tooltip": "Keyframe images; each REPLACES the control-video frame at its index and that frame's VACE mask is set black (passthrough)."}),
                "keyframe_indices": ("STRING", {"default": "", "tooltip": "Comma-separated pixel-frame indices (each >= 1), one per keyframe image, e.g. '20,40,60'."}),
                "vace_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1000.0, "step": 0.01, "tooltip": "VACE hint scale (diffsynth divides by the number of conditions when stacking multiple)."}),
                "ref_pad_mode": (["svi_full", "zeros"], {"default": "svi_full", "tooltip": "svi_full: SVI anti-drift, frames 1..N-1 of the I2V pixel stack are the reference frame (ref_pad_num=-1). zeros: classic I2V gray padding (ref_pad_num=0)."}),
                "svi_ref_frame": ("IMAGE", {"tooltip": "Override for the SVI reference padding frame. Multi-clip: clip N>0 feeds the previous clip's splice frame as stylized_first_frame (new anchor) but keeps the ORIGINAL stylized first frame here."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "encode"
    CATEGORY = "SyntaxNodes/IDV2V"
    DESCRIPTION = "Builds fused ID-V2V conditioning: I2V concat latent (SVI anti-drift pixel stack) + 96ch VACE context with keyframe pinning."

    def encode(self, positive, negative, vae, stylized_first_frame, control_video, width, height,
               length, batch_size, clip_vision_output=None, control_masks=None, keyframe_images=None,
               keyframe_indices="", vace_strength=1.0, ref_pad_mode="svi_full", svi_ref_frame=None):
        if not _COMFY_AVAILABLE:
            raise RuntimeError("IDV2VToVideo requires ComfyUI core")
        if (length - 1) % 4 != 0:
            raise ValueError(f"IDV2VToVideo: length must be 4k+1 (5, 9, ..., 81), got {length}")

        latent_length = tensor_ops.latent_frame_count(length)

        # ---- center-crop-resize inputs (diffsynth center_crop_and_resize semantics) ----
        first_frame = _fit(stylized_first_frame[:1, :, :, :3], width, height)
        if svi_ref_frame is not None:
            ref_frame = _fit(svi_ref_frame[:1, :, :, :3], width, height)
        else:
            ref_frame = first_frame

        control_video = _fit(control_video[:length, :, :, :3], width, height)
        if control_video.shape[0] < length:
            # Reference pipeline.py slice_frames pads short condition videos by
            # REPEATING THE LAST FRAME (holding the last pose), not with empty
            # gray frames (gray + white mask = no condition at all).
            pad = control_video[-1:].repeat(length - control_video.shape[0], 1, 1, 1)
            control_video = torch.cat([control_video, pad], dim=0)

        # ---- VACE mask: white=1=regenerate, black=0=keep ----
        if control_masks is None:
            mask = torch.ones((length, height, width, 1))
        else:
            mask = control_masks
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            mask = comfy.utils.common_upscale(mask[:length], width, height, "bilinear", "center").movedim(1, -1)
            if mask.shape[0] < length:
                # A batch of 1 broadcasts to every frame (IDV2VClipSlice
                # deliberately passes static mattes through as batch-1); any
                # shorter batch repeats its last mask frame, mirroring
                # slice_frames / align_mask_to_images. Padding with white
                # would silently make frames 1..N-1 fully reactive.
                pad = mask[-1:].repeat(length - mask.shape[0], 1, 1, 1)
                mask = torch.cat([mask, pad], dim=0)
            mask = mask.clamp(0.0, 1.0)

        # ---- keyframe pinning: image replaces control frame, mask goes black ----
        indices = _parse_keyframe_indices(keyframe_indices, length)
        if keyframe_images is not None:
            if len(indices) != keyframe_images.shape[0]:
                raise ValueError(
                    f"IDV2VToVideo: {keyframe_images.shape[0]} keyframe image(s) but "
                    f"{len(indices)} keyframe index/indices")
            if indices:
                keyframes = _fit(keyframe_images[:, :, :, :3], width, height)
                control_video = control_video.clone()
                for i, idx in enumerate(indices):
                    control_video[idx] = keyframes[i]
                    mask[idx] = 0.0
        elif indices:
            raise ValueError("IDV2VToVideo: keyframe_indices given but no keyframe_images connected")

        # ---- VACE 96ch context: inactive/reactive 16+16 latents + 64ch mask ----
        # (identical math to core WanVaceToVideo, minus the reference image;
        #  ID-V2V uses NO vace reference image)
        cv = control_video - 0.5
        inactive = (cv * (1 - mask)) + 0.5   # keep-regions video, gray elsewhere
        reactive = (cv * mask) + 0.5         # regenerate-regions video, gray elsewhere

        inactive = vae.encode(inactive)
        reactive = vae.encode(reactive)
        control_video_latent = torch.cat((inactive, reactive), dim=1)  # (1, 32, T_lat, h, w)

        mask_latent = tensor_ops.build_vace_mask_latent(mask[..., 0])  # (64, T_lat, h, w)
        mask_latent = mask_latent.unsqueeze(0)                         # (1, 64, T_lat, h, w)

        # ---- I2V branch: SVI pixel stack -> 16ch concat latent + 1ch node mask ----
        pixel_stack = tensor_ops.build_svi_pixel_stack(
            first_frame, ref_frame, length,
            ref_pad_num=-1 if ref_pad_mode == "svi_full" else 0)
        concat_latent_image = vae.encode(pixel_stack)                  # (1, 16, T_lat, h, w)
        concat_mask = tensor_ops.build_comfy_concat_mask(
            length, concat_latent_image.shape[-2], concat_latent_image.shape[-1])
        # core WAN21.concat_cond turns concat_mask into the exact diffsynth
        # 4-channel packed mask (frame 0 all ones) - see tensor_ops.build_i2v_mask.

        values = {"concat_latent_image": concat_latent_image, "concat_mask": concat_mask}
        if clip_vision_output is not None:
            values["clip_vision_output"] = clip_vision_output
        else:
            # Reference ID-V2V always feeds CLIP-Vision of the stylized first
            # frame; the fused i2v blocks were trained with image tokens
            # present. IdV2VWanModel falls back to zero image tokens
            # (diffsynth's no-clip behavior) but quality will suffer.
            print("[IDV2VToVideo] WARNING: clip_vision_output is not connected. "
                  "Connect CLIPVisionEncode(stylized_first_frame) for reference "
                  "behavior; falling back to zero CLIP image tokens.")
        positive = node_helpers.conditioning_set_values(positive, values)
        negative = node_helpers.conditioning_set_values(negative, values)

        vace_values = {"vace_frames": [control_video_latent], "vace_mask": [mask_latent],
                       "vace_strength": [vace_strength]}
        positive = node_helpers.conditioning_set_values(positive, vace_values, append=True)
        negative = node_helpers.conditioning_set_values(negative, vace_values, append=True)

        latent = torch.zeros([batch_size, 16, latent_length, height // 8, width // 8],
                             device=comfy.model_management.intermediate_device())
        return (positive, negative, {"samples": latent})


NODE_CLASS_MAPPINGS = {
    "IDV2VToVideo": IDV2VToVideo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "IDV2VToVideo": "IDV2V To Video (Wan I2V+VACE)",
}
