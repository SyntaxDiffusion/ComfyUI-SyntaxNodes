"""
SyntaxNodes Style Travel Sampler
================================
ComfyUI port of the flux2-klein video style-transfer loop
(flux2-klein-video-style.py): sample every frame of a latent batch with the
SAME fixed seed while traveling through up to 5 style conditionings. Styles
hold between user-set transition frames; conditioning tensors LERP linearly
over a `transition_width` window centered on each transition frame.

Also exposes the raw conditioning lerp as a standalone utility node.
"""

import gc

import torch

import comfy.samplers
import comfy.sample
import comfy.model_management
import comfy.utils
from comfy.utils import ProgressBar
import latent_preview


def lerp(alpha, low, high):
    """Linear interpolation between two tensors (prompt-travel style)."""
    return (1.0 - alpha) * low + alpha * high


def _pad_cond_to_len(tensor, length):
    """Right zero-pad a (B, seq, dim) conditioning tensor along the seq dim
    (same convention as core ConditioningAverage)."""
    if tensor.shape[1] >= length:
        return tensor
    pad = torch.zeros(
        tensor.shape[0], length - tensor.shape[1], tensor.shape[2],
        device=tensor.device, dtype=tensor.dtype)
    return torch.cat([tensor, pad], dim=1)


def lerp_conditioning(cond_a, cond_b, alpha):
    """LERP two ComfyUI CONDITIONING lists.

    - cross-attn tensor: plain linear lerp (seq dims zero-padded to match)
    - pooled_output: lerped with the same weight when both sides have it,
      otherwise passed through from whichever side has it
    - all other dict entries (reference_latents, guidance, masks, ...):
      carried over from the NEARER endpoint's dict, untouched, so edit-model
      reference latents survive the blend without crashing.
    """
    if not cond_a or not cond_b:
        return cond_a if cond_a else cond_b
    if alpha <= 0.0:
        return cond_a
    if alpha >= 1.0:
        return cond_b

    out = []
    for i in range(max(len(cond_a), len(cond_b))):
        t_a, d_a = cond_a[min(i, len(cond_a) - 1)]
        t_b, d_b = cond_b[min(i, len(cond_b) - 1)]

        # Align the blend to the NEARER endpoint's tensor length: its dict is
        # the one we keep, and length-coupled metadata (minimax_token_tags,
        # per-token masks) must match the tensor or the model indexes past
        # the end. Overlap region blends; the owner's tail stays untouched.
        own_is_b = alpha >= 0.5
        target = t_b if own_is_b else t_a
        other = (t_a if own_is_b else t_b).to(target.device)
        w_other = (1.0 - alpha) if own_is_b else alpha
        m = min(target.shape[1], other.shape[1])
        tw = target.clone()
        tw[:, :m] = target[:, :m] * (1.0 - w_other) + other[:, :m] * w_other

        # Base dict from the nearer endpoint keeps reference_latents /
        # guidance / area keys consistent (never half of each).
        d = (d_a if alpha < 0.5 else d_b).copy()

        p_a = d_a.get("pooled_output")
        p_b = d_b.get("pooled_output")
        if p_a is not None and p_b is not None and p_a.shape == p_b.shape:
            d["pooled_output"] = lerp(alpha, p_a, p_b.to(p_a.device))
        elif p_a is not None and p_b is None:
            d["pooled_output"] = p_a
        elif p_b is not None and p_a is None:
            d["pooled_output"] = p_b

        out.append([tw, d])
    return out


def style_for_frame(frame_idx, num_styles, transitions, width):
    """Return (style_a, style_b, alpha) for a frame. Styles hold between
    transition points; each transition lerps over `width` frames centered
    on it (mirrors travel_embeds_for_frame in flux2-klein-video-style.py)."""
    for i, t in enumerate(transitions):
        start = t - width // 2
        if frame_idx < start:
            return i, i, 0.0
        if frame_idx < start + width:
            return i, i + 1, (frame_idx - start) / max(1, width)
    return num_styles - 1, num_styles - 1, 0.0


class SyntaxStyleTravelSampler:
    """Per-frame batch sampler with style travel and fixed-seed noise.

    Each latent in the batch is sampled independently with noise generated
    from the SAME seed (temporal consistency for video style transfer), while
    the positive conditioning travels through up to 5 styles at user-set
    transition frames.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The model used for denoising each frame."}),
                "positive": ("CONDITIONING", {"tooltip": "Style A — held until the first transition."}),
                "negative": ("CONDITIONING", {"tooltip": "Negative conditioning (free no-op at cfg 1.0)."}),
                "latent_frames": ("LATENT", {"tooltip": "Latent batch — one latent per video frame. Batch size drives frame count."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff,
                                 "control_after_generate": True,
                                 "tooltip": "Same seed is used for EVERY frame (fixed-noise temporal consistency)."}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 10000,
                                  "tooltip": "klein is distilled for 4 steps."}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,
                                  "tooltip": "1.0 for distilled flux2/klein (negative is skipped)."}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, ),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "< 1.0 for img2img-style transfer over VAE-encoded frames."}),
                "transitions": ("STRING", {"default": "", "multiline": False,
                                           "placeholder": "140,213,309,382",
                                           "tooltip": "Comma-separated frame indices where style transitions are centered. "
                                                      "Needs one fewer than the number of connected styles."}),
                "transition_width": ("INT", {"default": 12, "min": 1, "max": 10000,
                                             "tooltip": "Frames over which each transition lerps (centered on the transition frame)."}),
            },
            "optional": {
                "positive_2": ("CONDITIONING", {"tooltip": "Style B (optional)."}),
                "positive_3": ("CONDITIONING", {"tooltip": "Style C (optional)."}),
                "positive_4": ("CONDITIONING", {"tooltip": "Style D (optional)."}),
                "positive_5": ("CONDITIONING", {"tooltip": "Style E (optional)."}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent_batch",)
    OUTPUT_TOOLTIPS = ("Stylized latent batch, same frame count as latent_frames.",)

    FUNCTION = "sample"
    CATEGORY = "SyntaxNodes"

    DESCRIPTION = """Samples every latent in the batch as its own frame with a FIXED seed
(temporal consistency), traveling through up to 5 positive conditionings.
Styles hold between the given transition frames and LERP over transition_width
frames centered on each transition. With only 'positive' connected it is a
plain per-frame batch sampler."""

    def sample(self, model, positive, negative, latent_frames, seed, steps, cfg,
               sampler_name, scheduler, denoise, transitions, transition_width,
               positive_2=None, positive_3=None, positive_4=None, positive_5=None):

        styles = [positive]
        for extra in (positive_2, positive_3, positive_4, positive_5):
            if extra is not None:
                styles.append(extra)

        latent = latent_frames
        latent_image = latent["samples"]
        latent_image = comfy.sample.fix_empty_latent_channels(
            model, latent_image,
            latent.get("downscale_ratio_spacial", None),
            latent.get("downscale_ratio_temporal", None))
        num_frames = latent_image.shape[0]

        transition_list = []
        if len(styles) > 1:
            transition_list = [int(t) for t in transitions.replace(" ", "").split(",") if t != ""]
            if len(transition_list) != len(styles) - 1:
                raise ValueError(
                    f"[StyleTravel] {len(styles)} styles need {len(styles) - 1} "
                    f"transition frames, got {len(transition_list)} "
                    f"(transitions='{transitions}')")
            if transition_list != sorted(transition_list):
                raise ValueError(
                    f"[StyleTravel] transitions must be in ascending order "
                    f"(style order follows connection order): {transition_list}")

        noise_mask = latent.get("noise_mask")

        print(f"[StyleTravel] {num_frames} frames, {len(styles)} styles, "
              f"transitions at {transition_list} (lerp window {transition_width}), "
              f"seed {seed} fixed for all frames")

        pbar = ProgressBar(num_frames)
        cond_cache = {}
        results = []

        for i in range(num_frames):
            comfy.model_management.throw_exception_if_processing_interrupted()
            # Fresh per-frame callback: prepare_callback's internal ProgressBar
            # is sized to `steps` and throttles once exhausted if shared.
            callback = latent_preview.prepare_callback(model, steps)

            ia, ib, alpha = style_for_frame(i, len(styles), transition_list, transition_width)
            key = (ia, ib, round(alpha, 6))
            if key not in cond_cache:
                if ia == ib:
                    cond_cache[key] = styles[ia]
                else:
                    cond_cache[key] = lerp_conditioning(styles[ia], styles[ib], alpha)
            frame_positive = cond_cache[key]

            frame_latent = latent_image[i:i + 1]
            # Fixed seed -> identical noise for every frame of the video.
            noise = comfy.sample.prepare_noise(frame_latent, seed)

            frame_mask = None
            if noise_mask is not None:
                frame_mask = noise_mask[i:i + 1] if noise_mask.shape[0] == num_frames else noise_mask

            samples = comfy.sample.sample(
                model, noise, steps, cfg, sampler_name, scheduler,
                frame_positive, negative, frame_latent,
                denoise=denoise, disable_noise=False,
                start_step=None, last_step=None, force_full_denoise=False,
                noise_mask=frame_mask, callback=callback,
                disable_pbar=True, seed=seed)

            results.append(samples.to(comfy.model_management.intermediate_device()))
            pbar.update_absolute(i + 1)

            if (i + 1) % 8 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        out = latent.copy()
        out.pop("batch_index", None)
        out.pop("downscale_ratio_spacial", None)
        out.pop("downscale_ratio_temporal", None)
        out["samples"] = torch.cat(results, dim=0)
        return (out, )


class SyntaxConditioningLerp:
    """Manual LERP between two conditionings (tensor + pooled_output)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning_a": ("CONDITIONING", {"tooltip": "Result at alpha 0.0."}),
                "conditioning_b": ("CONDITIONING", {"tooltip": "Result at alpha 1.0."}),
                "alpha": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                    "tooltip": "Blend weight toward conditioning_b."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "blend"
    CATEGORY = "SyntaxNodes"

    DESCRIPTION = """Linearly interpolates the cross-attention tensor and pooled_output of two
conditionings. Other dict entries (reference_latents, guidance, ...) are
carried from the nearer endpoint."""

    def blend(self, conditioning_a, conditioning_b, alpha):
        return (lerp_conditioning(conditioning_a, conditioning_b, alpha), )


NODE_CLASS_MAPPINGS = {
    "SyntaxStyleTravelSampler": SyntaxStyleTravelSampler,
    "SyntaxConditioningLerp": SyntaxConditioningLerp,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SyntaxStyleTravelSampler": "Style Travel Sampler (Syntax)",
    "SyntaxConditioningLerp": "Conditioning Lerp (Syntax)",
}
