"""Lock reference audio into a MiniMax H3 AV latent.

Replaces the audio member of the nested AV latent with the VAE-encoded
reference and attaches a nested noise_mask (video=1, audio=1-lock_strength).
comfy/samplers.py:1295-1312 unbinds nested denoise masks natively, so any
stock sampler re-imposes the reference audio every step: the audio passes
through sampling bit-exact while the video denoises in temporal sync with it
(target audio/video rows share the packed layout's cursor origin).

For multi-pass workflows, re-apply this node after each latent upscale —
the mask is rebuilt to the new video shape and the reference re-imposed.
"""
import torch

import comfy.nested_tensor

try:
    from .minimax_h3_shared import AUDIO_LATENT_FPS, DEFAULT_AUDIO_SR, fit_waveform, fit_audio_latent
except ImportError:  # direct import in unit tests
    from minimax_h3_shared import AUDIO_LATENT_FPS, DEFAULT_AUDIO_SR, fit_waveform, fit_audio_latent


class SyntaxMiniMaxH3AudioLock:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "audio": ("AUDIO",),
                "audio_vae": ("VAE",),
            },
            "optional": {
                "lock_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                            "tooltip": "1.0 = audio frozen (pure pass-through); lower lets the model partially regenerate it"}),
                "fit": (["trim_pad", "error_on_mismatch"], {"default": "trim_pad"}),
            },
        }

    RETURN_TYPES = ("LATENT", "AUDIO")
    RETURN_NAMES = ("latent", "fitted_audio")
    FUNCTION = "lock"
    CATEGORY = "SyntaxNodes/MiniMaxH3"
    DESCRIPTION = ("Splice reference audio into an H3 AV latent and freeze it through "
                   "sampling via a nested noise mask. fitted_audio is the trimmed/padded "
                   "original waveform, handy for the final mux.")

    def lock(self, latent, audio, audio_vae, lock_strength=1.0, fit="trim_pad"):
        samples = latent["samples"]
        if not getattr(samples, "is_nested", False):
            raise ValueError("SyntaxMiniMaxH3AudioLock expects a MiniMax H3 AV latent "
                             "(nested video+audio); got a plain tensor")
        members = samples.unbind()
        video, audio_lat = members[0], members[1]
        audio_t = audio_lat.shape[-1]

        vae_sr = getattr(audio_vae, "audio_sample_rate", DEFAULT_AUDIO_SR)
        target_samples = int(round(audio_t / AUDIO_LATENT_FPS * vae_sr))
        waveform = fit_waveform(audio["waveform"], audio["sample_rate"], vae_sr,
                                target_samples, fit=fit)

        z = audio_vae.encode(waveform[:1].movedim(1, -1))  # [1, 32, 2, T]
        z = fit_audio_latent(z, audio_t).to(device=audio_lat.device, dtype=audio_lat.dtype)
        if z.shape[-1] != audio_t:
            raise ValueError(f"audio latent is {z.shape[-1]} frames, expected {audio_t}")

        out = dict(latent)  # shallow copy keeps unrelated keys (batch_index, ...)
        out["samples"] = comfy.nested_tensor.NestedTensor((video, z))
        out["noise_mask"] = comfy.nested_tensor.NestedTensor((
            torch.ones_like(video, dtype=torch.float32),
            torch.full_like(audio_lat, 1.0 - lock_strength, dtype=torch.float32),
        ))
        return (out, {"waveform": waveform, "sample_rate": vae_sr})
