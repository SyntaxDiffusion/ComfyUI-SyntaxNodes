"""Ideogram 4 / 4.6 support shared by the sampler nodes: its noise schedule, and motion on packed latents."""

import torch.nn.functional as F

import comfy.samplers

IDEOGRAM_SCHEDULER = "ideogram4"
SCHEDULER_INPUT = ([*comfy.samplers.KSampler.SCHEDULERS, IDEOGRAM_SCHEDULER], {
    "default": IDEOGRAM_SCHEDULER,
    "tooltip": "ideogram4 is for Ideogram 4 and 4.6. Pick another one, such as simple, for any other model.",
})


def schedule_kwargs(model, scheduler, latent, steps, denoise):
    """The scheduler arguments for comfy.sample.sample, with explicit sigmas for the Ideogram schedule."""
    if scheduler != IDEOGRAM_SCHEDULER:
        return {"scheduler": scheduler}
    if denoise <= 0:
        return {"scheduler": "simple"}  # nothing to sample
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas

    config = model.model.model_config.unet_config
    if config.get("image_model") != "ideogram4":
        raise ValueError(f"The '{IDEOGRAM_SCHEDULER}' scheduler only works with Ideogram 4 and 4.6. Pick another one, such as 'simple', for this model.")
    mu, std, alpha = (1.25, 2.25, 0.25) if "ref_in_channels" in config else (0.0, 1.75, 0.5)
    height, width = (side * model.get_model_object("latent_format").spacial_downscale_ratio for side in latent.shape[-2:])
    total = steps if denoise > 0.9999 else int(steps / denoise)
    sigmas = ideogram4_sigmas(total, width, height, mu, std, alpha)[-(steps + 1):]
    return {"scheduler": "simple", "sigmas": sigmas}  # sigmas take over; the name only has to be valid


def unpack_latent(latent):
    """Flux.2 and Ideogram latents keep each 2x2 block of positions in their channels; lay them out in space.

    Zooming or rotating the packed form moves whole blocks and mixes up the positions inside them.
    """
    packed = latent.ndim == 4 and latent.shape[1] == 128
    return (F.pixel_shuffle(latent, 2) if packed else latent), packed


def repack_latent(latent, packed):
    return F.pixel_unshuffle(latent, 2) if packed else latent
