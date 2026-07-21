"""Direct Ascent Synthesis (SD 1.5) — CLIP-guided multi-resolution image synthesis.

Standalone node: generates an image by gradient ascent on a CLIP similarity score,
parameterizing the image as a sum of learnable tensors across spatial scales
(1x1 .. output-res). Outputs an IMAGE and (with a VAE) a LATENT that feeds the
Feedback Sampler. Heavy imports (transformers, comfy) are lazy so the decomposition
math is testable on CPU and an import failure disables only this node.

Reference: Fort, "Direct Ascent Synthesis" (arXiv:2502.07753).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# OpenAI CLIP normalization constants and input resolution.
_CLIP_MEAN = (0.48145466, 0.45782750, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_CLIP_RES = 224

_CLIP_MODEL_MAP = {
    "ViT-L/14 (openai)": "openai/clip-vit-large-patch14",
    "ViT-B/32 (openai)": "openai/clip-vit-base-patch32",
}


def build_scales(max_res):
    """Powers of two from 1 up to the next power of two >= max_res (capped at max_res's octave)."""
    max_res = max(1, int(max_res))
    top = 1 << (max_res - 1).bit_length()  # smallest power of two >= max_res
    scales = []
    r = 1
    while r <= top:
        scales.append(r)
        r *= 2
    return scales


class MultiScaleImage(nn.Module):
    """Image parameterized as a sum of per-scale tensors, upsampled and summed."""

    def __init__(self, height, width, max_res, init_std=0.01):
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.scales = build_scales(max_res)
        self.layers = nn.ParameterList(
            [nn.Parameter(torch.randn(1, 3, r, r) * init_std) for r in self.scales]
        )

    def render(self):
        """Return the synthesized image as [1, 3, H, W] in [0, 1]."""
        acc = torch.zeros(1, 3, self.height, self.width, device=self.layers[0].device)
        for layer in self.layers:
            acc = acc + F.interpolate(
                layer, size=(self.height, self.width), mode="bilinear", align_corners=False
            )
        return torch.sigmoid(acc)
