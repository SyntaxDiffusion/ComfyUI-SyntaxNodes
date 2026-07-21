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
    """Powers of two [1, 2, 4, ..., top] where top is the smallest power of two >= max_res."""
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
        acc = sum(
            F.interpolate(
                layer, size=(self.height, self.width), mode="bilinear", align_corners=False
            )
            for layer in self.layers
        )
        return torch.sigmoid(acc)


def preprocess_for_clip(image):
    """Resize a [B,3,H,W] image in [0,1] to CLIP input and apply CLIP normalization.

    Differentiable: uses F.interpolate and tensor arithmetic (not a PIL processor).
    Skips the resize when the input is already at CLIP resolution (the common case
    when called on augment() output) to keep the autograd graph lean.
    """
    if image.shape[-2:] == (_CLIP_RES, _CLIP_RES):
        resized = image.clamp(0.0, 1.0)
    else:
        resized = F.interpolate(
            image, size=(_CLIP_RES, _CLIP_RES), mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)
    mean = torch.tensor(_CLIP_MEAN, dtype=image.dtype, device=image.device).view(1, 3, 1, 1)
    std = torch.tensor(_CLIP_STD, dtype=image.dtype, device=image.device).view(1, 3, 1, 1)
    return (resized - mean) / std


def augment(image, k):
    """Return k differentiable random-crop + random-flip views at CLIP resolution, in [0,1].

    Upscales the image ~14% then takes k random CLIP_RES crops; each view is randomly
    horizontally flipped. Cropping is slicing and flip is torch.flip, so gradients flow.
    Assumes a single image (batch size 1); output is [k, 3, CLIP_RES, CLIP_RES].
    """
    assert k >= 1, "augment requires k >= 1"
    up = int(_CLIP_RES * 1.14)
    base = F.interpolate(image, size=(up, up), mode="bilinear", align_corners=False)
    span = up - _CLIP_RES
    views = []
    for _ in range(k):
        top = int(torch.randint(0, span + 1, (1,)).item())
        left = int(torch.randint(0, span + 1, (1,)).item())
        view = base[:, :, top : top + _CLIP_RES, left : left + _CLIP_RES]
        if torch.rand(1).item() < 0.5:
            view = torch.flip(view, dims=[3])
        views.append(view)
    return torch.cat(views, dim=0).clamp(0.0, 1.0)


def synthesize(msi, embed_image, target, negative_target=None,
               iterations=300, learning_rate=0.03, augmentations=4, neg_weight=0.3):
    """Run Adam gradient ascent on the CLIP objective, mutating msi's parameters in place.

    embed_image: callable [N,3,H,W] -> [N,D] (frozen CLIP image tower).
    target / negative_target: L2-normalized text embeddings, shape [1,D] (or None for neg).
    Maximizes cos(img, target) - neg_weight * cos(img, negative_target).
    """
    optimizer = torch.optim.Adam(msi.parameters(), lr=learning_rate)
    target = F.normalize(target, dim=-1)
    if negative_target is not None:
        negative_target = F.normalize(negative_target, dim=-1)

    for _ in range(iterations):
        optimizer.zero_grad()
        views = augment(msi.render(), k=augmentations)
        emb = F.normalize(embed_image(views), dim=-1)
        loss = -(emb @ target.t()).mean()
        if negative_target is not None:
            loss = loss + neg_weight * (emb @ negative_target.t()).mean()
        loss.backward()
        optimizer.step()
    return msi
