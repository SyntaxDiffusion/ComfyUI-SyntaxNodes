"""Direct Ascent Synthesis (SD 1.5) — CLIP-guided multi-resolution image synthesis.

Standalone node: generates an image by gradient ascent on a CLIP similarity score,
parameterizing the image as a sum of learnable tensors across spatial scales
(1x1 .. output-res). Outputs an IMAGE and (with a VAE) a LATENT that feeds the
Feedback Sampler. Heavy imports (transformers, comfy) are lazy so the decomposition
math is testable on CPU and an import failure disables only this node.

Reference: Fort, "Direct Ascent Synthesis" (arXiv:2502.07753).
"""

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


def augment(image, k, scale_min=0.25, scale_max=1.0):
    """Return k random-resized-crop + random-flip views at CLIP resolution, in [0,1].

    Each view takes a square crop whose side is sampled uniformly in
    [scale_min, scale_max] * min(H, W) at a random location, resizes it to CLIP_RES,
    and randomly flips it. The wide crop-scale range gives CLIP both zoomed-in and
    global views, which is the anti-adversarial pressure CLIP-guided synthesis needs
    to converge to a coherent image instead of high-frequency noise.
    Assumes a single image (batch size 1); output is [k, 3, CLIP_RES, CLIP_RES].
    """
    assert k >= 1, "augment requires k >= 1"
    _, _, h, w = image.shape
    mindim = min(h, w)
    views = []
    for _ in range(k):
        scale = float(torch.empty(1).uniform_(scale_min, scale_max).item())
        crop = max(1, min(int(round(scale * mindim)), h, w))
        top = int(torch.randint(0, h - crop + 1, (1,)).item())
        left = int(torch.randint(0, w - crop + 1, (1,)).item())
        view = image[:, :, top : top + crop, left : left + crop]
        view = F.interpolate(
            view, size=(_CLIP_RES, _CLIP_RES), mode="bilinear", align_corners=False
        )
        if torch.rand(1).item() < 0.5:
            view = torch.flip(view, dims=[3])
        views.append(view)
    return torch.cat(views, dim=0).clamp(0.0, 1.0)


def synthesize(msi, embed_image, target, negative_target=None,
               iterations=300, learning_rate=0.03, augmentations=16, neg_weight=0.3):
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


# Module-level CLIP cache so the (~1.6GB) weights load once per (source, device).
# NOTE: this cache lives outside ComfyUI's model_management VRAM system, so the CLIP
# model stays resident and is not auto-offloaded when the diffusion model needs VRAM.
# On <=8GB GPUs this can contribute to OOM during a subsequent KSampler run.
_CLIP_CACHE = {}


def load_clip(model_name, device, clip_model_path=""):
    """Lazily load and cache a frozen transformers CLIP model + tokenizer.

    Returns (model, tokenizer). Cached by resolved source so weights load once.
    """
    from transformers import CLIPModel, CLIPTokenizer  # lazy: heavy, optional at import

    source = clip_model_path.strip() or _CLIP_MODEL_MAP.get(model_name)
    if source is None:
        raise ValueError(f"Unknown clip_model '{model_name}'")
    key = (source, str(device))
    if key not in _CLIP_CACHE:
        try:
            model = CLIPModel.from_pretrained(source).to(device).eval()
            tokenizer = CLIPTokenizer.from_pretrained(source)
        except Exception as exc:  # noqa: BLE001 - surface an actionable message
            raise RuntimeError(
                f"Failed to load CLIP '{source}'. Ensure network access for the first "
                f"download, or set clip_model_path to a local model directory. ({exc})"
            ) from exc
        for p in model.parameters():
            p.requires_grad_(False)
        _CLIP_CACHE[key] = (model, tokenizer)
    return _CLIP_CACHE[key]


# CLIP was trained on captions, so bare nouns underperform. Encoding the prompt
# through several caption templates and averaging the embeddings gives a more robust
# target direction, which makes the synthesized image match the prompt more recognizably.
_PROMPT_TEMPLATES = (
    "{}",
    "a photo of {}",
    "a photo of a {}",
    "a good photo of {}",
    "a close-up photo of {}",
    "a bright, detailed photo of {}",
)


def _templated_prompts(text):
    """Wrap a prompt string in each caption template (includes the bare prompt)."""
    return [tmpl.format(text) for tmpl in _PROMPT_TEMPLATES]


def _encode_text(model, tokenizer, text, device):
    tokens = tokenizer([text], padding=True, truncation=True, return_tensors="pt").to(device)
    return model.get_text_features(**tokens)  # [1, D]


def _encode_text_ensemble(model, tokenizer, text, device):
    """Encode the prompt through _PROMPT_TEMPLATES and average the L2-normalized
    embeddings into one robust target direction [1, D]."""
    prompts = _templated_prompts(text)
    tokens = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt").to(device)
    feats = F.normalize(model.get_text_features(**tokens), dim=-1)  # [T, D]
    return feats.mean(dim=0, keepdim=True)  # [1, D]


class DirectAscentSynthesisNode:
    """Generate an image by Direct Ascent Synthesis (multi-resolution CLIP gradient ascent)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "clip_model": (list(_CLIP_MODEL_MAP.keys()),),
                "width": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
                "iterations": ("INT", {"default": 500, "min": 1, "max": 5000}),
                "learning_rate": ("FLOAT", {"default": 0.03, "min": 0.0001, "max": 1.0, "step": 0.001}),
                "augmentation": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            },
            "optional": {
                "vae": ("VAE",),
                "clip_model_path": ("STRING", {"default": ""}),
                # More cutouts = smoother gradient, more coherent object, slower.
                "num_cutouts": ("INT", {"default": 16, "min": 1, "max": 64}),
                # How strongly to push away from the negative prompt.
                "negative_strength": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE", "LATENT")
    RETURN_NAMES = ("image", "latent")
    FUNCTION = "generate"
    CATEGORY = "SyntaxNodes/Generation"

    def image_to_latent(self, image, vae):
        """BHWC float[0,1] image -> {'samples': latent}. Zero fallback when vae is None."""
        b, h, w, c = image.shape
        if vae is None:
            print("[DirectAscentSynthesis] No VAE connected — returning a zero latent. "
                  "Connect the SD 1.5 VAE to feed the Feedback Sampler.")
            return {"samples": torch.zeros(b, 4, h // 8, w // 8)}
        return {"samples": vae.encode(image)}

    def generate(self, prompt, negative_prompt, clip_model, width, height,
                 iterations, learning_rate, augmentation, seed,
                 vae=None, clip_model_path="", num_cutouts=16, negative_strength=0.3):
        import comfy.model_management as mm  # lazy: keeps the module test-importable

        device = mm.get_torch_device()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # augment() uses CUDA RNG on GPU; seed it too

        # ComfyUI executes nodes inside torch.inference_mode(), which forbids autograd
        # entirely — tensors created under it are "inference tensors" that cannot be
        # backpropagated through, even with enable_grad(). DAS is an optimizer, so we
        # must exit inference_mode AND enable grad around everything that creates tensors
        # (including the CLIP load, so its cached weights are normal, backward-capable
        # tensors rather than inference tensors).
        with torch.inference_mode(False), torch.enable_grad():
            model, tokenizer = load_clip(clip_model, device, clip_model_path)
            # Ensemble the positive prompt over caption templates for a stronger,
            # more recognizable target; the negative stays a single plain encoding.
            target = _encode_text_ensemble(model, tokenizer, prompt, device)
            negative_target = (
                _encode_text(model, tokenizer, negative_prompt, device)
                if negative_prompt.strip() else None
            )

            # NOTE: do NOT wrap this in torch.no_grad(). DAS backpropagates the CLIP
            # score through the (frozen) image tower into the image parameters, so the
            # forward graph through CLIP must be retained even though CLIP weights are frozen.
            def embed_image(views):
                return model.get_image_features(pixel_values=preprocess_for_clip(views))

            # Cap the parameterization scale at 512 so non-power-of-two sizes (e.g. 768)
            # don't blow the top scale up to 1024x1024; the image still renders at width x height.
            max_res = min(max(width, height), 512)
            msi = MultiScaleImage(height=height, width=width, max_res=max_res).to(device)
            synthesize(
                msi, embed_image, target, negative_target=negative_target,
                iterations=iterations, learning_rate=learning_rate,
                augmentations=num_cutouts if augmentation else 1,
                neg_weight=negative_strength,
            )

            with torch.no_grad():
                rendered = msi.render().clamp(0.0, 1.0)  # [1,3,H,W]
            image = rendered.permute(0, 2, 3, 1).contiguous().cpu()  # BHWC for ComfyUI

        latent = self.image_to_latent(image, vae)
        return (image, latent)
