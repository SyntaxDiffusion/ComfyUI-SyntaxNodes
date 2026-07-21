"""Direct Ascent Synthesis (standalone) — faithful multi-resolution CLIP synthesis.

Generates an image with NO diffusion model: it parameterizes the image as a sum of
learnable per-scale tensors (1x1 .. 336x336), maps that to pixels with a tanh, and runs
SGD gradient ascent to maximize a CLIP cosine-similarity score against the prompt. An
ensemble of independent ViT-B CLIP models (loaded via transformers/HuggingFace) averages
out each model's adversarial directions, which is what makes the images coherent. This
mirrors the official implementation (Fort, "Direct Ascent Synthesis", arXiv:2502.07753).

Heavy imports (transformers, comfy, PIL) are lazy so the pure-torch synthesis
math is CPU-unit-testable with no network, and an import failure disables only this node.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# OpenAI/OpenCLIP share these normalization constants for all the ViT-B/32 weights we use.
_CLIP_MEAN = (0.48145466, 0.45782750, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_CLIP_RES = 224
# Synthesis canvas: 224 + 2*56, so a +/-56px jitter still center-crops to a full 224 view.
_CANVAS = 336


def build_scales(canvas=_CANVAS):
    """Every integer resolution from 1..canvas (the official DAS multi-scale decomposition)."""
    return list(range(1, int(canvas) + 1))


class MultiScaleImage(nn.Module):
    """Image = (tanh(sum_r upsample(P_r)) + 1)/2, with P_r a [1,3,r,r] tensor init at 0.

    Zero init means the image starts as flat gray (tanh(0)->0.5) and forms from there, and
    the multi-resolution sum is DAS's implicit prior that yields coherent (non-adversarial)
    images. Upsampling is bicubic (nearest for the 1x1 scale)."""

    def __init__(self, canvas=_CANVAS, start_image=None):
        super().__init__()
        self.canvas = int(canvas)
        self.scales = build_scales(self.canvas)
        self.layers = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, 3, r, r)) for r in self.scales]
        )
        # Fixed pre-tanh base the optimized perturbations are added on top of. Gray (0) for a
        # fresh generation; for animation it's arctanh of a warped previous frame, so the
        # optimizer refines/recovers from that image (regrowing blank areas) instead of from
        # gray. Matches the official raw_to_real_image(start + perturbation) mechanism.
        if start_image is None:
            start_raw = torch.zeros(1, 3, self.canvas, self.canvas)
        else:
            clamped = start_image.detach().clamp(1e-4, 1.0 - 1e-4)
            start_raw = torch.atanh(2.0 * clamped - 1.0)
        self.register_buffer("start_raw", start_raw)

    def render(self):
        """Return the synthesized image as [1, 3, canvas, canvas] in [0, 1]."""
        acc = self.start_raw
        for r, layer in zip(self.scales, self.layers):
            if r == 1:
                up = F.interpolate(layer, size=(self.canvas, self.canvas), mode="nearest")
            else:
                up = F.interpolate(
                    layer, size=(self.canvas, self.canvas), mode="bicubic", align_corners=False
                )
            acc = acc + up
        return (torch.tanh(acc) + 1.0) / 2.0


def make_augmentations(image, count, jitter=56, noise=0.2, crop=_CLIP_RES):
    """Return `count` CLIP-sized views via the official DAS augmentation: an integer x/y
    roll in [-jitter, jitter], a center-crop of the canvas down to `crop`, plus uniform
    additive noise. Differentiable (roll + slice + add), output [count, 3, crop, crop] in
    [0, 1]. No resized-crops and no flips, by design — the multi-scale prior + CLIP
    ensemble do the regularizing."""
    assert count >= 1, "count must be >= 1"
    _, _, h, w = image.shape
    off_h = (h - crop) // 2
    off_w = (w - crop) // 2
    views = []
    for _ in range(count):
        if jitter > 0:
            sh = int(torch.randint(-jitter, jitter + 1, (1,)).item())
            sw = int(torch.randint(-jitter, jitter + 1, (1,)).item())
            rolled = torch.roll(image, shifts=(sh, sw), dims=(-2, -1))
        else:
            rolled = image
        view = rolled[:, :, off_h:off_h + crop, off_w:off_w + crop]
        if noise > 0:
            view = view + torch.rand_like(view) * noise
        views.append(view)
    return torch.cat(views, dim=0).clamp(0.0, 1.0)


def _normalize(images, mean, std):
    """Differentiable CLIP normalization of [N,3,H,W] images in [0,1]."""
    m = torch.tensor(mean, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    return (images - m) / s


class _ClipAdapter:
    """Unifies an open_clip model and a transformers CLIP model behind one interface:
    encode_image([N,3,224,224] in [0,1]) and encode_text([str]) -> feature tensors. The
    adapter applies CLIP normalization itself so callers pass raw [0,1] images."""

    def __init__(self, kind, model, tokenizer, device, mean=_CLIP_MEAN, std=_CLIP_STD):
        self.kind = kind  # "open_clip" or "hf"
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.mean = mean
        self.std = std

    def encode_image(self, images):
        x = _normalize(images.clamp(0.0, 1.0), self.mean, self.std)
        if self.kind == "open_clip":
            return self.model.encode_image(x)
        return self.model.get_image_features(pixel_values=x)

    def encode_text(self, texts):
        if self.kind == "open_clip":
            tokens = self.tokenizer(list(texts)).to(self.device)
            return self.model.encode_text(tokens)
        tokens = self.tokenizer(
            list(texts), padding=True, truncation=True, return_tensors="pt"
        ).to(self.device)
        return self.model.get_text_features(**tokens)


_ENSEMBLE_CACHE = {}
# Independent CLIP models for the ensemble. Averaging gradients across independently-trained
# CLIPs (different orgs, training sets, and scales) cancels each one's adversarial directions
# — the key to coherent DAS output. These are commonly already cached by ComfyUI/diffusion
# workflows, so the ensemble typically works fully offline. transformers loads the OpenAI
# CLIPModel repos; open_clip loads the LAION model (its repo is open_clip-format). The loader
# is resilient — it keeps whichever subset actually loads.
_CLIP_HF_REPOS = ("openai/clip-vit-large-patch14", "openai/clip-vit-base-patch32")
_CLIP_OPEN_CLIP_SPECS = (("ViT-H-14", "laion2b_s32b_b79k"),)


def load_clip_ensemble(device):
    """Lazily load and cache the frozen CLIP ensemble for `device`.

    Resilient: each model is loaded independently and failures are skipped, so one
    unreachable/unloadable model doesn't kill the node. Raises only if NONE load. Quality is
    best with the full ensemble; a single model still works but is more prone to CLIP
    artifacts.

    NOTE: this cache lives outside ComfyUI's model_management VRAM system, so the CLIP models
    stay resident and are not auto-offloaded."""
    key = str(device)
    if key in _ENSEMBLE_CACHE:
        return _ENSEMBLE_CACHE[key]

    adapters = []
    errors = []

    try:
        from transformers import CLIPModel, CLIPTokenizer
        for repo in _CLIP_HF_REPOS:
            try:
                model = CLIPModel.from_pretrained(repo).to(device).eval()
                tokenizer = CLIPTokenizer.from_pretrained(repo)
                for p in model.parameters():
                    p.requires_grad_(False)
                adapters.append(_ClipAdapter("hf", model, tokenizer, device))
            except Exception as exc:  # noqa: BLE001 - skip this model, keep the rest
                errors.append(f"transformers {repo}: {exc}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"transformers unavailable: {exc}")

    try:
        import open_clip
        for arch, pretrained in _CLIP_OPEN_CLIP_SPECS:
            try:
                model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
                model = model.to(device).eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                adapters.append(_ClipAdapter("open_clip", model, open_clip.get_tokenizer(arch), device))
            except Exception as exc:  # noqa: BLE001 - skip this model, keep the rest
                errors.append(f"open_clip {arch}/{pretrained}: {exc}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"open_clip unavailable: {exc}")

    if not adapters:
        raise RuntimeError(
            "Failed to load any CLIP model for the ensemble. Tried:\n  "
            + "\n  ".join(errors)
            + "\nEnsure the weights are cached, or that the first-run download can reach "
              "huggingface.co (check firewall / proxy / SSL certificates)."
        )
    if errors:
        print(
            f"[DirectAscentSynthesis] Loaded {len(adapters)} CLIP model(s) for the ensemble; "
            f"some could not be loaded (quality is best with the full ensemble). Details: {errors}"
        )
    _ENSEMBLE_CACHE[key] = adapters
    return adapters


def synthesize(msi, adapters, targets, steps=150, learning_rate=0.2,
               num_augmentations=32, crop=_CLIP_RES, jitter=56, noise=0.2, on_step=None):
    """SGD gradient ascent on the DAS objective, mutating msi's parameters in place.

    adapters: list of objects exposing encode_image([N,3,crop,crop] in [0,1]) -> [N,D] and
              encode_text([str]) -> [T,D] (the frozen CLIP ensemble).
    targets:  list of (weight, text). Positive weights attract, negative weights repel.
    on_step:  optional callable (step_index, rendered_image[1,3,canvas,canvas]) for previews.

    Loss = -sum_over_models mean( (norm(img_emb) @ norm(text_emb).T) * weights ). Gradients
    from all models accumulate into one SGD step (constant LR), matching official DAS."""
    optimizer = torch.optim.SGD(msi.parameters(), lr=learning_rate)
    weights = torch.tensor([float(w) for w, _ in targets])
    texts = [t for _, t in targets]
    # Run the (frozen) CLIP forward in bf16 on CUDA — huge speedup on modern GPUs' tensor
    # cores at no meaningful quality cost. bf16 activations also halve memory, so we can
    # render once and back-prop the whole ensemble's summed loss in one pass.
    device_type = "cuda" if any(p.is_cuda for p in msi.parameters()) else "cpu"
    use_amp = device_type == "cuda"

    # Text embeddings are constant across steps; encode once, without building a graph.
    text_feats = []
    with torch.no_grad(), torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_amp):
        for adapter in adapters:
            text_feats.append(F.normalize(adapter.encode_text(texts).float(), dim=-1))  # [T, D]

    for step in range(steps):
        optimizer.zero_grad()
        image = msi.render()  # [1, 3, canvas, canvas], fp32
        total_loss = 0.0
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_amp):
            for adapter, tf in zip(adapters, text_feats):
                views = make_augmentations(image, num_augmentations, jitter=jitter, noise=noise, crop=crop)
                emb = F.normalize(adapter.encode_image(views).float(), dim=-1)  # [N, D]
                scores = emb @ tf.t()  # [N, T]
                w = weights.to(scores.device, scores.dtype).view(1, -1)
                total_loss = total_loss - (scores * w).mean()
        total_loss.backward()
        optimizer.step()
        if on_step is not None:
            on_step(step, image.detach())
    return msi


def _tensor_to_pil(image):
    """Convert a [1,3,H,W] float image in [0,1] to a PIL RGB image (for live previews)."""
    from PIL import Image

    arr = (
        image[0].clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        .permute(1, 2, 0).contiguous().cpu().numpy()
    )
    return Image.fromarray(arr)


class DirectAscentSynthesisNode:
    """Standalone Direct Ascent Synthesis generator (multi-resolution CLIP gradient ascent)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
                "steps": ("INT", {"default": 150, "min": 1, "max": 2000}),
                "learning_rate": ("FLOAT", {"default": 0.2, "min": 0.001, "max": 2.0, "step": 0.005}),
                "num_augmentations": ("INT", {"default": 16, "min": 1, "max": 128}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            },
            "optional": {
                "vae": ("VAE",),
                "style_prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_strength": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 2.0, "step": 0.05}),
                "jitter": ("INT", {"default": 56, "min": 0, "max": 112}),
                "noise": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01}),
                "preview_every": ("INT", {"default": 10, "min": 0, "max": 100}),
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
            return {"samples": torch.zeros(b, 4, h // 8, w // 8)}
        return {"samples": vae.encode(image)}

    def generate(self, prompt, negative_prompt, width, height, steps, learning_rate,
                 num_augmentations, seed, vae=None, style_prompt="", negative_strength=0.3,
                 jitter=56, noise=0.2, preview_every=10):
        import comfy.model_management as mm  # lazy: keeps the module test-importable
        import comfy.utils

        device = mm.get_torch_device()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        # Weighted target list: subject attracts, optional style attracts weakly, negative repels.
        targets = [(1.0, prompt)]
        if style_prompt.strip():
            targets.append((0.3, style_prompt))
        if negative_prompt.strip():
            targets.append((-abs(negative_strength), negative_prompt))

        pbar = comfy.utils.ProgressBar(steps)

        def on_step(step, image_canvas):
            preview = None
            if preview_every > 0 and (step % preview_every == 0 or step == steps - 1):
                preview = ("JPEG", _tensor_to_pil(image_canvas), 512)
            # One call drives both the node progress bar and the live preview image.
            pbar.update_absolute(step + 1, steps, preview)

        # ComfyUI runs nodes inside torch.inference_mode(), which forbids autograd. DAS is an
        # optimizer, so exit inference_mode AND enable grad around everything that creates
        # tensors (incl. the CLIP load, so its cached weights are backward-capable).
        with torch.inference_mode(False), torch.enable_grad():
            adapters = load_clip_ensemble(device)
            msi = MultiScaleImage(canvas=_CANVAS).to(device)
            synthesize(
                msi, adapters, targets, steps=steps, learning_rate=learning_rate,
                num_augmentations=num_augmentations, crop=_CLIP_RES,
                jitter=jitter, noise=noise, on_step=on_step,
            )
            with torch.no_grad():
                render = msi.render().clamp(0.0, 1.0)  # [1,3,canvas,canvas]
                out = F.interpolate(
                    render, size=(height, width), mode="bicubic", align_corners=False
                ).clamp(0.0, 1.0)
            image = out.permute(0, 2, 3, 1).contiguous().cpu()  # BHWC for ComfyUI

        latent = self.image_to_latent(image, vae)
        return (image, latent)
