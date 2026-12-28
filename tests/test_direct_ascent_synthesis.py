"""CPU, no-network unit tests for the Direct Ascent Synthesis node (faithful v2)."""

import importlib.util
from pathlib import Path
import sys
import types

import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "_syntax_nodes_das_tests"


def _load_das_module():
    """Load direct_ascent_synthesis_node.py in isolation (no full-pack import)."""
    package = types.ModuleType(PACKAGE_NAME)
    package.__path__ = [str(ROOT)]
    sys.modules.setdefault(PACKAGE_NAME, package)
    module_name = f"{PACKAGE_NAME}.direct_ascent_synthesis_node"
    spec = importlib.util.spec_from_file_location(
        module_name, ROOT / "direct_ascent_synthesis_node.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


das = _load_das_module()


# --- Multi-scale parameterization -------------------------------------------------

def test_build_scales_all_integers_to_canvas():
    assert das.build_scales(336) == list(range(1, 337))
    assert das.build_scales(16) == list(range(1, 17))
    assert das.build_scales(1) == [1]


def test_multiscale_render_shape_and_range():
    msi = das.MultiScaleImage(canvas=16)
    img = msi.render()
    assert img.shape == (1, 3, 16, 16)
    assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0


def test_multiscale_scale_param_shapes():
    msi = das.MultiScaleImage(canvas=16)
    scales = das.build_scales(16)
    params = list(msi.parameters())
    assert len(params) == len(scales)
    for p, r in zip(params, scales):
        assert tuple(p.shape) == (1, 3, r, r)


def test_multiscale_zero_init_renders_flat_gray():
    # Zero-initialized perturbations => tanh(0)=0 => (0+1)/2 = 0.5 everywhere.
    msi = das.MultiScaleImage(canvas=16)
    img = msi.render()
    assert torch.allclose(img, torch.full_like(img, 0.5), atol=1e-5)


def test_multiscale_render_is_differentiable():
    msi = das.MultiScaleImage(canvas=16)
    msi.render().mean().backward()
    assert all(p.grad is not None for p in msi.parameters())


def test_multiscale_start_image_reproduced_at_zero_perturbation():
    # With a starting image and zero-init perturbations, render() returns that image (the
    # animation seed): the optimizer then recovers/refines from it.
    start = torch.rand(1, 3, 16, 16).clamp(0.02, 0.98)
    msi = das.MultiScaleImage(canvas=16, start_image=start)
    assert torch.allclose(msi.render(), start, atol=1e-4)


# --- Augmentation (shift + noise + center-crop) -----------------------------------

def test_augment_returns_count_views_of_crop_size():
    torch.manual_seed(0)
    img = torch.rand(1, 3, 16, 16)
    views = das.make_augmentations(img, count=4, jitter=2, noise=0.1, crop=8)
    assert views.shape == (4, 3, 8, 8)
    assert float(views.min()) >= 0.0 and float(views.max()) <= 1.0


def test_augment_no_jitter_no_noise_is_exact_center_crop():
    img = torch.rand(1, 3, 16, 16)
    views = das.make_augmentations(img, count=1, jitter=0, noise=0.0, crop=8)
    expected = img[:, :, 4:12, 4:12]  # (16-8)//2 = 4
    assert torch.allclose(views, expected)


def test_augment_is_differentiable():
    img = torch.rand(1, 3, 16, 16, requires_grad=True)
    das.make_augmentations(img, count=3, jitter=2, noise=0.1, crop=8).mean().backward()
    assert img.grad is not None


# --- CLIP normalization + adapter dispatch (no network) ---------------------------

def test_normalize_applies_clip_stats_and_preserves_dtype():
    img = torch.full((1, 3, 4, 4), 0.5)
    out = das._normalize(img, das._CLIP_MEAN, das._CLIP_STD)
    for c in range(3):
        expected = (0.5 - das._CLIP_MEAN[c]) / das._CLIP_STD[c]
        assert abs(float(out[0, c].mean()) - expected) < 1e-4
    assert out.dtype == img.dtype


class _FakeModel:
    """Stands in for a CLIP model: image feature = mean color; text feature = fixed."""
    def __init__(self, kind):
        self.kind = kind
    def encode_image(self, x):          # open_clip path
        return x.mean(dim=[2, 3])
    def get_image_features(self, pixel_values):  # hf path
        return pixel_values.mean(dim=[2, 3])
    def encode_text(self, tokens):
        return torch.ones(tokens.shape[0], 3)
    def get_text_features(self, **kw):
        return torch.ones(len(kw["_texts"]), 3)


def test_adapter_open_clip_dispatch():
    def tokenizer(texts):
        return torch.zeros(len(texts), 5)  # [T, seq]
    a = das._ClipAdapter("open_clip", _FakeModel("open_clip"), tokenizer, device="cpu")
    feats = a.encode_image(torch.rand(2, 3, 8, 8))
    assert feats.shape == (2, 3)
    assert a.encode_text(["cat", "dog"]).shape == (2, 3)


# --- Objective + SGD loop with fake adapters --------------------------------------

class _FakeAdapter:
    """Image embedding = mean RGB of each view; text embedding = one row per prompt."""
    def __init__(self, text_vec):
        self._text_vec = text_vec
    def encode_image(self, images):
        return images.mean(dim=[2, 3])  # [N, 3]
    def encode_text(self, texts):
        return torch.stack([torch.tensor(self._text_vec, dtype=torch.float32) for _ in texts])


def test_synthesize_increases_similarity_to_target():
    torch.manual_seed(0)
    adapters = [_FakeAdapter([1.0, 0.0, 0.0])]  # target = red
    target = torch.tensor([[1.0, 0.0, 0.0]])

    def score(msi):
        emb = torch.nn.functional.normalize(
            adapters[0].encode_image(das.make_augmentations(msi.render(), 2, jitter=1, noise=0.0, crop=8)),
            dim=-1,
        )
        t = torch.nn.functional.normalize(target, dim=-1)
        return (emb @ t.t()).mean().item()

    msi = das.MultiScaleImage(canvas=16)
    before = score(msi)
    das.synthesize(msi, adapters, [(1.0, "red")], steps=40, learning_rate=0.5,
                   num_augmentations=2, crop=8, jitter=1, noise=0.0)
    after = score(msi)
    assert after > before + 0.05


def test_synthesize_calls_on_step_each_step():
    seen = []
    adapters = [_FakeAdapter([1.0, 0.0, 0.0])]
    msi = das.MultiScaleImage(canvas=16)
    das.synthesize(msi, adapters, [(1.0, "red")], steps=5, learning_rate=0.2,
                   num_augmentations=2, crop=8, jitter=1, noise=0.0,
                   on_step=lambda step, img: seen.append((step, tuple(img.shape))))
    assert [s for s, _ in seen] == [0, 1, 2, 3, 4]
    assert all(shape == (1, 3, 16, 16) for _, shape in seen)


def test_optimization_survives_comfyui_inference_mode():
    # ComfyUI runs nodes inside torch.inference_mode(); the node exits it via
    # torch.inference_mode(False) + enable_grad. Reproduce that and confirm backward works.
    adapters = [_FakeAdapter([1.0, 0.0, 0.0])]
    with torch.inference_mode():
        with torch.inference_mode(False), torch.enable_grad():
            msi = das.MultiScaleImage(canvas=16)
            das.synthesize(msi, adapters, [(1.0, "red")], steps=3, learning_rate=0.2,
                           num_augmentations=2, crop=8, jitter=1, noise=0.0)
            rendered = msi.render()
    assert rendered.shape == (1, 3, 16, 16)


# --- Node class -------------------------------------------------------------------

def test_input_types_structure():
    it = das.DirectAscentSynthesisNode.INPUT_TYPES()
    keys = list(it["required"].keys())
    assert keys == [
        "prompt", "negative_prompt", "width", "height",
        "steps", "learning_rate", "num_augmentations", "seed",
    ]
    assert set(it["optional"].keys()) == {
        "vae", "style_prompt", "negative_strength", "jitter", "noise", "preview_every",
    }
    assert das.DirectAscentSynthesisNode.RETURN_TYPES == ("IMAGE", "LATENT")
    assert das.DirectAscentSynthesisNode.RETURN_NAMES == ("image", "latent")


def test_image_to_latent_zero_fallback_without_vae():
    node = das.DirectAscentSynthesisNode()
    latent = node.image_to_latent(torch.rand(1, 64, 48, 3), vae=None)
    assert latent["samples"].shape == (1, 4, 8, 6)
    assert torch.count_nonzero(latent["samples"]) == 0


def test_image_to_latent_uses_vae_when_present():
    class FakeVAE:
        def encode(self, bhwc):
            b, h, w, c = bhwc.shape
            return torch.ones(b, 4, h // 8, w // 8)

    node = das.DirectAscentSynthesisNode()
    latent = node.image_to_latent(torch.rand(1, 64, 48, 3), vae=FakeVAE())
    assert latent["samples"].shape == (1, 4, 8, 6)
    assert torch.count_nonzero(latent["samples"]) > 0


def test_tensor_to_pil_produces_rgb_image():
    pil = das._tensor_to_pil(torch.rand(1, 3, 12, 10))
    assert pil.mode == "RGB"
    assert pil.size == (10, 12)  # PIL size is (width, height)
