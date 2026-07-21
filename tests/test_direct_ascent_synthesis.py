"""CPU, no-network unit tests for the Direct Ascent Synthesis node."""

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


def test_build_scales_powers_of_two_up_to_max():
    assert das.build_scales(512) == [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    # Non-power-of-two rounds UP to the next power of two.
    assert das.build_scales(300)[-1] == 512
    assert das.build_scales(1) == [1]


def test_multiscale_render_shape_and_range():
    torch.manual_seed(0)
    msi = das.MultiScaleImage(height=64, width=48, max_res=64)
    img = msi.render()
    assert img.shape == (1, 3, 64, 48)
    assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0


def test_multiscale_scale_param_shapes():
    msi = das.MultiScaleImage(height=64, width=64, max_res=64)
    scales = das.build_scales(64)
    params = list(msi.parameters())
    assert len(params) == len(scales)
    for p, r in zip(params, scales):
        assert tuple(p.shape) == (1, 3, r, r)


def test_multiscale_render_is_deterministic_with_seed():
    torch.manual_seed(123)
    a = das.MultiScaleImage(height=32, width=32, max_res=32).render()
    torch.manual_seed(123)
    b = das.MultiScaleImage(height=32, width=32, max_res=32).render()
    assert torch.allclose(a, b)


def test_render_is_differentiable():
    msi = das.MultiScaleImage(height=32, width=32, max_res=32)
    loss = msi.render().mean()
    loss.backward()
    assert all(p.grad is not None for p in msi.parameters())


def test_preprocess_for_clip_shape_and_grad():
    img = torch.rand(1, 3, 100, 80, requires_grad=True)
    out = das.preprocess_for_clip(img)
    assert out.shape == (1, 3, das._CLIP_RES, das._CLIP_RES)
    out.mean().backward()
    assert img.grad is not None  # gradient flows through resize + normalize


def test_preprocess_applies_clip_normalization():
    # A mid-gray image maps to (0.5 - mean) / std per channel.
    img = torch.full((1, 3, 8, 8), 0.5)
    out = das.preprocess_for_clip(img)
    for c in range(3):
        expected = (0.5 - das._CLIP_MEAN[c]) / das._CLIP_STD[c]
        assert abs(float(out[0, c].mean()) - expected) < 1e-4


def test_augment_returns_k_views_of_clip_size():
    torch.manual_seed(0)
    img = torch.rand(1, 3, 64, 64)
    views = das.augment(img, k=4)
    assert views.shape == (4, 3, das._CLIP_RES, das._CLIP_RES)
    assert float(views.min()) >= 0.0 and float(views.max()) <= 1.0


def test_augment_is_differentiable():
    img = torch.rand(1, 3, 64, 64, requires_grad=True)
    views = das.augment(img, k=3)
    views.mean().backward()
    assert img.grad is not None  # crops + flips keep gradients flowing


def test_synthesize_increases_similarity_to_target():
    torch.manual_seed(0)
    # Fake CLIP: embed = mean color of each view (3-dim). Target = pure red.
    def embed_image(views):
        return views.mean(dim=[2, 3])  # [N, 3]

    target = torch.tensor([[1.0, 0.0, 0.0]])

    def score(msi):
        emb = embed_image(das.augment(msi.render(), k=2))
        emb = torch.nn.functional.normalize(emb, dim=-1)
        t = torch.nn.functional.normalize(target, dim=-1)
        return (emb @ t.t()).mean().item()

    msi = das.MultiScaleImage(height=32, width=32, max_res=32)
    before = score(msi)
    das.synthesize(
        msi, embed_image, target, negative_target=None,
        iterations=40, learning_rate=0.1, augmentations=2, neg_weight=0.3,
    )
    after = score(msi)
    assert after > before + 0.05  # optimization measurably improves the objective


def test_optimization_survives_comfyui_inference_mode():
    # ComfyUI runs nodes inside torch.inference_mode(), under which tensors cannot be
    # backpropagated. The node exits it via `torch.inference_mode(False)` + enable_grad.
    # This test reproduces that outer context and confirms the DAS optimization path
    # (render -> augment -> embed -> loss -> backward) still works when wrapped that way.
    def embed_image(views):
        return views.mean(dim=[2, 3])  # [N, 3]

    target = torch.tensor([[1.0, 0.0, 0.0]])

    with torch.inference_mode():
        # Without the inner `inference_mode(False)` this would raise
        # "element 0 of tensors does not require grad and does not have a grad_fn".
        with torch.inference_mode(False), torch.enable_grad():
            msi = das.MultiScaleImage(height=32, width=32, max_res=32)
            das.synthesize(
                msi, embed_image, target, negative_target=None,
                iterations=5, learning_rate=0.1, augmentations=2, neg_weight=0.3,
            )
            rendered = msi.render()
    assert rendered.shape == (1, 3, 32, 32)


def test_input_types_structure():
    it = das.DirectAscentSynthesisNode.INPUT_TYPES()
    req = it["required"]
    # Required order is append-only; assert the known prefix.
    keys = list(req.keys())
    assert keys[:9] == [
        "prompt", "negative_prompt", "clip_model", "width", "height",
        "iterations", "learning_rate", "augmentation", "seed",
    ]
    assert set(it["optional"].keys()) == {
        "vae", "clip_model_path", "num_cutouts", "negative_strength",
    }
    assert das.DirectAscentSynthesisNode.RETURN_TYPES == ("IMAGE", "LATENT")
    assert das.DirectAscentSynthesisNode.RETURN_NAMES == ("image", "latent")


def test_templated_prompts_include_bare_and_captioned():
    prompts = das._templated_prompts("red apple")
    assert "red apple" in prompts  # the bare "{}" template
    assert "a photo of red apple" in prompts
    assert all("red apple" in p for p in prompts)
    assert len(prompts) == len(das._PROMPT_TEMPLATES)


def test_image_to_latent_zero_fallback_without_vae():
    node = das.DirectAscentSynthesisNode()
    image = torch.rand(1, 64, 48, 3)  # BHWC
    latent = node.image_to_latent(image, vae=None)
    # SD 1.5 latents are 4-channel at 1/8 resolution.
    assert latent["samples"].shape == (1, 4, 8, 6)
    assert torch.count_nonzero(latent["samples"]) == 0


def test_image_to_latent_uses_vae_when_present():
    class FakeVAE:
        def encode(self, bhwc):
            b, h, w, c = bhwc.shape
            return torch.ones(b, 4, h // 8, w // 8)

    node = das.DirectAscentSynthesisNode()
    image = torch.rand(1, 64, 48, 3)
    latent = node.image_to_latent(image, vae=FakeVAE())
    assert latent["samples"].shape == (1, 4, 8, 6)
    assert torch.count_nonzero(latent["samples"]) > 0
