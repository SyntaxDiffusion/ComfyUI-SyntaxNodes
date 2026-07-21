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
