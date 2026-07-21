"""CPU, no-network unit tests for the DAS 3D Animation helpers (schedule parser + 3D warp)."""

import importlib.util
from pathlib import Path
import sys
import types

import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "_syntax_nodes_das_anim_tests"


def _load_anim_module():
    package = types.ModuleType(PACKAGE_NAME)
    package.__path__ = [str(ROOT)]
    sys.modules.setdefault(PACKAGE_NAME, package)
    module_name = f"{PACKAGE_NAME}.das_animation_node"
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "das_animation_node.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


anim = _load_anim_module()


# --- schedule parsing -------------------------------------------------------------

def test_parse_schedule_linear_interpolation():
    assert anim.parse_schedule("0:(0), 10:(10)", 11) == [float(i) for i in range(11)]


def test_parse_schedule_empty_uses_default():
    assert anim.parse_schedule("", 4, default=1.5) == [1.5, 1.5, 1.5, 1.5]
    assert anim.parse_schedule("   ", 3) == [0.0, 0.0, 0.0]


def test_parse_schedule_single_key_and_clamps_ends():
    assert anim.parse_schedule("0:(5)", 3) == [5.0, 5.0, 5.0]
    # A keyframe partway through: hold before the first key and after the last.
    sched = anim.parse_schedule("2:(4), 4:(8)", 6)
    assert sched[0] == 4.0 and sched[1] == 4.0 and sched[2] == 4.0
    assert sched[3] == 6.0 and sched[4] == 8.0 and sched[5] == 8.0


# --- 3D warp ----------------------------------------------------------------------

def test_euler_identity_is_identity_matrix():
    m = anim._euler_to_matrix((0.0, 0.0, 0.0), device="cpu")
    assert torch.allclose(m, torch.eye(3), atol=1e-6)


def test_warp_identity_returns_input():
    torch.manual_seed(0)
    img = torch.rand(1, 3, 32, 32)
    depth = torch.rand(1, 1, 32, 32)
    out = anim.warp_3d(img, depth, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert torch.allclose(out, img, atol=1e-4)


def test_warp_dolly_back_blacks_out_border_with_zeros_padding():
    img = torch.rand(1, 3, 32, 32) * 0.5 + 0.25  # interior in (0.25, 0.75)
    depth = torch.ones(1, 1, 32, 32)  # flat depth
    out = anim.warp_3d(img, depth, (0.0, 0.0, 3.0), (0.0, 0.0, 0.0),
                       depth_strength=1.0, padding_mode="zeros")
    assert out.shape == img.shape
    assert not torch.allclose(out, img)          # the camera move changed the frame
    border = torch.cat([out[..., 0, :].flatten(), out[..., -1, :].flatten()])
    assert float(border.min()) < 1e-3            # zeros padding -> revealed edge is black


def test_warp_reflection_padding_avoids_black():
    # The default reflection padding fills revealed regions with neighbor content, so the same
    # disoccluding move that blacks out under 'zeros' produces NO black under 'reflection'.
    img = torch.rand(1, 3, 32, 32) * 0.5 + 0.25  # interior stays >= 0.25
    depth = torch.ones(1, 1, 32, 32)
    out = anim.warp_3d(img, depth, (0.0, 0.0, 3.0), (0.0, 5.0, 0.0),
                       depth_strength=1.0, padding_mode="reflection")
    assert float(out.min()) > 0.1                # nothing went black
    assert not torch.allclose(out, img)


def test_warp_is_batchsafe_shape():
    img = torch.rand(1, 3, 24, 40)
    depth = torch.rand(1, 1, 24, 40)
    out = anim.warp_3d(img, depth, (1.0, -1.0, 0.0), (0.0, 5.0, 0.0))
    assert out.shape == (1, 3, 24, 40)


# --- node interface ---------------------------------------------------------------

def test_input_types_and_return():
    it = anim.DASAnimationNode.INPUT_TYPES()
    req = list(it["required"].keys())
    assert req == [
        "prompt", "num_frames", "first_frame_steps", "steps_per_frame",
        "learning_rate", "num_augmentations", "seed",
    ]
    for k in ["translation_x", "translation_y", "translation_z",
              "rotation_3d_x", "rotation_3d_y", "rotation_3d_z", "fov", "depth_strength"]:
        assert k in it["optional"]
    assert anim.DASAnimationNode.RETURN_TYPES == ("IMAGE",)
    assert anim.DASAnimationNode.CATEGORY == "SyntaxNodes/Animation"
