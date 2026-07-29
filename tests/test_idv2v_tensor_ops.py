"""Unit tests for idv2v/tensor_ops.py - pure tensor math, no ComfyUI required."""

import importlib.util
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]


def _load_tensor_ops():
    module_name = "_idv2v_tensor_ops_under_test"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "idv2v" / "tensor_ops.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


ops = _load_tensor_ops()


# ---------------------------------------------------------------- i2v mask

def test_i2v_mask_shape_and_values_81_frames():
    msk = ops.build_i2v_mask(81, 12, 20)
    assert msk.shape == (1, 4, 21, 12, 20)  # T_lat = (81-1)//4 + 1 = 21
    # first latent frame: all 4 channels all ones (frame 0 repeated 4x fills group 0)
    assert torch.all(msk[:, :, 0] == 1.0)
    # every other latent frame all zeros
    assert torch.all(msk[:, :, 1:] == 0.0)


def test_i2v_mask_rejects_non_4k_plus_1():
    with pytest.raises(ValueError):
        ops.build_i2v_mask(80, 8, 8)


def test_comfy_concat_mask_equivalent_to_diffsynth_packing():
    """core WAN21.concat_cond does (1 - mask) then repeats 1ch -> 4ch;
    the result must equal the diffsynth-packed model-level mask."""
    node_mask = ops.build_comfy_concat_mask(81, 12, 20)
    assert node_mask.shape == (1, 1, 21, 12, 20)
    assert torch.all(node_mask[:, :, 0] == 0.0)
    assert torch.all(node_mask[:, :, 1:] == 1.0)

    model_mask = (1.0 - node_mask).repeat(1, 4, 1, 1, 1)  # what concat_cond builds
    assert torch.equal(model_mask, ops.build_i2v_mask(81, 12, 20))


# --------------------------------------------------------------- svi stack

def test_svi_stack_full_ref_padding():
    first = torch.rand(16, 24, 3)
    ref = torch.rand(16, 24, 3)
    stack = ops.build_svi_pixel_stack(first, ref, 9, ref_pad_num=-1)
    assert stack.shape == (9, 16, 24, 3)
    assert torch.equal(stack[0], first)
    for t in range(1, 9):
        assert torch.equal(stack[t], ref)


def test_svi_stack_zeros_mode_is_mid_gray_in_comfy_space():
    first = torch.rand(1, 16, 24, 3)  # batched input also accepted
    ref = torch.rand(1, 16, 24, 3)
    stack = ops.build_svi_pixel_stack(first, ref, 9, ref_pad_num=0)
    assert torch.equal(stack[0], first[0])
    # zero in [-1,1] diffsynth space == 0.5 in 0..1 comfy IMAGE space
    assert torch.all(stack[1:] == 0.5)


def test_svi_stack_rejects_bad_ref_pad_num():
    frame = torch.rand(8, 8, 3)
    with pytest.raises(ValueError):
        ops.build_svi_pixel_stack(frame, frame, 9, ref_pad_num=3)


# --------------------------------------------------------------- vace mask

def test_vace_mask_latent_shape():
    mask = torch.ones(81, 64, 64)
    out = ops.build_vace_mask_latent(mask)
    assert out.shape == (64, 21, 8, 8)
    assert torch.all(out == 1.0)


def test_vace_mask_latent_pixel_shuffle_indexing_and_value_preservation():
    """channel (i*8+j) at spatial (hh, ww) must carry pixel (hh*8+i, ww*8+j)."""
    torch.manual_seed(0)
    mask = torch.rand(1, 16, 24)  # T=1 -> T_lat=1, temporal interp is identity
    out = ops.build_vace_mask_latent(mask)
    assert out.shape == (64, 1, 2, 3)
    for hh in range(2):
        for ww in range(3):
            for i in range(8):
                for j in range(8):
                    assert out[i * 8 + j, 0, hh, ww] == mask[0, hh * 8 + i, ww * 8 + j]


def test_vace_mask_latent_mixed_values_survive_shuffle():
    mask = torch.zeros(81, 16, 16)
    mask[40] = 1.0  # one fully-white pixel frame
    out = ops.build_vace_mask_latent(mask)
    # only 0s and 1s exist before nearest-exact interpolation, so after too
    assert set(out.unique().tolist()) <= {0.0, 1.0}


def test_vace_mask_latent_rejects_bad_shapes():
    with pytest.raises(ValueError):
        ops.build_vace_mask_latent(torch.ones(81, 15, 16))  # H not divisible by 8
    with pytest.raises(ValueError):
        ops.build_vace_mask_latent(torch.ones(81, 16, 16, 1))  # wrong ndim


# ------------------------------------------------------------ keyframe mask

def test_keyframe_mask_white_everywhere_black_at_keyframes():
    mask = ops.build_keyframe_mask(81, [20, 40], 4, 6)
    assert mask.shape == (81, 4, 6)
    assert torch.all(mask[20] == 0.0)
    assert torch.all(mask[40] == 0.0)
    keep = torch.ones(81, dtype=torch.bool)
    keep[[20, 40]] = False
    assert torch.all(mask[keep] == 1.0)


def test_keyframe_mask_rejects_frame_zero_and_out_of_range():
    with pytest.raises(ValueError):
        ops.build_keyframe_mask(81, [0], 4, 4)  # frame 0 belongs to the I2V anchor
    with pytest.raises(ValueError):
        ops.build_keyframe_mask(81, [81], 4, 4)


# ------------------------------------------------------------ clip schedule

def test_clip_schedule_verified_222_81_example():
    assert ops.compute_clip_schedule(222, 81) == [(0, 81), (80, 161), (141, 222)]


def test_clip_schedule_single_clip_cases():
    assert ops.compute_clip_schedule(81, 81) == [(0, 81)]
    assert ops.compute_clip_schedule(50, 81) == [(0, 50)]


def test_clip_schedule_exact_two_clips_with_one_frame_overlap():
    assert ops.compute_clip_schedule(161, 81) == [(0, 81), (80, 161)]


def test_clip_schedule_last_clip_anchored_at_tail():
    clips = ops.compute_clip_schedule(200, 81)
    assert clips[0] == (0, 81)
    assert clips[-1] == (200 - 81, 200)
    # every clip is exactly frames_per_clip long and clips cover [0, total)
    for s, e in clips:
        assert e - s == 81
    covered = set()
    for s, e in clips:
        covered.update(range(s, e))
    assert covered == set(range(200))
