"""Tests for the ID-V2V preprocessing + long-video utility nodes.

Runs WITHOUT ComfyUI: comfy is stubbed and the single node file is loaded
via importlib (same pattern as tests/test_feedback_sampler.py).
"""

import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "_syntax_nodes_idv2v_prep_tests"

IDV2V_GRAY = 127 / 255.0


def _load_module():
    """Load idv2v_prep_nodes.py without importing every node in the pack."""
    package = types.ModuleType(PACKAGE_NAME)
    package.__path__ = [str(ROOT)]
    sys.modules.setdefault(PACKAGE_NAME, package)

    if "comfy" not in sys.modules:
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        utils = types.ModuleType("comfy.utils")

        class ProgressBar:
            def __init__(self, total):
                self.total = total

            def update_absolute(self, value, total=None, preview=None):
                pass

            def update(self, value=1):
                pass

        utils.ProgressBar = ProgressBar
        comfy.utils = utils
        sys.modules["comfy"] = comfy
        sys.modules["comfy.utils"] = utils
    sys.modules.setdefault("nodes", types.ModuleType("nodes"))

    module_name = f"{PACKAGE_NAME}.idv2v_prep_nodes"
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "idv2v_prep_nodes.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


MOD = _load_module()


# =============================================================================
# Foreground on gray (orig_pixel.py recipe)
# =============================================================================

def test_background_is_exactly_idv2v_gray_127():
    images = torch.rand(2, 8, 8, 3)
    mask = torch.zeros(2, 8, 8)  # no foreground at all

    out, _ = MOD.IDV2VForegroundOnGray().process(images, mask)

    assert out.shape == images.shape
    assert torch.all(out == IDV2V_GRAY)


def test_foreground_pixels_are_kept_bit_exact_and_blend_is_binary():
    torch.manual_seed(0)
    images = torch.rand(1, 8, 8, 3)
    mask = torch.zeros(1, 8, 8)
    mask[0, 2:5, 3:6] = 1.0

    out, out_mask = MOD.IDV2VForegroundOnGray().process(images, mask)

    fg = mask[0].bool()
    # Inside the mask: source pixels, bit exact (mask is hard binary, no feather).
    assert torch.equal(out[0][fg], images[0][fg])
    # Outside: exactly gray 127/255.
    assert torch.all(out[0][~fg] == IDV2V_GRAY)
    # Returned mask is binary.
    assert set(out_mask.unique().tolist()) <= {0.0, 1.0}


def test_threshold_matches_sam3_binarization():
    images = torch.ones(1, 4, 4, 3) * 0.75
    mask = torch.full((1, 4, 4), 0.4)  # below 0.5 -> background everywhere

    out, _ = MOD.IDV2VForegroundOnGray().process(images, mask)
    assert torch.all(out == IDV2V_GRAY)

    out, _ = MOD.IDV2VForegroundOnGray().process(images, mask, threshold=0.3)
    assert torch.all(out == 0.75)


def test_single_mask_broadcasts_to_whole_batch():
    images = torch.rand(4, 6, 6, 3)
    mask = torch.zeros(1, 6, 6)
    mask[0, :3, :] = 1.0

    out, out_mask = MOD.IDV2VForegroundOnGray().process(images, mask)

    assert out.shape == images.shape
    assert out_mask.shape == (4, 6, 6)
    for i in range(4):
        assert torch.equal(out[i, :3], images[i, :3])
        assert torch.all(out[i, 3:] == IDV2V_GRAY)


def test_custom_gray_value():
    images = torch.rand(1, 4, 4, 3)
    mask = torch.zeros(1, 4, 4)

    out, _ = MOD.IDV2VForegroundOnGray().process(images, mask, gray_value=0)
    assert torch.all(out == 0.0)


@pytest.mark.skipif(not MOD.CV2_AVAILABLE, reason="cv2 not installed")
def test_fill_holes_closes_internal_hole_like_secret_panda():
    images = torch.rand(1, 16, 16, 3)
    mask = torch.zeros(1, 16, 16)
    mask[0, 2:14, 2:14] = 1.0
    mask[0, 6:9, 6:9] = 0.0  # internal hole

    out, out_mask = MOD.IDV2VForegroundOnGray().process(images, mask, fill_holes=True)

    # Hole filled: source pixels preserved inside the former hole.
    assert torch.all(out_mask[0, 6:9, 6:9] == 1.0)
    assert torch.equal(out[0, 6:9, 6:9], images[0, 6:9, 6:9])
    # True background stays gray.
    assert torch.all(out[0, 0, :] == IDV2V_GRAY)


# =============================================================================
# Clip schedule
# =============================================================================

def test_clip_schedule_canonical_example_222_81():
    assert MOD.compute_clip_schedule(222, 81) == [(0, 81), (80, 161), (141, 222)]


def test_clip_schedule_total_shorter_than_clip():
    assert MOD.compute_clip_schedule(50, 81) == [(0, 50)]


def test_clip_schedule_total_equals_clip():
    assert MOD.compute_clip_schedule(81, 81) == [(0, 81)]


def test_clip_schedule_one_extra_frame():
    # 82 frames: first full window, then last clip anchored at total - per.
    assert MOD.compute_clip_schedule(82, 81) == [(0, 81), (1, 82)]


def test_clip_schedule_node_output_and_4kplus1_validation():
    node = MOD.IDV2VClipSchedule()
    schedule_json, num_clips = node.schedule(222, 81)
    assert json.loads(schedule_json) == [[0, 81], [80, 161], [141, 222]]
    assert num_clips == 3

    with pytest.raises(ValueError):
        node.schedule(222, 80)  # not 4k+1


def test_clip_schedule_covers_every_frame_exactly_to_the_end():
    for total in (81, 82, 100, 161, 222, 400):
        clips = MOD.compute_clip_schedule(total, 81)
        assert clips[0][0] == 0
        assert clips[-1][1] == total
        for (s0, e0), (s1, e1) in zip(clips, clips[1:]):
            assert s1 < e0  # consecutive clips overlap
            assert e1 - s1 == 81


# =============================================================================
# Clip slice
# =============================================================================

def _ramp_images(n, h=4, w=4):
    """Frame i has constant value i/n -> easy identity checks."""
    return torch.arange(n, dtype=torch.float32).view(n, 1, 1, 1).expand(n, h, w, 3) / n


def test_clip_slice_basic_and_metadata():
    images = _ramp_images(222)
    schedule_json = json.dumps([[0, 81], [80, 161], [141, 222]])
    node = MOD.IDV2VClipSlice()

    clip, start, end, clip_mask, overlap = node.slice(images, schedule_json, 1)

    assert (start, end) == (80, 161)
    assert clip.shape[0] == 81
    assert torch.equal(clip, images[80:161])
    assert overlap == 1  # clip 0 ends at 81, clip 1 starts at 80
    assert clip_mask.shape == (81, 4, 4)
    assert torch.all(clip_mask == 1.0)  # default all-foreground mask

    _, _, _, _, overlap2 = node.slice(images, schedule_json, 2)
    assert overlap2 == 161 - 141  # 20
    _, _, _, _, overlap0 = node.slice(images, schedule_json, 0)
    assert overlap0 == 0


def test_clip_slice_pads_by_repeating_last_frame():
    images = _ramp_images(100)  # shorter than schedule expects
    schedule_json = json.dumps([[80, 161]])

    clip, start, end, _, _ = MOD.IDV2VClipSlice().slice(images, schedule_json, 0)

    assert clip.shape[0] == 81
    assert torch.equal(clip[:20], images[80:100])
    # Frames 20..80 are all repeats of the last real frame (index 99).
    assert torch.all(clip[20:] == images[99])


def test_clip_slice_mask_passthrough_and_slicing():
    images = _ramp_images(20)
    masks = torch.rand(20, 4, 4)
    schedule_json = json.dumps([[0, 9], [8, 17], [11, 20]])
    node = MOD.IDV2VClipSlice()

    _, _, _, clip_mask, _ = node.slice(images, schedule_json, 1, mask=masks)
    assert torch.equal(clip_mask, masks[8:17])

    single = torch.rand(1, 4, 4)
    _, _, _, clip_mask, _ = node.slice(images, schedule_json, 1, mask=single)
    assert torch.equal(clip_mask, single)  # batch-of-1 passes through


def test_clip_slice_index_out_of_range():
    with pytest.raises(ValueError):
        MOD.IDV2VClipSlice().slice(_ramp_images(10), json.dumps([[0, 10]]), 1)


# =============================================================================
# Stitch
# =============================================================================

def test_stitch_lengths_and_overlap_region_equals_clip_b():
    a = _ramp_images(81)
    b = _ramp_images(81) + 10.0  # distinguishable

    stitched, = MOD.IDV2VStitchClips().stitch(a, b, 20)

    assert stitched.shape[0] == 81 - 20 + 81  # 142
    assert torch.equal(stitched[:61], a[:61])
    # The overlap region keeps clip_b's frames.
    assert torch.equal(stitched[61:81], b[:20])
    assert torch.equal(stitched[61:], b)


def test_stitch_chain_reconstructs_canonical_222():
    frames = _ramp_images(222)
    schedule = [(0, 81), (80, 161), (141, 222)]
    clips = [frames[s:e] for s, e in schedule]

    out = clips[0]
    for i in range(1, len(clips)):
        overlap = schedule[i - 1][1] - schedule[i][0]
        out, = MOD.IDV2VStitchClips().stitch(out, clips[i], overlap)

    assert out.shape[0] == 222
    assert torch.equal(out, frames)


def test_stitch_zero_overlap_is_plain_concat():
    a, b = _ramp_images(3), _ramp_images(4)
    stitched, = MOD.IDV2VStitchClips().stitch(a, b, 0)
    assert stitched.shape[0] == 7
    assert torch.equal(stitched, torch.cat([a, b], dim=0))


# =============================================================================
# Splice frame
# =============================================================================

def test_splice_offset_math_canonical():
    schedule = [(0, 81), (80, 161), (141, 222)]
    assert MOD.splice_frame_offset(schedule, 1) == 80   # 80 - 0
    assert MOD.splice_frame_offset(schedule, 2) == 61   # 141 - 80


def test_splice_node_returns_correct_anchor_frame():
    clip0 = _ramp_images(81)  # generated clip 0 covers source frames 0..80
    schedule_json = json.dumps([[0, 81], [80, 161], [141, 222]])

    anchor, offset = MOD.IDV2VSpliceFrame().splice(clip0, schedule_json, 1)

    assert offset == 80
    assert anchor.shape[0] == 1
    assert torch.equal(anchor[0], clip0[80])


def test_splice_index_validation():
    schedule_json = json.dumps([[0, 81], [80, 161]])
    node = MOD.IDV2VSpliceFrame()
    with pytest.raises(ValueError):
        node.splice(_ramp_images(81), schedule_json, 0)
    with pytest.raises(ValueError):
        node.splice(_ramp_images(81), schedule_json, 2)


def test_splice_offset_clamped_to_clip_length():
    schedule_json = json.dumps([[0, 81], [80, 161]])
    short_clip = _ramp_images(10)

    anchor, offset = MOD.IDV2VSpliceFrame().splice(short_clip, schedule_json, 1)

    assert offset == 9
    assert torch.equal(anchor[0], short_clip[9])
