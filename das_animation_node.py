"""DAS 3D Animation — Disco/PyTTI-style self-healing flythrough powered by Direct Ascent Synthesis.

Each frame: estimate depth of the previous frame, apply a depth-based 3D camera warp (parallax;
revealed edges go black), seed a DAS MultiScaleImage with that warped frame as its starting image,
and run a short DAS optimization toward the prompt. DAS's multi-resolution prior regrows the blank
(disoccluded) regions and refines the frame, so the camera can keep moving without decaying to black.

Standalone companion to the DAS generator; it does not touch the generator or the Feedback Sampler.
Depth uses DepthAnything V2 (transformers). The 3D warp is pure PyTorch (grid_sample) — no pytorch3d.
The schedule/warp/parse helpers are torch-only so they unit-test on CPU without any model.
"""

import math
import re

import torch
import torch.nn.functional as F


def parse_schedule(text, num_frames, default=0.0):
    """Parse a Deforum-style keyframe schedule (e.g. "0:(0), 30:(360)") into a per-frame list
    of length num_frames, linearly interpolating between keyframes and holding the ends.
    Empty/invalid text returns [default] * num_frames."""
    num_frames = int(num_frames)
    keys = {}
    for m in re.finditer(r"(\d+)\s*:\s*\(([^)]*)\)", text or ""):
        try:
            keys[int(m.group(1))] = float(m.group(2))
        except ValueError:
            continue
    if not keys:
        return [float(default)] * num_frames
    frames = sorted(keys)
    out = []
    for f in range(num_frames):
        if f <= frames[0]:
            out.append(keys[frames[0]])
        elif f >= frames[-1]:
            out.append(keys[frames[-1]])
        else:
            lo = max(k for k in frames if k <= f)
            hi = min(k for k in frames if k >= f)
            if lo == hi:
                out.append(keys[lo])
            else:
                t = (f - lo) / (hi - lo)
                out.append(keys[lo] * (1.0 - t) + keys[hi] * t)
    return out


def _euler_to_matrix(rotation_deg, device):
    """Rotation matrix (Rz @ Ry @ Rx) from XYZ Euler angles in degrees. Shape [3,3]."""
    rx, ry, rz = (math.radians(a) for a in rotation_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float32)
    Ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float32)
    Rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float32)
    return (Rz @ Ry @ Rx).to(device)


def warp_3d(image, depth, translation, rotation_deg, fov_deg=40.0, depth_strength=1.0,
            padding_mode="reflection"):
    """Depth-based 3D camera reprojection warp (pure PyTorch).

    image: [1,3,H,W] in [0,1]. depth: [1,1,H,W] normalized to [0,1] with 1=near, 0=far.
    translation: (tx,ty,tz). rotation_deg: (rx,ry,rz). Returns warped [1,3,H,W].

    padding_mode controls how revealed (disoccluded / out-of-frame) regions are filled:
    'reflection' or 'border' fill them with plausible neighbor content (like Deforum/Disco, so
    they don't go black and don't accumulate over frames); 'zeros' leaves them black. DAS then
    refines whatever fills those regions toward the prompt.

    Uses the small-motion approximation: compute the forward pixel displacement induced by the
    camera move given per-pixel depth, then sample the source at pixel - displacement."""
    b, c, h, w = image.shape
    device = image.device
    f = 0.5 * w / math.tan(math.radians(fov_deg) * 0.5)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0

    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    x = xs - cx
    y = ys - cy
    # Near pixels (depth->1) get a small Z (more parallax); far pixels a large Z.
    z = 1.0 / (depth[0, 0] * depth_strength + 0.1)  # [H,W]

    X = x * z / f
    Y = y * z / f
    P = torch.stack([X, Y, z], dim=-1)  # [H,W,3]
    R = _euler_to_matrix(rotation_deg, device)
    T = torch.tensor(translation, device=device, dtype=torch.float32)
    Pr = P @ R.t() + T  # rotate then translate the camera-space points
    zc = Pr[..., 2].clamp(min=1e-3)
    u2 = f * Pr[..., 0] / zc + cx
    v2 = f * Pr[..., 1] / zc + cy

    # Approximate inverse warp: sample source at (pixel - forward_displacement).
    src_x = xs - (u2 - xs)
    src_y = ys - (v2 - ys)
    gx = 2.0 * src_x / (w - 1) - 1.0
    gy = 2.0 * src_y / (h - 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # [1,H,W,2]
    return F.grid_sample(image, grid, mode="bilinear", padding_mode=padding_mode, align_corners=True)


_DEPTH_CACHE = {}
_DEPTH_REPO = "depth-anything/Depth-Anything-V2-Small-hf"


def load_depth_model(device):
    """Lazily load and cache the frozen DepthAnything V2 (Small) depth estimator."""
    key = str(device)
    if key in _DEPTH_CACHE:
        return _DEPTH_CACHE[key]
    from transformers import AutoModelForDepthEstimation, AutoImageProcessor

    try:
        model = AutoModelForDepthEstimation.from_pretrained(_DEPTH_REPO).to(device).eval()
        processor = AutoImageProcessor.from_pretrained(_DEPTH_REPO)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Failed to load the depth model '{_DEPTH_REPO}' ({exc}). It must be cached locally "
            f"(HuggingFace may be unreachable). Pre-place it in the HuggingFace cache."
        ) from exc
    for p in model.parameters():
        p.requires_grad_(False)
    _DEPTH_CACHE[key] = (model, processor)
    return model, processor


def estimate_depth(image, model, processor, device):
    """image [1,3,H,W] in [0,1] -> depth [1,1,H,W] normalized to [0,1] (1=near). No grad."""
    from PIL import Image

    with torch.no_grad():
        h, w = image.shape[-2:]
        arr = image[0].clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        inputs = processor(images=Image.fromarray(arr), return_tensors="pt").to(device)
        predicted = model(**inputs).predicted_depth  # [1,h,w] disparity, larger=closer
        if predicted.dim() == 3:
            predicted = predicted.unsqueeze(1)
        depth = F.interpolate(predicted.float(), size=(h, w), mode="bilinear", align_corners=False)
        d = depth[0, 0]
        d = (d - d.min()) / (d.max() - d.min() + 1e-6)  # -> [0,1], 1=near
        return d.view(1, 1, h, w)


class DASAnimationNode:
    """DAS 3D Animation — self-healing depth-warped CLIP-guided flythrough (Disco/PyTTI style)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "num_frames": ("INT", {"default": 48, "min": 2, "max": 4096}),
                "first_frame_steps": ("INT", {"default": 150, "min": 1, "max": 2000}),
                "steps_per_frame": ("INT", {"default": 25, "min": 1, "max": 2000}),
                "learning_rate": ("FLOAT", {"default": 0.2, "min": 0.001, "max": 2.0, "step": 0.005}),
                "num_augmentations": ("INT", {"default": 16, "min": 1, "max": 128}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "style_prompt": ("STRING", {"default": "", "multiline": True}),
                # Deforum-style keyframe schedules, e.g. "0:(0.2)" or "0:(0), 30:(1.0)".
                # translation_z > 0 pushes INTO the scene (zoom in); rotations are degrees/frame.
                # Default is a calibrated reliable flythrough: slow dolly-in + gentle left pan.
                # A few tested presets (paste into the fields):
                #   Dolly-in:        translation_z "0:(0.2)"
                #   Orbit/turn:      rotation_3d_y "0:(-1.5)"
                #   Rise + look up:  translation_y "0:(0.03)", rotation_3d_x "0:(0.6)"
                #   Accelerating in: translation_z "0:(0.05), 60:(0.5)"
                "translation_x": ("STRING", {"default": "0:(0)"}),
                "translation_y": ("STRING", {"default": "0:(0)"}),
                "translation_z": ("STRING", {"default": "0:(0.2)"}),
                "rotation_3d_x": ("STRING", {"default": "0:(0)"}),
                "rotation_3d_y": ("STRING", {"default": "0:(-1.0)"}),
                "rotation_3d_z": ("STRING", {"default": "0:(0)"}),
                "fov": ("FLOAT", {"default": 40.0, "min": 10.0, "max": 120.0, "step": 1.0}),
                "depth_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.05}),
                # How disoccluded (revealed) regions are filled. 'reflection'/'border' avoid black
                # (DAS refines the filled content); 'zeros' leaves raw black holes for DAS to regrow.
                "edge_mode": (["reflection", "border", "zeros"], {"default": "reflection"}),
                "negative_strength": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 2.0, "step": 0.05}),
                "jitter": ("INT", {"default": 56, "min": 0, "max": 112}),
                "noise": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames",)
    FUNCTION = "animate"
    CATEGORY = "SyntaxNodes/Animation"

    def animate(self, prompt, num_frames, first_frame_steps, steps_per_frame, learning_rate,
                num_augmentations, seed, negative_prompt="", style_prompt="",
                translation_x="0:(0)", translation_y="0:(0)", translation_z="0:(0.2)",
                rotation_3d_x="0:(0)", rotation_3d_y="0:(-1.0)", rotation_3d_z="0:(0)",
                fov=40.0, depth_strength=1.0, edge_mode="reflection",
                negative_strength=0.3, jitter=56, noise=0.2):
        import comfy.model_management as mm
        import comfy.utils
        try:
            from .direct_ascent_synthesis_node import (
                MultiScaleImage, load_clip_ensemble, synthesize, _tensor_to_pil, _CANVAS, _CLIP_RES,
            )
        except ImportError:  # standalone / test import
            from direct_ascent_synthesis_node import (
                MultiScaleImage, load_clip_ensemble, synthesize, _tensor_to_pil, _CANVAS, _CLIP_RES,
            )

        device = mm.get_torch_device()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        targets = [(1.0, prompt)]
        if style_prompt.strip():
            targets.append((0.3, style_prompt))
        if negative_prompt.strip():
            targets.append((-abs(negative_strength), negative_prompt))

        tx = parse_schedule(translation_x, num_frames)
        ty = parse_schedule(translation_y, num_frames)
        tz = parse_schedule(translation_z, num_frames)
        rx = parse_schedule(rotation_3d_x, num_frames)
        ry = parse_schedule(rotation_3d_y, num_frames)
        rz = parse_schedule(rotation_3d_z, num_frames)

        pbar = comfy.utils.ProgressBar(num_frames)
        frames = []

        def _optimize(msi, steps):
            synthesize(
                msi, adapters, targets, steps=steps, learning_rate=learning_rate,
                num_augmentations=num_augmentations, crop=_CLIP_RES, jitter=jitter, noise=noise,
            )
            with torch.no_grad():
                return msi.render().clamp(0.0, 1.0)

        with torch.inference_mode(False), torch.enable_grad():
            adapters = load_clip_ensemble(device)
            depth_model, depth_proc = load_depth_model(device)

            # Frame 0: full-strength DAS generation from gray.
            current = _optimize(MultiScaleImage(canvas=_CANVAS).to(device), first_frame_steps)
            frames.append(current)
            pbar.update_absolute(1, num_frames, ("JPEG", _tensor_to_pil(current), 512))

            for fnum in range(1, int(num_frames)):
                with torch.no_grad():
                    depth = estimate_depth(current, depth_model, depth_proc, device)
                    # Negate z so a positive translation_z pushes INTO the scene (Deforum
                    # convention: +z = zoom in), which disoccludes far less than a dolly-back.
                    warped = warp_3d(
                        current, depth, (tx[fnum], ty[fnum], -tz[fnum]),
                        (rx[fnum], ry[fnum], rz[fnum]), fov_deg=fov, depth_strength=depth_strength,
                        padding_mode=edge_mode,
                    ).clamp(0.0, 1.0)
                msi = MultiScaleImage(canvas=_CANVAS, start_image=warped).to(device)
                current = _optimize(msi, steps_per_frame)
                frames.append(current)
                pbar.update_absolute(fnum + 1, num_frames, ("JPEG", _tensor_to_pil(current), 512))

        batch = torch.cat(frames, dim=0).permute(0, 2, 3, 1).contiguous().cpu()  # [F,H,W,3]
        return (batch,)
