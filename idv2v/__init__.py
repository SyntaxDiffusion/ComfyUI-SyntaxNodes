"""ID-V2V (Eyeline-Labs identity-preserving video-to-video) support package.

Layout:
    tensor_ops.py  - pure torch tensor math (NO comfy imports, unit-testable)
    model.py       - runtime model extension (IdV2VWanModel + registration)
    convert.py     - idv2v.pth -> idv2v_fused.safetensors converter (CLI + functions)

Only ``tensor_ops`` is imported eagerly so this package stays importable
without a ComfyUI installation (used by the pytest suite).
"""

from .tensor_ops import (
    build_i2v_mask,
    build_comfy_concat_mask,
    build_svi_pixel_stack,
    build_vace_mask_latent,
    build_keyframe_mask,
    compute_clip_schedule,
)

__all__ = [
    "build_i2v_mask",
    "build_comfy_concat_mask",
    "build_svi_pixel_stack",
    "build_vace_mask_latent",
    "build_keyframe_mask",
    "compute_clip_schedule",
]
