"""Convert the ID-V2V checkpoint (idv2v.pth) to a ComfyUI-loadable safetensors file.

The source is a flat torch state dict in canonical/original Wan-AI key naming
('blocks.N.self_attn.q.weight', 'patch_embedding.weight' [5120,36,1,2,2],
'img_emb.proj.*', 'blocks.N.cross_attn.{k_img,v_img,norm_k_img}.*', plus VACE
keys 'vace_blocks.N.*' / 'vace_patch_embedding.*'). ALL keys are kept in one
fused file; ComfyUI detects it via the IDV2V config registered by
idv2v/model.py, so the output drops straight into models/diffusion_models and
loads with the native "Load Diffusion Model" node.

Usage (CLI, from the pack root - no comfy imports required):
    python -m idv2v.convert --input idv2v.pth --output-dir "G:/comfyui build/ComfyUI/models/diffusion_models" --dtype bf16 [--fp8]

Memory note: the source is ~72GB on disk; tensors are mmap-loaded lazily but
safetensors serialization materializes the cast tensors, so expect peak RAM
around the size of the OUTPUT file (~28GB at bf16 for 14B params).
"""

import argparse
import os
import re
import time

import torch
from safetensors.torch import save_file

OUTPUT_NAME = "idv2v_fused.safetensors"

# Container prefixes occasionally found wrapping checkpoints. The verified
# idv2v.pth uses bare canonical keys (expect no stripping to occur).
_STRIP_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "module.",
    "dit.",
    "vace.",
)

# fp8 rule (mirrors the params_to_keep idea from Wan wrappers): quantize only
# the big 2D linear weights inside blocks / vace_blocks; keep norms, biases,
# modulation, embeddings, patch embeddings, img_emb and head high precision.
_FP8_KEY_RE = re.compile(r"^(blocks|vace_blocks)\.\d+\..*\.weight$")


def _unwrap(sd):
    """Descend into common containers like {'state_dict': {...}} / {'module': {...}}."""
    for wrapper in ("state_dict", "model", "module"):
        if wrapper in sd and isinstance(sd[wrapper], dict) and len(sd) <= 2:
            inner = sd[wrapper]
            if inner and all(isinstance(v, torch.Tensor) for v in list(inner.values())[:8]):
                return inner
    return sd


def strip_prefixes(state_dict):
    """Strip known container prefixes per-key. Returns (new_dict, num_stripped)."""
    out = {}
    stripped = 0
    for k, v in state_dict.items():
        for p in _STRIP_PREFIXES:
            if k.startswith(p):
                k = k[len(p):]
                stripped += 1
                break
        out[k] = v
    return out, stripped


def should_fp8(key, tensor):
    """True if this tensor should be cast to float8 under --fp8."""
    return (
        tensor.ndim == 2
        and torch.is_floating_point(tensor)
        and "norm" not in key
        and _FP8_KEY_RE.match(key) is not None
    )


def convert(input_path, output_dir, dtype="bf16", fp8=False):
    """Load idv2v.pth, cast, and save idv2v_fused.safetensors. Returns output path."""
    target_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(dtype)
    if target_dtype is None:
        raise ValueError(f"dtype must be 'bf16' or 'fp16', got {dtype!r}")

    fp8_dtype = None
    if fp8:
        if not hasattr(torch, "float8_e4m3fn"):
            raise RuntimeError("--fp8 requires a torch build with float8_e4m3fn (torch >= 2.1)")
        fp8_dtype = torch.float8_e4m3fn

    print(f"[idv2v.convert] loading {input_path} (mmap=True, weights_only=True) ...")
    t0 = time.time()
    sd = torch.load(input_path, map_location="cpu", mmap=True, weights_only=True)
    sd = _unwrap(sd)
    sd, stripped = strip_prefixes(sd)
    print(f"[idv2v.convert] {len(sd)} tensors loaded in {time.time() - t0:.1f}s"
          + (f" ({stripped} keys had container prefixes stripped)" if stripped else ""))

    n_dit = sum(1 for k in sd if "vace" not in k)
    n_vace = len(sd) - n_dit
    print(f"[idv2v.convert] split: {n_dit} DiT keys, {n_vace} VACE keys (all kept, fused single file)")

    pe = sd.get("patch_embedding.weight")
    if pe is not None:
        print(f"[idv2v.convert] patch_embedding.weight shape {tuple(pe.shape)} "
              f"(in_dim={pe.shape[1]}, expect 36), source dtype {pe.dtype}")
    if "vace_patch_embedding.weight" not in sd:
        print("[idv2v.convert] WARNING: no vace_patch_embedding.weight found - "
              "this does not look like the fused ID-V2V checkpoint")

    out_sd = {}
    n_fp8 = 0
    total = len(sd)
    for i, (k, v) in enumerate(sd.items()):
        if torch.is_floating_point(v):
            if fp8_dtype is not None and should_fp8(k, v):
                out_sd[k] = v.to(fp8_dtype).contiguous()
                n_fp8 += 1
            else:
                out_sd[k] = v.to(target_dtype).contiguous()
        else:
            out_sd[k] = v.clone().contiguous()  # clone: detach from the mmap
        if (i + 1) % 200 == 0 or (i + 1) == total:
            print(f"[idv2v.convert] cast {i + 1}/{total} tensors", flush=True)

    if fp8_dtype is not None:
        print(f"[idv2v.convert] fp8: {n_fp8} block linear weights -> float8_e4m3fn, "
              f"{total - n_fp8} tensors kept at {dtype}")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, OUTPUT_NAME)
    print(f"[idv2v.convert] saving {out_path} ...")
    t0 = time.time()
    save_file(out_sd, out_path)
    size_gb = os.path.getsize(out_path) / (1024 ** 3)
    print(f"[idv2v.convert] done: {size_gb:.1f} GB written in {time.time() - t0:.1f}s")
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert idv2v.pth to idv2v_fused.safetensors for ComfyUI")
    parser.add_argument("--input", required=True, help="Path to idv2v.pth")
    parser.add_argument("--output-dir", required=True,
                        help="Output directory (e.g. ComfyUI/models/diffusion_models)")
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16",
                        help="Target dtype for floating tensors (default bf16)")
    parser.add_argument("--fp8", action="store_true",
                        help="Additionally cast block linear weights to float8_e4m3fn "
                             "(norms/biases/embeddings/patch embeddings stay at --dtype)")
    args = parser.parse_args(argv)
    convert(args.input, args.output_dir, dtype=args.dtype, fp8=args.fp8)


if __name__ == "__main__":
    main()
