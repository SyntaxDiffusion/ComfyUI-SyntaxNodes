"""MiniMax H3 motion context — latent-space clip chaining (SyntaxNodes).

Pins the previous clip's tail latent frames (video, optionally audio) at the
HEAD of the new clip's timeline, so motion and sound continue across the cut
instead of restarting. No decode/re-encode round trip: the tail is sliced
straight from the previous AV latent. Pair with SyntaxMiniMaxH3AudioLock for
zero-degradation audio (consecutive slices of the same song are inherently
continuous), or use audio_context_length > 0 to timeline-pin generated audio.

Chain recipe (per clip N > 1, at the SAME resolution as clip N-1's saved latent):
  conditioning (t2va or ContextToVideo)  ->  MotionContext  ->  sampler
  MotionContext.context_latent           <-  LoadAVLatent(clip N-1)
  decoded output -> MotionTrim(trim_frames) -> stitch/concat
  sampler output -> SaveAVLatent (for clip N+1)
"""

import os

import torch

import comfy.nested_tensor

try:
    from .minimax_h3_shared import (FPS, FRAME_RESCALE, align_frame_count,
                                    build_carrier_blocks, pixel_tail_offsets,
                                    video_latent_t)
    from .minimax_h3_motion_patch import MC_AUDIO_KEY, MC_KEY, ensure_patched
except ImportError:  # direct import in unit tests
    from minimax_h3_shared import (FPS, FRAME_RESCALE, align_frame_count,
                                   build_carrier_blocks, pixel_tail_offsets,
                                   video_latent_t)
    from minimax_h3_motion_patch import MC_AUDIO_KEY, MC_KEY, ensure_patched

_CONTEXT_LENGTHS = ["22", "5", "39", "56"]          # pixel frames (17k+5 grid)
_AUDIO_CONTEXT = ["0", "22", "44", "96"]            # audio latent frames (40 Hz)


def _unbind_av(latent, who):
    samples = latent["samples"]
    if not getattr(samples, "is_nested", False):
        raise ValueError(f"{who} expects a MiniMax H3 AV latent (nested video+audio)")
    members = samples.unbind()
    return members[0], members[1]


class SyntaxMiniMaxH3MotionContext:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "context_latent": ("LATENT", {"tooltip": "Previous clip's SAMPLED latent (same resolution as this clip)"}),
                "context_length": (_CONTEXT_LENGTHS, {"default": "22",
                    "tooltip": "Pixel frames of the previous clip pinned at this clip's head (trim them off after decode)"}),
                "audio_context_length": (_AUDIO_CONTEXT, {"default": "0",
                    "tooltip": "40 Hz audio latent frames timeline-pinned to end where the pinned video ends. 0 = rely on AudioLock instead"}),
                "length": ("INT", {"default": 73, "min": 5, "max": 3600, "step": 17,
                    "tooltip": "This clip's frame count (must match the conditioning/empty latent)"}),
            },
            "optional": {
                "context_audio": ("AUDIO", {"tooltip": "Override: encode this instead of the latent's own audio tail (needs audio_vae)"}),
                "audio_vae": ("VAE",),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "INT")
    RETURN_NAMES = ("conditioning", "trim_frames")
    FUNCTION = "apply"
    CATEGORY = "SyntaxNodes/MiniMaxH3"
    DESCRIPTION = ("Pin the previous clip's tail latent frames (and optionally audio) at "
                   "this clip's head for seamless motion continuation. Trim the pinned "
                   "frames from the decoded output with MiniMax H3 Motion Trim.")

    def apply(self, conditioning, context_latent, context_length, audio_context_length,
              length, context_audio=None, audio_vae=None):
        import node_helpers
        ensure_patched()

        ctx_px = int(context_length)
        a_ctx = int(audio_context_length)
        frame_count = align_frame_count(max(5, length))
        if ctx_px >= frame_count:
            raise ValueError(f"context_length {ctx_px} must be shorter than the clip ({frame_count} frames)")

        video, audio_lat = _unbind_av(context_latent, "MotionContext")
        k_lat = video_latent_t(ctx_px)
        if video.shape[2] < k_lat:
            # placeholder latent from SyntaxLoadPrevShot at shot 0 (or a clip
            # too short to chain from): pass conditioning through untouched so
            # one workflow serves every shot in the chain
            print(f"[SyntaxMiniMaxH3MotionContext] context has {video.shape[2]} latent "
                  f"frames (< {k_lat}) — no previous shot, passing through")
            return (conditioning, 0)
        if (video.shape[2] - k_lat) % 5 != 0:
            raise ValueError("context_latent length is not on the 17k+5 grid; "
                             "tail slice would misalign with the frame pattern")

        # pinned video keyframes: one block per tail latent frame, at this
        # clip's head timeline coordinates (offsets follow FRAME_PER_TOKEN)
        tail = video[:1, :, -k_lat:]
        pins = [{"resolved_frame_index": 0, MC_KEY: off,
                 "latent": tail[:, :, j:j + 1].clone()}
                for j, off in enumerate(pixel_tail_offsets(k_lat))]

        # merge with any keyframes already on the conditioning: a frame-0
        # anchor is superseded by the pin at pixel 0 (which carries motion)
        meta = conditioning[0][1] if len(conditioning[0]) > 1 else {}
        existing_kfs = list(meta.get("minimax_keyframes") or [])
        kept = [kf for kf in existing_kfs if kf.get("resolved_frame_index") != 0]
        if len(kept) != len(existing_kfs):
            print("[SyntaxMiniMaxH3MotionContext] dropping existing first-frame keyframe "
                  "(superseded by the pinned context head)")
        all_kfs = pins + kept

        # optional audio pin: latent tail by default, encoded override if wired
        audio_ref = None
        if a_ctx > 0:
            if context_audio is not None:
                if audio_vae is None:
                    raise ValueError("context_audio override needs audio_vae")
                waveform = context_audio["waveform"]
                sr = context_audio["sample_rate"]
                vae_sr = getattr(audio_vae, "audio_sample_rate", 32000)
                if sr != vae_sr:
                    import torchaudio
                    waveform = torchaudio.functional.resample(waveform, sr, vae_sr)
                z = audio_vae.encode(waveform[:1].movedim(1, -1))
            else:
                z = audio_lat[:1]
            if z.shape[-1] < a_ctx:
                raise ValueError(f"audio context needs {a_ctx} latent frames; source has {z.shape[-1]}")
            audio_ref = {"kind": "audio", "ref_audio_t": a_ctx,
                         "audio_latent": z[..., -a_ctx:].clone(),
                         MC_AUDIO_KEY: ctx_px}

        values = {"minimax_keyframes": all_kfs, "minimax_frame_count": frame_count}
        existing_refs = list(meta.get("minimax_refs") or [])
        real_refs = [r for r in existing_refs if r.get("kind") != "syntax_kf_carrier"]
        if real_refs or audio_ref is not None:
            # refs present -> model_base overwrites cond_video_latents
            # (model_base.py:2098); carriers restore keyframe latents in order
            carriers = build_carrier_blocks(all_kfs, tail.shape[3], tail.shape[4])
            values["minimax_refs"] = carriers + real_refs + ([audio_ref] if audio_ref else [])

        out = node_helpers.conditioning_set_values(conditioning, values)
        return (out, ctx_px)


class SyntaxMiniMaxH3MotionTrim:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "trim_frames": ("INT", {"default": 22, "min": 0, "max": 10000}),
            },
            "optional": {
                "audio": ("AUDIO",),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0}),
                "match_tail": ("BOOLEAN", {"default": True,
                    "tooltip": "Also clamp the audio tail to the trimmed video's duration"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    FUNCTION = "trim"
    CATEGORY = "SyntaxNodes/MiniMaxH3"
    DESCRIPTION = "Remove the pinned context frames (and matching audio) from a decoded clip before stitching."

    def trim(self, images, trim_frames, audio=None, fps=24.0, match_tail=True):
        if trim_frames >= images.shape[0]:
            raise ValueError(f"trim_frames {trim_frames} >= clip length {images.shape[0]}")
        out_images = images[trim_frames:]
        out_audio = audio
        if audio is not None:
            sr = audio["sample_rate"]
            head = int(round(trim_frames / fps * sr))
            waveform = audio["waveform"][..., head:]
            if match_tail:
                keep = int(round(out_images.shape[0] / fps * sr))
                waveform = waveform[..., :keep]
            out_audio = {"waveform": waveform, "sample_rate": sr}
        return (out_images, out_audio)


class SyntaxMiniMaxH3SaveAVLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT",),
            "filename_prefix": ("STRING", {"default": "syntax_chain/clip"}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("latent_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "SyntaxNodes/MiniMaxH3"
    DESCRIPTION = "Persist an AV latent to the output dir so the next run can chain from it (no decode/encode loss)."

    def save(self, latent, filename_prefix):
        import folder_paths
        video, audio = _unbind_av(latent, "SaveAVLatent")
        out_dir = folder_paths.get_output_directory()
        full = os.path.join(out_dir, os.path.dirname(filename_prefix))
        os.makedirs(full, exist_ok=True)
        base = os.path.basename(filename_prefix)
        i = 0
        while os.path.exists(os.path.join(full, f"{base}_{i:03d}.avlatent.pt")):
            i += 1
        path = os.path.join(full, f"{base}_{i:03d}.avlatent.pt")
        torch.save({"video": video.detach().cpu(), "audio": audio.detach().cpu()}, path)
        print(f"[SyntaxMiniMaxH3SaveAVLatent] saved {path}")
        return (path,)


class SyntaxMiniMaxH3LoadAVLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent_path": ("STRING", {"default": "", "tooltip": "Path from Save AV Latent (absolute, or relative to the output dir)"}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "load"
    CATEGORY = "SyntaxNodes/MiniMaxH3"

    def load(self, latent_path):
        import folder_paths
        path = latent_path.strip().strip('"')
        if not os.path.isabs(path):
            path = os.path.join(folder_paths.get_output_directory(), path)
        if not os.path.isfile(path):
            raise ValueError(f"AV latent not found: {path}")
        data = torch.load(path, weights_only=True)
        samples = comfy.nested_tensor.NestedTensor((data["video"], data["audio"]))
        return ({"samples": samples},)
