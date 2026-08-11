"""One-queue beat-cut music video runner for MiniMax H3 (SyntaxNodes).

Runs the ENTIRE shotlist in a single execution: for each shot it builds
context conditioning (refs + previous-shot tail), pins the previous tail
latent (motion continuation), locks the shot's audio slice into the latent,
samples, decodes, trims to the exact beat window, and hands the latent to
the next shot in memory. Output is the assembled beat-cut video plus the
original track — no queue/mute/re-queue dance.

Shots also cache to output/syntax_shots/<run_id>/ so an interrupted run
resumes where it stopped, and `redo_shot` regenerates a single shot (its
downstream shots re-chain automatically since their context changed... they
are regenerated too when `redo_cascade` is on; off = splice just that shot).
"""

import os

import torch

import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.utils

try:
    from .minimax_h3_shared import align_frame_count
    from .minimax_h3_context import SyntaxMiniMaxH3ContextToVideo
    from .minimax_h3_motion_context import SyntaxMiniMaxH3MotionContext
    from .minimax_h3_audio_lock import SyntaxMiniMaxH3AudioLock
    from .minimax_h3_beat_timeline import SHOTLIST_T, _shot_path
except ImportError:  # direct import in unit tests
    from minimax_h3_shared import align_frame_count
    from minimax_h3_context import SyntaxMiniMaxH3ContextToVideo
    from minimax_h3_motion_context import SyntaxMiniMaxH3MotionContext
    from minimax_h3_audio_lock import SyntaxMiniMaxH3AudioLock
    from minimax_h3_beat_timeline import SHOTLIST_T, _shot_path


def _zero_negative(positive):
    """Mirror core ConditioningZeroOut (kept metadata, zeroed tensors).
    At cfg=1.0 the uncond pass is skipped entirely, so this is just shape-safety."""
    out = []
    for t in positive:
        d = dict(t[1]) if len(t) > 1 else {}
        if d.get("pooled_output") is not None:
            d["pooled_output"] = torch.zeros_like(d["pooled_output"])
        out.append([torch.zeros_like(t[0]), d])
    return out


class SyntaxBeatCutRunner:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "audio_vae": ("VAE",),
                "shotlist": (SHOTLIST_T,),
                "audio": ("AUDIO", {"tooltip": "The full track"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 25, "min": 1, "max": 200}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "res_multistep"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "width": ("INT", {"default": 864, "min": 32, "max": 8192, "step": 32}),
                "height": ("INT", {"default": 480, "min": 32, "max": 8192, "step": 32}),
                "context_length": (["22", "5", "39", "56"], {"default": "22",
                    "tooltip": "Previous-shot tail pinned at each shot's head (motion + <Video 1> ref)"}),
                "lock_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "run_id": ("STRING", {"default": "mv_run"}),
                "resume": ("BOOLEAN", {"default": True,
                    "tooltip": "Reuse cached shots from an interrupted run"}),
                "redo_shot": ("INT", {"default": -1, "min": -1, "max": 9999,
                    "tooltip": "-1 = none; N = regenerate shot N even if cached"}),
                "redo_cascade": ("BOOLEAN", {"default": False,
                    "tooltip": "Also regenerate every shot AFTER redo_shot (their context changed)"}),
            },
            "optional": {
                "ref_image_1": ("IMAGE",), "ref_image_2": ("IMAGE",),
                "ref_image_3": ("IMAGE",), "ref_image_4": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "report")
    FUNCTION = "run"
    CATEGORY = "SyntaxNodes/MiniMaxH3/Timeline"
    DESCRIPTION = ("Generate every shot of the shotlist in one queue: chained context, "
                   "pinned motion, locked per-shot audio, beat-exact assembly.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")  # output depends on the on-disk shot cache

    def run(self, model, clip, vae, audio_vae, shotlist, audio, seed, steps, cfg,
            sampler_name, scheduler, width, height, context_length, lock_strength,
            run_id, resume, redo_shot, redo_cascade,
            ref_image_1=None, ref_image_2=None, ref_image_3=None, ref_image_4=None):
        shots, fps = shotlist["shots"], shotlist["fps"]
        ctx_px = int(context_length)
        sr = audio["sample_rate"]
        wave = audio["waveform"]

        ctx_node = SyntaxMiniMaxH3ContextToVideo()
        mc_node = SyntaxMiniMaxH3MotionContext()
        lock_node = SyntaxMiniMaxH3AudioLock()

        parts, lines = [], []
        prev_latent, prev_tail_images = None, None
        bar = comfy.utils.ProgressBar(len(shots))

        for k, s in enumerate(shots):
            path = _shot_path(run_id, k)
            force = (redo_shot >= 0 and (k == redo_shot or (redo_cascade and k > redo_shot)))
            if resume and not force and os.path.isfile(path):
                data = torch.load(path, weights_only=True)
                images = data["images"].to(torch.float32) / 255.0
                prev_latent = {"samples": comfy.nested_tensor.NestedTensor(
                    (data["latent_video"], data["latent_audio"]))}
                prev_tail_images = images[-min(ctx_px, images.shape[0]):]
                trim = int(data.get("trim_head", 0))
                lines.append(f"  {k:02d}  cached  ({images.shape[0]}f)")
            else:
                gen_frames = s["gen_frames"]
                a = int(round(s["start"] * sr))
                b = int(round((s["start"] + gen_frames / fps) * sr))
                sliced = wave[..., a:min(b, wave.shape[-1])]
                if sliced.shape[-1] < b - a:
                    sliced = torch.nn.functional.pad(sliced, (0, (b - a) - sliced.shape[-1]))
                shot_audio = {"waveform": sliced, "sample_rate": sr}

                cond, latent = ctx_node.build(
                    clip, vae, audio_vae, s["prompt"], width, height, gen_frames,
                    ref_image_1=ref_image_1, ref_image_2=ref_image_2,
                    ref_image_3=ref_image_3, ref_image_4=ref_image_4,
                    context_frames=prev_tail_images, context_size="match",
                    max_context_frames=ctx_px)
                trim = 0
                if prev_latent is not None:
                    cond, trim = mc_node.apply(cond, prev_latent, context_length, "0",
                                               gen_frames)
                locked, _ = lock_node.lock(latent, shot_audio, audio_vae,
                                           lock_strength=lock_strength)

                noise = comfy.sample.prepare_noise(locked["samples"], seed + k)
                samples = comfy.sample.sample(
                    model, noise, steps, cfg, sampler_name, scheduler,
                    cond, _zero_negative(cond), locked["samples"],
                    denoise=1.0, noise_mask=locked.get("noise_mask"), seed=seed + k)

                video_lat, audio_lat = samples.unbind()[0], samples.unbind()[1]
                images = vae.decode(video_lat)
                if images.ndim == 5:
                    images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
                torch.save({"images": (images.clamp(0, 1) * 255).to(torch.uint8).cpu(),
                            "latent_video": video_lat.detach().cpu(),
                            "latent_audio": audio_lat.detach().cpu(),
                            "trim_head": trim}, path)
                prev_latent = {"samples": samples}
                prev_tail_images = images[-min(ctx_px, images.shape[0]):]
                lines.append(f"  {k:02d}  generated ({images.shape[0]}f, pin {trim}f) "
                             f"{s['prompt'][:50]}")

            n = s["exact_frames"]
            clip_frames = images[trim:]
            if clip_frames.shape[0] < n:
                clip_frames = torch.cat(
                    [clip_frames, clip_frames[-1:].repeat(n - clip_frames.shape[0], 1, 1, 1)], dim=0)
                lines[-1] += "  [padded]"
            parts.append(clip_frames[:n])
            bar.update(1)

        video = torch.cat(parts, dim=0)
        a = int(round(shots[0]["start"] * sr))
        b = a + int(round(video.shape[0] / fps * sr))
        track = {"waveform": wave[..., a:min(b, wave.shape[-1])], "sample_rate": sr}
        report = (f"beat-cut: {len(shots)} shots, {video.shape[0]}f "
                  f"({video.shape[0] / fps:.2f}s)\n" + "\n".join(lines))
        print(f"[SyntaxBeatCutRunner]\n{report}")
        return (video, track, report)
