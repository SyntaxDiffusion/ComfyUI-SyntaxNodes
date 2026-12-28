"""The MiniMax H3 conditioning seam (SyntaxNodes).

One node where every kind of reference flows into a shot's conditioning,
all optional, all hot-swappable per run:

- ``ref_images``   IMAGE batch — EACH frame becomes its own <Picture i>
                   identity reference. Pile in any number, change every run.
- ``context_frames`` IMAGE — previous shot's tail as a <Video 1> reference
                   (Qwen sees it; the DiT gets its latent rows).
- ``context_latent`` LATENT — previous shot's sampled AV latent: its tail is
                   MOTION-PINNED at this shot's head timeline (interior
                   keyframe pins via the runtime layout patch). Emits
                   ``trim_frames`` so downstream can drop the overlap.
- ``inject_frames`` + ``inject_at`` — storyboard injection: each frame is
                   pinned INSIDE the timeline at the given pixel-frame index
                   ("this exact image happens at frame 44").
- ``first_frame`` / ``last_frame`` — classic fl2va anchors.
- ``ref_audio`` / ``context_audio`` — audio reference blocks.

Core cannot combine keyframes with refs (model_base.py:2098 overwrites
cond_video_latents); carrier ref blocks restore them in consumption order.
With only anchors wired this degrades to core fl2va exactly.

Prompting contract: <Picture i> in ref_images batch order (after any
first/last anchors), <Video 1> for context, <Audio j> for audio refs.
"""
import math

try:
    from .minimax_h3_shared import (FPS, front_trim_to_grid, build_carrier_blocks,
                                    parse_positions, pixel_tail_offsets, video_latent_t)
    from .minimax_h3_motion_patch import MC_KEY, ensure_patched
except ImportError:  # direct import in unit tests
    from minimax_h3_shared import (FPS, front_trim_to_grid, build_carrier_blocks,
                                   parse_positions, pixel_tail_offsets, video_latent_t)
    from minimax_h3_motion_patch import MC_KEY, ensure_patched


class SyntaxMiniMaxH3ContextToVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "audio_vae": ("VAE",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "width": ("INT", {"default": 864, "min": 32, "max": 8192, "step": 32}),
                "height": ("INT", {"default": 480, "min": 32, "max": 8192, "step": 32}),
                "length": ("INT", {"default": 73, "min": 5, "max": 3600, "step": 17}),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "ref_images": ("IMAGE", {"tooltip": "Batch: EACH frame becomes its own <Picture i> identity reference — any count, swap per run"}),
                "context_frames": ("IMAGE", {"tooltip": "Previous shot (whole clip is fine); the tail becomes <Video 1> (trimmed to the 17k+5 grid)"}),
                "context_audio": ("AUDIO", {"tooltip": "Soundtrack aligned with context_frames"}),
                "context_latent": ("LATENT", {"tooltip": "Previous shot's sampled AV latent: tail motion-pinned at this shot's head; check trim_frames output"}),
                "inject_frames": ("IMAGE", {"tooltip": "Storyboard frames pinned inside the timeline at inject_at positions"}),
                "inject_at": ("STRING", {"default": "", "tooltip": "Comma list of pixel-frame indices for inject_frames, e.g. '44, 87, end'"}),
                "ref_audio": ("AUDIO",),
                "context_size": (["match", "max"], {"default": "match",
                    "tooltip": "'match' scales refs toward the generation's pixel area (cheaper); 'max' keeps identity fidelity"}),
                "max_context_frames": ("INT", {"default": 22, "min": 5, "max": 362, "step": 17,
                    "tooltip": "Trailing frames of context used (snapped down to the 17k+5 grid)"}),
                "anchor_mode": (["head", "before"], {"default": "head",
                    "tooltip": "Where the motion-pinned tail sits: 'head' occupies frames 0..N-1 "
                               "(trim them after decode); 'before' pins at negative time ending at -1 "
                               "- no overlap, no trim, every generated frame usable (experimental)"}),
                "pin_context": ("BOOLEAN", {"default": False,
                    "tooltip": "Also MOTION-PIN the context_frames themselves (encoded at the target "
                               "canvas, placed per anchor_mode). Strongest run-to-run continuity: the "
                               "same visible tail powers both the <Video 1> ref and the timeline pins."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT", "INT")
    RETURN_NAMES = ("positive", "latent", "trim_frames")
    FUNCTION = "build"
    CATEGORY = "SyntaxNodes/MiniMaxH3"
    DESCRIPTION = ("The conditioning seam: identity refs (batch), previous-shot context "
                   "(frames and/or motion-pinned latent), storyboard frame injection, "
                   "anchors and audio refs — one node, everything optional.")

    def build(self, clip, vae, audio_vae, prompt, width, height, length,
              first_frame=None, last_frame=None, ref_images=None,
              context_frames=None, context_audio=None, context_latent=None,
              inject_frames=None, inject_at="", ref_audio=None,
              context_size="match", max_context_frames=22, anchor_mode="head",
              pin_context=False):
        # Lazy: inside ComfyUI these are already loaded; importing at module
        # top would boot the whole app during unit test collection.
        import comfy_extras.nodes_minimax_h3 as h3
        import node_helpers

        # a context batch under 5 frames can't sit on the 17k+5 grid: treat as
        # "no previous shot" (placeholder from a chain's shot 0)
        if context_frames is not None and context_frames.shape[0] < 5:
            print("[SyntaxMiniMaxH3ContextToVideo] context_frames has <5 frames — ignoring")
            context_frames, context_audio = None, None
        if context_audio is not None and context_frames is None:
            # context_audio pairs with context_frames; alone it can still serve
            # as a standalone <Audio> reference instead of erroring
            print("[SyntaxMiniMaxH3ContextToVideo] context_audio without context_frames "
                  "— treating it as a standalone <Audio> reference (ref_audio)")
            if ref_audio is None:
                ref_audio = context_audio
            context_audio = None

        latent, frame_count = h3._empty_av_latent(width, height, length)
        encode_ref_audio = h3.MiniMaxH3ReferenceToVideo._encode_ref_audio

        # --- anchors: mirrors core fl2va exactly (nodes_minimax_h3.py:128-146)
        keyframes, kf_images = [], []
        if first_frame is not None:
            img = h3._resize(first_frame[:1], width, height, "disabled")
            kf_images.append(img)
            keyframes.append({"resolved_frame_index": 0,
                              "latent": vae.encode(img), "image": img})
        if last_frame is not None:
            img = h3._resize(last_frame[:1], width, height, "center")
            kf_images.append(img)
            keyframes.append({"resolved_frame_index": frame_count - 1,
                              "latent": vae.encode(img), "image": img})

        # --- storyboard injection: interior pins via the layout patch
        if inject_frames is not None and inject_frames.shape[0] > 0:
            positions = parse_positions(inject_at, frame_count)
            if len(positions) != inject_frames.shape[0]:
                raise ValueError(f"inject_at has {len(positions)} positions for "
                                 f"{inject_frames.shape[0]} inject_frames")
            ensure_patched()
            for i, p in enumerate(positions):
                img = h3._resize(inject_frames[i:i + 1], width, height, "disabled")
                kf_images.append(img)
                keyframes.append({"resolved_frame_index": 0, MC_KEY: p,
                                  "latent": vae.encode(img), "image": img})

        # --- motion pinning from the previous latent
        trim_frames = 0
        if context_latent is not None:
            samples = context_latent["samples"]
            if not getattr(samples, "is_nested", False):
                raise ValueError("context_latent must be a MiniMax H3 AV latent")
            video = samples.unbind()[0]
            ctx_px = min(max_context_frames, frame_count - 17)  # keep room to generate
            ctx_px = front_trim_to_grid(ctx_px if ctx_px >= 5 else 0) or 0
            k_lat = video_latent_t(ctx_px) if ctx_px else 0
            if ctx_px and video.shape[2] >= k_lat:
                if (video.shape[2] - k_lat) % 5 != 0:
                    raise ValueError("context_latent length is off the 17k+5 grid; "
                                     "tail slice would misalign")
                ensure_patched()
                tail = video[:1, :, -k_lat:]
                # 'before': history at negative time ending at -1 (NikoDemon's
                # zero-overlap mode) - the clip starts fresh at frame 0, nothing
                # to trim. 'head': pins occupy frames 0..ctx-1, trim after decode.
                shift = -ctx_px if anchor_mode == "before" else 0
                pin_positions = set()
                for j, off in enumerate(pixel_tail_offsets(k_lat)):
                    keyframes.append({"resolved_frame_index": 0, MC_KEY: off + shift,
                                      "latent": tail[:, :, j:j + 1].clone()})
                    pin_positions.add(off + shift)
                # anchors/injections colliding with pins lose (pins carry real motion)
                kept = []
                for kf in keyframes:
                    p = kf.get(MC_KEY, kf["resolved_frame_index"])
                    if "image" in kf and p in pin_positions:
                        print(f"[SyntaxMiniMaxH3ContextToVideo] frame at {p} superseded "
                              f"by the motion pin")
                        continue
                    kept.append(kf)
                keyframes = kept
                trim_frames = 0 if anchor_mode == "before" else ctx_px
            else:
                print("[SyntaxMiniMaxH3ContextToVideo] context_latent too short to pin — skipped")

        ref_items, ref_blocks = [], []

        # --- identity references: every frame of the batch is its own <Picture i>
        if ref_images is not None:
            for i in range(ref_images.shape[0]):
                img = ref_images[i:i + 1]
                ih, iw = img.shape[1], img.shape[2]
                if context_size == "match":
                    scale = min(1.0, math.sqrt((width * height) / (iw * ih)))
                else:
                    scale = min(1.0, h3.REF_IMAGE_SHORT_EDGE / min(iw, ih))
                tw = max(h3.CANVAS_MULTIPLE, round(iw * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
                th = max(h3.CANVAS_MULTIPLE, round(ih * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
                resized = h3._resize(img, tw, th, "disabled")
                ref_items.append({"type": "image", "data": resized})
                ref_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16,
                                   "latent": vae.encode(resized)})

        # --- previous shot as a <Video 1> reference
        if context_frames is not None:
            vh, vw = context_frames.shape[1], context_frames.shape[2]
            cw, ch = h3.adapt_canvas(vw, vh)
            if vw * vh < cw * ch:  # downscale-only, like core ref videos
                cw = max(h3.CANVAS_MULTIPLE, round(vw / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
                ch = max(h3.CANVAS_MULTIPLE, round(vh / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
            if context_size == "match":
                scale = min(1.0, math.sqrt((width * height) / (cw * ch)))
                cw = max(h3.CANVAS_MULTIPLE, round(cw * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
                ch = max(h3.CANVAS_MULTIPLE, round(ch * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
            keep = front_trim_to_grid(context_frames.shape[0],
                                      max_frames=min(max_context_frames, frame_count))
            if keep and pin_context:
                # motion-pin the SAME visible tail on the timeline (cut-correct:
                # these are exactly the frames the viewer just saw)
                ensure_patched()
                pin_frames = h3._resize(context_frames[-keep:], width, height, "disabled")
                zp = vae.encode(pin_frames)
                k_lat = video_latent_t(keep)
                shift = -keep if anchor_mode == "before" else 0
                pin_positions = set()
                for j, off in enumerate(pixel_tail_offsets(k_lat)):
                    keyframes.append({"resolved_frame_index": 0, MC_KEY: off + shift,
                                      "latent": zp[:, :, j:j + 1].clone()})
                    pin_positions.add(off + shift)
                kept_kfs = []
                for kf in keyframes:
                    p = kf.get(MC_KEY, kf["resolved_frame_index"])
                    if "image" in kf and p in pin_positions:
                        print(f"[SyntaxMiniMaxH3ContextToVideo] frame at {p} superseded "
                              f"by the pinned context tail")
                        continue
                    kept_kfs.append(kf)
                keyframes = kept_kfs
                if anchor_mode != "before":
                    trim_frames = keep
            if keep:
                frames = h3._resize(context_frames[-keep:], cw, ch, "disabled")
                z = vae.encode(frames)
                audio_latent, ref_audio_t = (None, 0)
                if context_audio is not None:
                    audio_latent, ref_audio_t = encode_ref_audio(audio_vae, context_audio)
                    ref_items.append({"type": "audio"})
                sample_idx = list(range(0, frames.shape[0], FPS // 2))
                ref_items.append({"type": "video", "data": frames[sample_idx],
                                  "timestamps": [i / 2.0 for i in range(len(sample_idx))]})
                ref_blocks.append({"kind": "video_audio" if ref_audio_t else "video",
                                   "latent_t": z.shape[2], "latent_h": ch // 16, "latent_w": cw // 16,
                                   "ref_audio_t": ref_audio_t, "latent": z, "audio_latent": audio_latent})

        if ref_audio is not None:
            audio_latent, ref_audio_t = encode_ref_audio(audio_vae, ref_audio)
            ref_items.append({"type": "audio"})
            ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t,
                               "audio_latent": audio_latent})

        # --- tokenize: identity refs keep <Picture 1..N>; anchor/injected frames
        #     come AFTER them so prompt numbering never shifts when seams engage
        anchor_imgs = [kf.pop("image") for kf in keyframes if "image" in kf]
        if ref_blocks:
            identity_items = [it for it in ref_items if it["type"] == "image"]
            av_items = [it for it in ref_items if it["type"] != "image"]
            items = (identity_items
                     + [{"type": "image", "data": img} for img in anchor_imgs]
                     + av_items)
            tokens = clip.tokenize(prompt, minimax_ref_items=items)
        else:
            tokens = clip.tokenize(prompt, images=anchor_imgs)
        cond = clip.encode_from_tokens_scheduled(tokens)

        values = {}
        if keyframes:
            values["minimax_keyframes"] = keyframes
            values["minimax_frame_count"] = frame_count
        if ref_blocks:
            carriers = build_carrier_blocks(keyframes, height // 16, width // 16) if keyframes else []
            values["minimax_refs"] = carriers + ref_blocks
        if values:
            cond = node_helpers.conditioning_set_values(cond, values)
        return (cond, latent, trim_frames)
