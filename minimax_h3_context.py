"""Combined fl2va + ref2va conditioning for MiniMax H3.

Gives the multi-cut system shot-to-shot memory: first/last-frame keyframe
anchors PLUS previous-shot context frames (last 22 by default — 22 % 17 == 5,
so they pass the H3 ref-video grid untrimmed) and optional audio references,
in one conditioning. Core cannot combine minimax_keyframes with minimax_refs
(model_base.py:2098 overwrites cond_video_latents); carrier ref blocks
restore the keyframe latents in consumption order. With no context/ref
inputs this degrades to core fl2va exactly.

Prompting: reference the context as <Video 1>, its soundtrack / standalone
audio as <Audio j>, keyframes appear as <Picture i> — same contract as core
MiniMaxH3ReferenceToVideo.
"""
import math

try:
    from .minimax_h3_shared import FPS, front_trim_to_grid, build_carrier_blocks
except ImportError:  # direct import in unit tests
    from minimax_h3_shared import FPS, front_trim_to_grid, build_carrier_blocks


class SyntaxMiniMaxH3ContextToVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "audio_vae": ("VAE",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "width": ("INT", {"default": 1344, "min": 32, "max": 8192, "step": 32}),
                "height": ("INT", {"default": 768, "min": 32, "max": 8192, "step": 32}),
                "length": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 17}),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "ref_image_1": ("IMAGE", {"tooltip": "Identity reference (<Picture i>), like core ref2va — use for seed shots with no previous video"}),
                "ref_image_2": ("IMAGE", {"tooltip": "Second identity reference (<Picture i>)"}),
                "ref_image_3": ("IMAGE",),
                "ref_image_4": ("IMAGE",),
                "context_frames": ("IMAGE", {"tooltip": "Previous shot (whole clip is fine); the tail is kept, trimmed to the 17k+5 grid (22 frames pass untouched)"}),
                "context_audio": ("AUDIO", {"tooltip": "Soundtrack aligned with context_frames"}),
                "ref_audio": ("AUDIO",),
                "context_size": (["match", "max"], {"default": "match",
                    "tooltip": "'match' downscales context toward the generation's pixel area (cheaper); 'max' keeps the 768-short-edge ref canvas"}),
                "max_context_frames": ("INT", {"default": 22, "min": 5, "max": 362, "step": 17,
                    "tooltip": "How many trailing frames of context_frames to use (snapped down to the 17k+5 grid)"}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "latent")
    FUNCTION = "build"
    CATEGORY = "SyntaxNodes/MiniMaxH3"
    DESCRIPTION = ("fl2va keyframe anchors + previous-shot context refs in one conditioning. "
                   "Reference the context as <Video 1> (and audio as <Audio 1>) in the prompt.")

    def build(self, clip, vae, audio_vae, prompt, width, height, length,
              first_frame=None, last_frame=None, ref_image_1=None, ref_image_2=None,
              ref_image_3=None, ref_image_4=None,
              context_frames=None, context_audio=None, ref_audio=None,
              context_size="match", max_context_frames=22):
        # Lazy: inside ComfyUI these are already loaded; importing at module
        # top would boot the whole app during unit test collection.
        import comfy_extras.nodes_minimax_h3 as h3
        import node_helpers

        # A context batch under 5 frames can't sit on the 17k+5 grid; treat it
        # as "no previous shot" (SyntaxLoadPrevShot emits a tiny placeholder at
        # index 0 so one workflow can serve every shot in a chain).
        if context_frames is not None and context_frames.shape[0] < 5:
            print("[SyntaxMiniMaxH3ContextToVideo] context has <5 frames — ignoring "
                  "(no previous shot)")
            context_frames, context_audio = None, None
        if context_audio is not None and context_frames is None:
            raise ValueError("context_audio requires context_frames (it is the previous shot's soundtrack)")

        latent, frame_count = h3._empty_av_latent(width, height, length)
        encode_ref_audio = h3.MiniMaxH3ReferenceToVideo._encode_ref_audio

        # keyframes: mirrors core fl2va exactly (nodes_minimax_h3.py:128-146)
        keyframes, kf_images = [], []
        if first_frame is not None:
            img = h3._resize(first_frame[:1], width, height, "disabled")
            kf_images.append(img)
            keyframes.append({"resolved_frame_index": 0, "image": img})
        if last_frame is not None:
            img = h3._resize(last_frame[:1], width, height, "center")
            kf_images.append(img)
            keyframes.append({"resolved_frame_index": frame_count - 1, "image": img})

        ref_items, ref_blocks = [], []

        # identity reference images: mirrors core ref2va (nodes_minimax_h3.py:218-232)
        for img in (ref_image_1, ref_image_2, ref_image_3, ref_image_4):
            if img is None:
                continue
            ih, iw = img.shape[1], img.shape[2]
            if context_size == "match":
                scale = min(1.0, math.sqrt((width * height) / (iw * ih)))
            else:
                scale = min(1.0, h3.REF_IMAGE_SHORT_EDGE / min(iw, ih))
            tw = max(h3.CANVAS_MULTIPLE, round(iw * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
            th = max(h3.CANVAS_MULTIPLE, round(ih * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
            resized = h3._resize(img[:1], tw, th, "disabled")
            ref_items.append({"type": "image", "data": resized})
            ref_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16,
                               "latent": vae.encode(resized)})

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
            if keep == 0:
                raise ValueError("MiniMax H3 context needs at least 5 frames (~0.2s at 24 fps)")
            if keep < context_frames.shape[0]:
                print(f"[SyntaxMiniMaxH3ContextToVideo] keeping last {keep} of "
                      f"{context_frames.shape[0]} context frames (17k+5 grid)")
            frames = h3._resize(context_frames[-keep:], cw, ch, "disabled")
            z = vae.encode(frames)
            audio_latent, ref_audio_t = (None, 0)
            if context_audio is not None:
                audio_latent, ref_audio_t = encode_ref_audio(audio_vae, context_audio)
                ref_items.append({"type": "audio"})  # <Audio j> label precedes its <Video k>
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

        # No refs -> exact core fl2va tokenization. With refs, keyframes are
        # presented as <Picture i> ref items - token-identical to the images=
        # path (comfy/text_encoders/minimax.py:153-179).
        if ref_blocks:
            items = [{"type": "image", "data": img} for img in kf_images] + ref_items
            tokens = clip.tokenize(prompt, minimax_ref_items=items)
        else:
            tokens = clip.tokenize(prompt, images=kf_images)
        cond = clip.encode_from_tokens_scheduled(tokens)

        values = {}
        if keyframes:
            for kf in keyframes:
                kf["latent"] = vae.encode(kf.pop("image"))
            values["minimax_keyframes"] = keyframes
            values["minimax_frame_count"] = frame_count
        if ref_blocks:
            carriers = build_carrier_blocks(keyframes, height // 16, width // 16) if keyframes else []
            values["minimax_refs"] = carriers + ref_blocks
        if values:
            cond = node_helpers.conditioning_set_values(cond, values)
        return (cond, latent)
