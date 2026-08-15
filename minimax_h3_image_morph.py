"""Two-image contextual morph for MiniMax H3 (SyntaxNodes).

Drop image A and image B; produce a short clip in which BOTH elements are
genuinely present across the transition and hand off over time (A -> both -> B).
The two CLEAN latents are pinned as SEPARATE conditioning anchors, NOT blended:
across a central overlap band the same output frames are conditioned by both
(separate token rows at the same RoPE t coexist without averaging), so a video
model renders both elements rather than a dissolve. Never a slerp, never a
<Picture> ref: A and B are the fl2va first/last anchors, and interior anchors
are latent-only keyframes pinned via the runtime layout patch.

Optional prompt_a/prompt_b LERP the text conditioning alongside the visual handoff.
"""

try:
    from .minimax_h3_shared import build_carrier_blocks, morph_copresence_keyframes
    from .minimax_h3_motion_patch import MC_KEY, ensure_patched
    from .style_travel import lerp_conditioning
except ImportError:  # direct import in unit tests
    from minimax_h3_shared import build_carrier_blocks, morph_copresence_keyframes
    from minimax_h3_motion_patch import MC_KEY, ensure_patched
    from style_travel import lerp_conditioning


class SyntaxMiniMaxH3ImageMorph:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "image_a": ("IMAGE", {"tooltip": "The 'from' endpoint (frame 0)"}),
                "image_b": ("IMAGE", {"tooltip": "The 'to' endpoint (last frame)"}),
                "width": ("INT", {"default": 864, "min": 32, "max": 8192, "step": 32}),
                "height": ("INT", {"default": 480, "min": 32, "max": 8192, "step": 32}),
                "length": ("INT", {"default": 22, "min": 5, "max": 3600, "step": 17,
                    "tooltip": "Clip frames (snapped to the 17k+5 grid)"}),
                "anchors": ("INT", {"default": 6, "min": 0, "max": 30,
                    "tooltip": "Interior anchor points where the clean latents are pinned"}),
                "overlap": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Central fraction of the clip where BOTH images are pinned "
                               "(0 = hard handoff, 1 = both present the whole clip)"}),
            },
            "optional": {
                "prompt_a": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "prompt_b": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "audio_vae": ("VAE",),
                "ref_audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "latent")
    FUNCTION = "build"
    CATEGORY = "SyntaxNodes/MiniMaxH3"
    DESCRIPTION = ("Two-image transition where BOTH elements are present and hand off "
                   "over time (A -> both -> B): the two clean latents are pinned as "
                   "separate co-present anchors, never blended and never <Picture> refs.")

    def build(self, clip, vae, image_a, image_b, width, height, length,
              anchors, overlap, prompt_a="", prompt_b="",
              audio_vae=None, ref_audio=None):
        # Lazy: inside ComfyUI these are already loaded; importing at module top
        # would boot the whole app during unit-test collection.
        import comfy_extras.nodes_minimax_h3 as h3
        import node_helpers

        latent, frame_count = h3._empty_av_latent(width, height, length)

        img_a = h3._resize(image_a[:1], width, height, "disabled")
        img_b = h3._resize(image_b[:1], width, height, "center")
        lat_a = vae.encode(img_a)
        lat_b = vae.encode(img_b)

        # endpoints: standard fl2va image anchors (tokenized as <Picture>)
        keyframes = [
            {"resolved_frame_index": 0, "latent": lat_a, "image": img_a},
            {"resolved_frame_index": frame_count - 1, "latent": lat_b, "image": img_b},
        ]
        # interior: the two CLEAN latents pinned as co-present anchors (A -> both
        # -> B), latent-only, via MC_KEY. Never blended.
        interior = morph_copresence_keyframes(lat_a, lat_b, frame_count,
                                              anchors, overlap, MC_KEY)
        if interior:
            ensure_patched()
            keyframes.extend(interior)

        # optional audio reference block
        ref_items, ref_blocks = [], []
        if ref_audio is not None:
            if audio_vae is None:
                raise ValueError("ref_audio needs audio_vae")
            audio_latent, ref_audio_t = h3.MiniMaxH3ReferenceToVideo._encode_ref_audio(
                audio_vae, ref_audio)
            ref_items.append({"type": "audio"})
            ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t,
                               "audio_latent": audio_latent})

        # tokenize the endpoint anchors; LERP two prompts if both are given
        anchor_imgs = [kf.pop("image") for kf in keyframes if "image" in kf]

        def encode(prompt):
            if ref_blocks:
                items = ([{"type": "image", "data": img} for img in anchor_imgs]
                         + ref_items)
                tokens = clip.tokenize(prompt, minimax_ref_items=items)
            else:
                tokens = clip.tokenize(prompt, images=anchor_imgs)
            return clip.encode_from_tokens_scheduled(tokens)

        if prompt_a and prompt_b:
            cond = lerp_conditioning(encode(prompt_a), encode(prompt_b), 0.5)
        else:
            cond = encode(prompt_a or prompt_b or "")

        values = {"minimax_keyframes": keyframes, "minimax_frame_count": frame_count}
        if ref_blocks:
            carriers = build_carrier_blocks(keyframes, height // 16, width // 16)
            values["minimax_refs"] = carriers + ref_blocks
        cond = node_helpers.conditioning_set_values(cond, values)
        return (cond, latent)
