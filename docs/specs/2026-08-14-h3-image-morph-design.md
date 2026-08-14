# MiniMax H3 Contextual Image-Morph Transition — Design Spec

**Date:** 2026-08-14
**Status:** Approved for planning
**Related:** `docs/specs/2026-08-10-minimax-audio-lock-context-design.md` (audio-lock + shot-context seam), `minimax_h3_context.py` (the ContextToVideo seam), `minimax_h3_motion_patch.py` (interior keyframe pinning).

## Goal

A drop-two-images workflow that produces a short transition clip in which the two
images **visibly mix** across the window. Drop image A (e.g. a flower) and image
B (e.g. a woman); the ~22-frame clip morphs A→B and, crucially, its interior
frames pass through genuine **mixed** states where both elements coexist — not a
straight shapeshift, and not a `<Picture>` composite.

## Why this is a distinct mechanism (the core insight)

Two images can "meet" in three completely different places in H3, and only one
gives element mixing:

1. **Text LERP** — interpolates the *prompt embeddings*. No pixels of either
   image are involved, so nothing visually mixes. (Tried; felt empty.)
2. **`<Picture>` refs (Ref2VA / MultiRef)** — bolts A and B on as *identity*
   references. The model tends to *composite* them ("woman holding flower")
   rather than *blend* them. (Rejected as "hacking them in as reference images".)
3. **Latent / keyframe anchors** — the encoded *pixels* of A and B, pinned into
   the timeline as conditioning rows. Blend **these** and the mix is of real
   image content, integrated through the same seam/keyframe path the pack already
   uses. **This is the target.**

A latent slerp of a flower and a woman, decoded, is a genuine fused image; pinned
as a keyframe anchor, H3 denoises around it into a coherent frame that carries
both elements. The morph therefore *passes through* a real mix instead of taking
the shortest path from A to B.

## Architecture

One new node plus one example workflow. The node reuses existing pack helpers;
no ComfyUI core edits.

### Node: `SyntaxMiniMaxH3ImageMorph`

Display name: `MiniMax H3 Image Morph (Syntax)`. Category: `SyntaxNodes/MiniMaxH3`.

**INPUT_TYPES**

Required:
- `clip` (CLIP), `vae` (VAE)
- `image_a` (IMAGE) — the "from" endpoint (frame 0)
- `image_b` (IMAGE) — the "to" endpoint (last frame)
- `width` (INT, default 864, step 32), `height` (INT, default 480, step 32)
- `length` (INT, default 22, min 5, max 3600, step 17) — snapped to the 17k+5 grid
- `waypoints` (INT, default 3, min 0, max 15) — interior slerp anchors
- `blend_curve` (["linear", "ease"], default "ease") — alpha schedule across the window

Optional:
- `prompt_a` (STRING, multiline) / `prompt_b` (STRING, multiline) — if both given,
  the text conditioning LERPs alongside the visual blend; if only one (or neither)
  is given, that single prompt (or empty) is used unblended.
- `audio_vae` (VAE) / `ref_audio` (AUDIO) — optional audio reference block.

**RETURN_TYPES:** `("CONDITIONING", "LATENT")` → `("positive", "latent")`. Feed a
standard guider/sampler; decode to the transition clip.

**Algorithm**

1. `frame_count = align_frame_count(length)`; build the empty AV latent via
   `h3._empty_av_latent(width, height, length)`.
2. Resize A and B to `width×height` (`h3._resize`, "disabled"/"center" as fl2va
   does) and encode **once each**: `lat_a = vae.encode(img_a)`, `lat_b = vae.encode(img_b)`.
3. **Endpoints (standard fl2va image anchors):**
   - keyframe `{resolved_frame_index: 0, latent: lat_a, image: img_a}`
   - keyframe `{resolved_frame_index: frame_count-1, latent: lat_b, image: img_b}`
   These are tokenized as anchor images (the model expects first/last frames).
4. **Interior waypoints (latent-only slerp pins — the mix):** for `i` in
   `1..waypoints`, compute `alpha = curve(i/(waypoints+1))` and
   `pos = round(alpha * (frame_count-1))`, then
   `lat = slerp(alpha, lat_a, lat_b)` and append a keyframe
   `{resolved_frame_index: 0, MC_KEY: pos, latent: lat}` **with no `image` key**.
   Omitting `image` means the waypoint contributes its blended latent at `pos`
   through the keyframe/carrier path but is **not** tokenized as a `<Picture>` —
   i.e. pure contextual anchor, not a ref. `ensure_patched()` enables the
   interior-position pin (`MC_KEY`) via `minimax_h3_motion_patch`.
   Collision guard: if a waypoint `pos` lands on 0 or `frame_count-1`, drop it
   (endpoints own those slots).
5. **Text:** tokenize+encode `prompt_a` and (if given) `prompt_b`; if both,
   `cond = lerp_conditioning(cond_a, cond_b, 0.5)` (nearer-endpoint dict handling
   already correct for H3 token tags). Anchor images from step 3 are tokenized
   with the cond (same `images=`/`minimax_ref_items` path as the seam).
6. **Combine keyframes with any refs via carriers:** attach
   `minimax_keyframes` + `minimax_frame_count`; if `ref_audio` present, build its
   ref block and prepend `build_carrier_blocks(keyframes, ...)` so the pinned
   keyframe latents survive `model_base.py:2098` (the carrier trick, proven in
   `test_carrier_layout.py`).
7. Return `(cond, latent)`.

**Reused helpers (no reinvention):** `slerp` (prompt_travel_sampler_node.py),
`lerp_conditioning` (style_travel.py), `align_frame_count` / `build_carrier_blocks`
(minimax_h3_shared.py), `MC_KEY` / `ensure_patched` (minimax_h3_motion_patch.py),
`_empty_av_latent` / `_resize` (comfy_extras.nodes_minimax_h3).

### Workflow: `Syntax_H3_ImageMorph.json`

`LoadImage A` + `LoadImage B` → `SyntaxMiniMaxH3ImageMorph` → BasicGuider +
turbo sampler stack (same UNET/LoRA/scheduler as `Syntax_H3_LongForm.json`) →
`VAEDecode` → `CreateVideo` (24 fps) → `SaveVideo`. Regenerable while tuning
`waypoints` / `blend_curve` on a fixed A/B pair. Built by extending
`tools/make_longform_workflow.py` primitives (or a small sibling generator).

## Seam boundary tightening (folded in)

The "hair off" transition reported on the longform bridge is the motion-pin
offset. While implementing, verify `pixel_tail_offsets` alignment and the
first/last anchor frame indices against the 17k+5 grid so pinned frames land
exactly on pattern boundaries. Fix only if a concrete misalignment is found;
otherwise record that it was checked.

## Testing

1. **No-GPU unit test** (`tests/test_image_morph.py`, plain asserts):
   - `slerp(0, a, b) == a`, `slerp(1, a, b) == b` (endpoints exact).
   - `waypoints=3` yields 3 interior keyframes at distinct positions in
     `1..frame_count-2`, each latent-only (no `image` key), each carrying `MC_KEY`.
   - `blend_curve` "ease" vs "linear" produce monotonic, endpoint-anchored alpha
     schedules.
   - keyframe list + carrier ordering well-formed (endpoints tokenized, interior
     not).
2. **Headless API smoke** (`tests/api/t_image_morph.py`, ComfyUI up): real model,
   2 steps, 22 frames, `waypoints=3`; asserts the graph samples without shape
   errors and the decoded mid-frame is neither pure A nor pure B (a mix).
3. **Visual check (user):** drop a flower + a woman, generate, confirm interior
   frames read as a genuine mix; tune `waypoints`/`blend_curve`.

## Defaults (approved)

- `length` 22, `waypoints` 3, `blend_curve` "ease", text LERP **on** when both
  prompts supplied (off otherwise). Node name `SyntaxMiniMaxH3ImageMorph`.

## Out of scope (v1)

- Per-frame continuous latent ramp at every frame (rigid; waypoints + model
  interpolation is the chosen approach).
- Pixel-crossfade waypoints (latent slerp chosen; pixel mode can be a later knob).
- Auto-insertion into the longform chain (this ships standalone first; once it
  reads right it drops in as the bridge shot).
- Audio morphing (audio is a single optional ref block, not blended).

## License note

Clean-room: this reuses the pack's own helpers and H3 core APIs only. No code is
taken from GPL-licensed third-party H3 forks; the mechanism (latent-slerp
keyframe pinning) is independently designed.
