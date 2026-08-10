# MiniMax H3 Audio-Lock + Shot-Context Conditioning — Design Spec

**Date:** 2026-08-10
**Target pack:** `G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes` (local commits only — NO pushes)
**Hard constraints:** No ComfyUI core edits. No GitHub pushes. Local ComfyUI install only.
**Consumer workflow:** `minimax_3pass.json` (3-pass MiniMax H3 fl2va: base sample → latent upscale → refine → latent upscale → refine, Spectrum wrapper on pass 3), multi-cut music-video pipeline (Kitchen Noise style: per-shot clips spliced via IDV2V nodes).

---

## 1. Problem

Two capabilities are missing from the 3-pass MiniMax H3 pipeline:

1. **Reference audio with true pass-through.** The model jointly generates video+audio; there is no way to make a shot's audio *be* a chosen segment of a real song while the video is generated in sync with it. Conditioning (ref2va `<Audio j>`) and post-hoc muxing were both considered and rejected: conditioning does not guarantee output audio matches, muxing does not influence the video at all.
2. **Shot-to-shot context.** In the multi-cut system each shot is generated independently (first-frame anchor only). The model has no knowledge of the previous shot's content, causing continuity drift (wardrobe, lighting, motion direction).

## 2. Research findings (all verified against local source)

- **AV latent:** `NestedTensor((video [B,24,T,H/16,W/16], audio [B,32,2,audio_t]))`; audio has no spatial axis; 40 latent fps, audio VAE at 32 kHz (`comfy_extras/nodes_minimax_h3.py:70-76,200-208`).
- **Frame grid:** frame counts snap to 17k+5 (5, 22, 39, …). A 22-frame context clip passes the ref-video trim (`while n % 17 != 5: n -= 1`) untouched; `video_latent_t(22) = 7` (`nodes_minimax_h3.py:33-46,249-253`).
- **Nested denoise masks are natively supported by sampling.** `comfy/samplers.py:1295-1312`: `denoise_mask.is_nested → unbind()`, members padded with ones, packed with `pack_latents`, applied as the standard inpaint blend each step (`samplers.py:634-642`). Nothing in core wires this to MiniMax H3 — a custom node attaching a nested `noise_mask` to the latent dict is sufficient.
- **Conditioning entry points** (`model_base.py:2067-2111`, class `MiniMaxH3.extra_conds`):
  - `minimax_keyframes` → `payload["keyframes"]` + `cond_video_latents` (fl2va; keyframe rows share the target spatial grid and are pinned to target time coords).
  - `minimax_refs` → `payload["refs"]` + **overwrites** `cond_video_latents` (`model_base.py:2098`) and sets `cond_audio_latents`. This overwrite is why fl2va + ref2va cannot combine natively.
  - Ref block schema: `{"kind": "image"|"audio"|"video"|"video_audio", "latent", "audio_latent", "latent_t", "latent_h", "latent_w", "ref_audio_t"}`.
- **`PackedLayout` refs loop ignores unknown kinds** (`comfy/ldm/minimax/model.py:336-377`): only `image`/`audio`/`video`/`video_audio` branches exist; an unrecognized kind adds no segments and reads no other keys. Row fill order in `_forward` is: text → keyframe `cond` rows → ref rows (list order) → target audio → target video, with `cond`/`ref_img`/`video` all drawing sequentially from concatenated `_cond_video_rows` + target embed (`model.py:591-599,470-483`).
- **Tokenizer branches** (`comfy/text_encoders/minimax.py:141-181`): `minimax_ref_items` and `images` are mutually exclusive; both present images as `"<Picture i>: "` + vision block, so keyframes can be presented via ref_items type `"image"` with token-identical results. Ref videos are presented at 2 fps with timestamps; ref audio gets an `<Audio j>` label only.
- **Timesteps:** per-segment; `t_a = 1 − time_shift_sigma(sigma_v, shift_v, shift_a)` with both shifts read from `transformer_options["minimax_h3_sigma_shift_video"/"minimax_h3_sigma_shift_audio"]` (`model.py:527-542`). Shifts do not move the endpoints (σ=1 maps to 1), so a locked-clean audio stream is mislabeled "noisy" at the earliest steps regardless of shift — an empirical test point, not a design blocker (locked rows' predictions are discarded by the mask blend).
- **3-pass audio survival:** `MiniMaxH3VideoLatentUpscale` (avtools pack — ours, editable) passes the audio member through byte-for-byte and rescales keyframe cond latents in lockstep. Passes 2/3 currently rebuild conditioning fl2va-only (workflow nodes 184/191), and KSamplerAdvanced re-noises/re-denoises the audio stream — so both new nodes must be usable at every pass.
- **Prior art:** core's LTXAV model implements exactly this audio-lock pattern via `audio_denoise_mask` (`model_base.py:1159-1218`); MiniMax H3 never received the wiring.

## 3. Design

Two independent nodes in ComfyUI-SyntaxNodes, delivered in phases. They compose in one workflow but neither depends on the other.

### Phase 1 — `SyntaxMiniMaxH3AudioLock`

New file `minimax_h3_audio_lock.py`, registered in `_NODE_SPECS` (`__init__.py`), category `SyntaxNodes/MiniMaxH3`.

| | |
|---|---|
| **Inputs (required)** | `latent` (LATENT, AV nested), `audio` (AUDIO), `audio_vae` (VAE) |
| **Inputs (optional)** | `lock_strength` (FLOAT 0.0–1.0, default 1.0), `fit` (COMBO `trim_pad` \| `error_on_mismatch`, default `trim_pad`) |
| **Outputs** | `LATENT` (audio member replaced, `noise_mask` attached), `AUDIO` (fitted waveform for final mux) |

Behavior:
1. Resample waveform to `getattr(audio_vae, "audio_sample_rate", 32000)` (mirror `_encode_ref_audio`, `nodes_minimax_h3.py:200-208`).
2. Fit duration to `audio_t / 40` s: trim tail / zero-pad tail (`trim_pad`), or raise (`error_on_mismatch`).
3. `z = audio_vae.encode(waveform[:1].movedim(1, -1))` → `[1,32,2,T]`; final trim/pad in latent space to exactly `audio_t`; hard error with expected-vs-got on any residual mismatch.
4. Output latent: `{"samples": NestedTensor((video, z)), "noise_mask": NestedTensor((ones(video-broadcast shape), (1.0 − lock_strength) · ones(audio-broadcast shape)))}`. `lock_strength=1.0` → audio frozen (bit-exact pass-through after decode); fractional values allow partial regeneration.
5. Copy any other latent-dict keys through unchanged.

3-pass integration: apply before pass 1. For passes 2/3, default recipe is to **re-apply the node after each `MiniMaxH3VideoLatentUpscale`** (re-splices the same audio + fresh mask; zero-risk). Optionally, additionally make the avtools upscale node preserve `noise_mask` (our pack, one line) — nice-to-have, not required. Timestep-labeling mitigation via core `MiniMaxH3SigmaShift` (small `shift_audio`) is a **test variable**, not part of the node.

### Phase 2 — `SyntaxMiniMaxH3ContextToVideo`

New file `minimax_h3_context.py`, same registration pattern. A combined fl2va + ref2va conditioning builder mirroring `MiniMaxH3ImageToVideo` + `MiniMaxH3ReferenceToVideo`.

| | |
|---|---|
| **Inputs (required)** | `clip`, `vae`, `audio_vae`, `prompt` (STRING multiline), `width`, `height`, `length` |
| **Inputs (optional)** | `first_frame` (IMAGE), `last_frame` (IMAGE), `context_frames` (IMAGE batch — last N frames of previous shot), `context_audio` (AUDIO, pairs with context_frames), `ref_audio` (AUDIO), `context_size` (COMBO `match` \| `max`, default `match`) |
| **Outputs** | `positive` (CONDITIONING), `LATENT` (empty AV latent) |

Behavior:
1. **Keyframes:** identical to core fl2va (`nodes_minimax_h3.py:126-150`): first_frame stretch-resized (anchor), last_frame cover-cropped, VAE-encoded, `resolved_frame_index` 0 / frame_count−1.
2. **Context frames:** resized per core ref-video canvas policy (`adapt_canvas`, downscale-only), trimmed **from the front** to n % 17 == 5 (keep the frames nearest the cut; error if < 5), VAE-encoded → ref block kind `"video"` (or `"video_audio"` with encoded `context_audio`). Qwen presentation at 2 fps with timestamps, exactly as core (`nodes_minimax_h3.py:235-267`).
3. **Ref audio:** encoded as kind `"audio"` block (`<Audio j>`).
4. **Tokenization:** single `minimax_ref_items` list — keyframe images first as type `"image"` (`<Picture i>`, token-identical to fl2va's `images=` path per `minimax.py:153-179`), then context video (+audio label), then standalone audio. `clip.tokenize(prompt, minimax_ref_items=ref_items)`.
5. **Carrier trick (core-overwrite workaround):** set conditioning values
   - `minimax_keyframes` = keyframes, `minimax_frame_count` = frame_count,
   - `minimax_refs` = `[carrier blocks] + [real ref blocks]`, where each carrier is `{"kind": "syntax_kf_carrier", "latent": kf_latent, "latent_t": 1, "latent_h": target_h//16, "latent_w": target_w//16, "ref_audio_t": 0}` (defensive dims for third-party consumers such as the Spectrum pack's `topology_signature`).
   - Effect: `model_base.py:2098` rebuilds `cond_video_latents = [keyframe latents…, context latents…]`, matching `PackedLayout`'s consumption order (keyframe `cond` segments precede ref segments; carriers create no segments). `cond_audio_latents` comes only from real ref blocks. Keyframe-only usage (no refs) emits **no** `minimax_refs` key and degrades to exact core fl2va behavior.
6. **Prompting contract:** the prompt should reference `<Video 1>` (context) / `<Audio 1>` / `<Picture 1>` tags, same as core ref2va.

Multi-cut recipe per shot N: `first_frame` = IDV2V splice/anchor frame; `context_frames` = last 22 frames of shot N−1 (decoded); AudioLock with the song sliced to shot N's time range; this node also replaces the fl2va conditioning rebuilds at passes 2/3 (workflow nodes 184/191), with keyframe latents at the upscaled resolution.

## 4. Error handling

- AudioLock: non-nested latent input → clear error ("expected MiniMax H3 AV latent"); silent audio (all-zero waveform) → allowed (valid creative choice); sample-rate resample always applied.
- ContextToVideo: context_frames < 5 → error; both `context_audio` set and `context_frames` unset → error (audio must pair); oversized context (> frame_count) trimmed from the front with a console warning; no keyframes and no refs → plain t2va conditioning (valid).
- Both nodes never mutate core structures in place; conditioning updated via `node_helpers.conditioning_set_values`.

## 5. Testing plan (headless API against local ComfyUI, mv_work probe-script pattern)

| # | Test | Pass criterion |
|---|---|---|
| T1 | Mask plumbing: lock → sample 2 steps → `VAEDecodeAudio` | Waveform ≡ pure audio-VAE encode/decode roundtrip of the reference |
| T2 | 3-pass survival: full 3-pass with re-applied lock | Audio still ≡ roundtrip; video coherent |
| T3 | Sync quality: real lyric segment; default vs small `shift_audio` | Visible lip/beat alignment; pick default recommendation |
| T4 | Carrier unit: combined keyframe+context cond, 1 step | No shape/row-count errors; with-vs-without refs both run |
| T5 | Continuity A/B: consecutive shots ± 22-frame context | Improved wardrobe/lighting/motion continuity |
| T6 | Spectrum compat: pass 3 with `SpectrumApplyMiniMaxH3` + carriers | No crash; topology signature stable across steps |

Each phase lands independently: Phase 1 is testable and useful (singing clips) before Phase 2 starts.

## 6. Out of scope

- ComfyUI core changes of any kind (including the LTXAV-style `audio_denoise_mask` for H3 — the nested `noise_mask` path achieves the same without core edits).
- Pushing to GitHub (SyntaxNodes has a public remote; all commits stay local).
- Changes to comfy-cloud workflows; this is local-install only.
- Automatic song-slicing per shot (existing mv_work tooling already slices audio; the node consumes pre-sliced AUDIO).
