"""Runtime layout patch enabling interior keyframe pinning + audio timeline
remap for MiniMax H3 motion context (clip chaining).

Stock ComfyUI only anchors keyframes at the first or last pixel frame
(comfy/ldm/minimax/model.py:318-323 raises on anything else). For seamless
clip chaining we pin the previous clip's tail LATENT frames at interior
timeline coordinates of the new clip, so motion (velocity, not just position)
carries across the boundary. Mechanism modeled on NikoDemon80's
ComfyUI-H3-Motion-Context, reimplemented natively:

- Keyframe dicts keep ``resolved_frame_index: 0`` so every stock code path
  stays valid; the true pixel index rides in a side-channel key. After the
  stock ``PackedLayout.__init__`` runs, this wrapper rewrites the pinned cond
  rows' time coordinate to ``text_len + FRAME_RESCALE * pixel_index`` — the
  exact generalization of both stock branches (frame 0 gives ``text_len``;
  the last frame gives ``text_len + sum(spans) - FRAME_RESCALE`` because
  ``sum(spans) == FRAME_RESCALE * frame_count``).
- Audio refs carrying the audio side-channel key get their whole ref_audio
  row block shifted uniformly so the window ENDS at the target clip's audio
  origin + ``FRAME_RESCALE * end_pixel_frame`` — genuine timeline overlap
  instead of "a separate clip that sounds similar".

This monkeypatches the PackedLayout class AT RUNTIME (no core files are
modified). The patch is lazy (installed on first node execution), idempotent,
and self-testing: if core's layout changes shape, installation fails loudly
instead of silently degrading output.
"""

import torch

MC_KEY = "syntax_motion_index"
MC_AUDIO_KEY = "syntax_motion_audio_end"

_orig_init = None


def _make_patched_init(mm, orig_init):
    FRAME_RESCALE = mm.FRAME_RESCALE

    def _patched_init(self, text_len, latent_t, latent_h, latent_w, audio_t,
                      keyframes=None, refs=None, frame_count=None):
        orig_init(self, text_len, latent_t, latent_h, latent_w, audio_t,
                  keyframes=keyframes, refs=refs, frame_count=frame_count)

        # interior keyframe pins: rewrite cond-row time coords
        if keyframes:
            pins = [kf.get(MC_KEY) for kf in keyframes]
            if any(p is not None for p in pins):
                cond_segs = [(a, b) for a, b, k in self.segments if k == "cond"]
                if len(cond_segs) != len(keyframes):
                    raise RuntimeError(
                        f"motion-context patch: {len(cond_segs)} cond segments for "
                        f"{len(keyframes)} keyframes — core layout changed, refusing")
                for (a, b), p in zip(cond_segs, pins):
                    if p is not None:
                        self.position_ids[a:b, 0] = float(text_len) + FRAME_RESCALE * float(p)

        # audio timeline remap: shift marked ref_audio blocks onto the target clock
        if refs:
            audio_refs = [r for r in refs
                          if r.get("kind") in ("audio", "video_audio")
                          and (r.get("ref_audio_t") or 0) > 0]
            if any(r.get(MC_AUDIO_KEY) is not None for r in audio_refs):
                ra_segs = [(a, b) for a, b, k in self.segments if k == "ref_audio"]
                if len(ra_segs) != len(audio_refs):
                    raise RuntimeError(
                        f"motion-context patch: {len(ra_segs)} ref_audio segments for "
                        f"{len(audio_refs)} audio refs — core layout changed, refusing")
                tgt = [(a, b) for a, b, k in self.segments if k == "audio"]
                target_origin = float(self.position_ids[tgt[0][0], 0].item())
                for (a, b), r in zip(ra_segs, audio_refs):
                    end_frame = r.get(MC_AUDIO_KEY)
                    if end_frame is None:
                        continue
                    rt = (b - a) // 2
                    cur_start = float(self.position_ids[a, 0].item())
                    desired_start = target_origin + FRAME_RESCALE * float(end_frame) - rt
                    self.position_ids[a:b, 0] += (desired_start - cur_start)

    _patched_init._syntax_mc_patch = True
    return _patched_init


def _self_test(mm, orig_init):
    """Fail loudly if the patched layout diverges from stock (or core changed)."""
    text_len, lt, lh, lw, at, fc = 10, 7, 28, 48, 65, 22

    class Stock(mm.PackedLayout):
        __init__ = orig_init

    kfs = [{"resolved_frame_index": 0, "latent": None},
           {"resolved_frame_index": fc - 1, "latent": None}]
    a = Stock(text_len, lt, lh, lw, at, keyframes=[dict(k) for k in kfs], frame_count=fc)
    b = mm.PackedLayout(text_len, lt, lh, lw, at, keyframes=[dict(k) for k in kfs], frame_count=fc)
    if a.segments != b.segments or not torch.equal(a.position_ids, b.position_ids):
        raise RuntimeError("motion-context patch: no-op case is not bit-identical to stock")

    pinned = [{"resolved_frame_index": 0, MC_KEY: 5, "latent": None}]
    c = mm.PackedLayout(text_len, lt, lh, lw, at, keyframes=pinned, frame_count=fc)
    seg = [(s, e) for s, e, k in c.segments if k == "cond"][0]
    want = float(text_len) + mm.FRAME_RESCALE * 5.0
    if abs(float(c.position_ids[seg[0], 0]) - want) > 1e-9:
        raise RuntimeError("motion-context patch: pinned cond_t mismatch")

    ar = [{"kind": "audio", "ref_audio_t": 20, "audio_latent": None, MC_AUDIO_KEY: 22}]
    d = mm.PackedLayout(text_len, lt, lh, lw, at, refs=ar, frame_count=fc)
    ra = [(s, e) for s, e, k in d.segments if k == "ref_audio"][0]
    tgt = [(s, e) for s, e, k in d.segments if k == "audio"][0]
    origin = float(d.position_ids[tgt[0], 0])
    got_end = float(d.position_ids[ra[0], 0]) + 20  # start + rt
    want_end = origin + mm.FRAME_RESCALE * 22.0
    if abs(got_end - want_end) > 1e-9:
        raise RuntimeError("motion-context patch: audio window end mismatch")


def ensure_patched():
    """Install the layout patch once. Safe to call from every node execution."""
    global _orig_init
    import comfy.ldm.minimax.model as mm

    if getattr(mm.PackedLayout.__init__, "_syntax_mc_patch", False):
        return
    _orig_init = mm.PackedLayout.__init__
    mm.PackedLayout.__init__ = _make_patched_init(mm, _orig_init)
    try:
        _self_test(mm, _orig_init)
    except Exception:
        mm.PackedLayout.__init__ = _orig_init  # roll back — never run degraded
        raise
    print("[SyntaxNodes] MiniMax H3 motion-context layout patch installed")
