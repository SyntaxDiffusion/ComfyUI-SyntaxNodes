"""Build Syntax_H3_LongForm.json — the chain-style long-form template.

Two visible shot blocks chained in the open (duplicate a block to extend):
per shot, GetShot hands the beat window + audio slice, Claude (your H3
prompt guide + chain addendum as system prompt) reacts to the previous
shot's final frame + identity refs, the ContextToVideo seam takes refs +
prev tail frames + prev latent (motion pin), AudioLock freezes the slice,
and a visible 4-step turbo sampler stack generates with TAEH3 live preview.
SaveShot caches each shot; AssembleTimeline cuts to the beat at the end.

Run: & "G:\comfyui build\venv\Scripts\python.exe" tools\make_longform_workflow.py
"""
import io
import json
import os

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = r"G:\comfyui build\ComfyUI\user\default\workflows\Syntax_H3_LongForm.json"

UNET = "minimax_h3_fl2va_pruned_fp8_scaled.safetensors"
TURBO = "minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy_resized_avg_rank_21_bf16.safetensors"
CLIPN = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
RUN_ID = "longform"

ADDENDUM = """

PIPELINE ADDENDUM — Syntax long-form chain (ONE shot per call):
- You write the prompt for ONE shot of a longer music video. The user prompt
  gives a beat-sheet hint and the shared concept.
- CONTINUATION shots: the FIRST tile of the attached image is the previous
  shot's final frame; the pipeline also injects the previous shot's tail as
  <Video 1> and pins its motion. First line of your output must be:
  "For the target video, the target video continues directly from the final
  frame of <Video 1>." Then begin the integrated_multimodal_description
  mid-action from that frame.
- OPENING SHOT: no previous shot; compose freely from the identity references
  and skip the alignment line.
- Remaining tiles of the attached image are the identity references, and in the
  conditioning they are <Picture 1>, <Picture 2>, ... in that order (the
  previous-shot frame, when present, is the LAST <Picture>, after the
  identities). Refer to recurring characters by their identity <Picture i>.
- The audio is LOCKED to a real song slice: keep overall_soundscape and
  non_diegetic minimal and music-consistent; describe on-screen PERFORMANCE.
- Output ONLY the final prompt text. No commentary, no markdown."""

HINTS = """\
# Beat-sheet hints — one per shot; Claude turns each into a full H3 prompt.
the main character turns to camera as the first phrase hits
wide shot, the scene opens up, movement follows the rhythm
close on her hands, the beat doubles, motion sharpens
she walks straight at the lens, the section peaks
"""

NOTE = """## Long-form chain — how it works
- Every shot is a visible block: its own seed, steps, prompt (via Claude),
  audio slice, and previous-shot seams: last VISIBLE frame as the first_frame
  anchor + previous 22 VISIBLE frames as <Video 1> context. "Visible" means
  the frames that survive the beat cut - SaveShot outputs exactly those, so
  the next shot continues from what the viewer actually saw (no time-skip).
- EXTEND: select a SHOT group, Ctrl+C/Ctrl+V, bump the GetShot index and
  SaveShot index widgets, and rewire 4 links from the previous block:
  images->TailFrames nodes, latent->context_latent, done. (Or convert a
  block to a subgraph first and paste that.)
- Per-shot Claude can be bypassed: disconnect its text link and type into
  the seam node's prompt widget.
- FINAL CUT group assembles every cached shot trimmed to its beat window
  with the original track. Beat Analyzer ships at 30s for testing; set
  max_duration_s to 0 for the full song (and change run_id).
- inject_frames/inject_at on the seam node: pin storyboard images at exact
  frames inside any shot ("this image lands on beat 3")."""


class B:
    def __init__(self):
        self.nodes, self.links, self.groups = [], [], []
        self.nid = self.lid = 0
        self.by_id = {}

    def add(self, type_, pos, size, widgets=None, ins=None, outs=None, title=None):
        self.nid += 1
        node = {"id": self.nid, "type": type_, "pos": list(pos), "size": list(size),
                "flags": {}, "order": 0, "mode": 0, "inputs": [], "outputs": [],
                "properties": {"Node name for S&R": type_},
                "widgets_values": widgets if widgets is not None else []}
        for entry in (ins or []):
            if isinstance(entry, dict):
                node["inputs"].append(dict(entry))
            else:
                name, t = entry
                node["inputs"].append({"name": name, "type": t, "link": None})
        for i, (name, t) in enumerate(outs or []):
            node["outputs"].append({"name": name, "type": t, "links": [], "slot_index": i})
        if title:
            node["title"] = title
        self.nodes.append(node)
        self.by_id[self.nid] = node
        return self.nid

    def link(self, src, oslot, dst, in_name, t):
        self.lid += 1
        tslot = next(i for i, e in enumerate(self.by_id[dst]["inputs"]) if e["name"] == in_name)
        self.links.append([self.lid, src, oslot, dst, tslot, t])
        self.by_id[src]["outputs"][oslot]["links"].append(self.lid)
        self.by_id[dst]["inputs"][tslot]["link"] = self.lid

    def group(self, title, x, y, w, h, color):
        self.groups.append({"id": len(self.groups) + 1, "title": title,
                            "bounding": [x, y, w, h], "color": color,
                            "font_size": 24, "flags": {}})

    def dump(self):
        return {"id": "syntax-h3-longform", "revision": 0,
                "last_node_id": self.nid, "last_link_id": self.lid,
                "nodes": self.nodes, "links": self.links, "groups": self.groups,
                "config": {}, "extra": {}, "version": 0.4}


def conv(name, t):
    return {"name": name, "type": t, "link": None, "widget": {"name": name}}


SEAM_INS = [("clip", "CLIP"), ("vae", "VAE"), ("audio_vae", "VAE"),
            ("first_frame", "IMAGE"), ("last_frame", "IMAGE"),
            ("ref_images", "IMAGE"), ("context_frames", "IMAGE"),
            ("context_audio", "AUDIO"), ("context_latent", "LATENT"),
            ("inject_frames", "IMAGE"), ("ref_audio", "AUDIO")]
SEAM_OUTS = [("positive", "CONDITIONING"), ("latent", "LATENT"), ("trim_frames", "INT")]
# prompt,w,h,length,inject_at,context_size,max_ctx,anchor_mode,pin_context
SEAM_W = ["", 864, 480, 73, "", "match", 22, "before", True]


def main():
    with io.open(os.path.join(PACK, "docs", "h3_prompt_guide_system.md"),
                 encoding="utf-8-sig") as f:
        system_prompt = f.read().strip() + ADDENDUM

    b = B()

    # ---- MODELS (shared) --------------------------------------------------
    unet = b.add("UNETLoader", (-2450, -650), (360, 82), [UNET, "default"],
                 outs=[("MODEL", "MODEL")])
    lora = b.add("LoraLoaderModelOnly", (-2450, -520), (360, 82), [TURBO, 1.0],
                 ins=[("model", "MODEL")], outs=[("MODEL", "MODEL")],
                 title="Turbo LoRA (4-step)")
    # NOTE: no SigmaShift here on purpose — the proven turbo reference runs the
    # checkpoint's default schedule (its SigmaShift node is a disconnected orphan).
    prev = b.add("ModelPreviewOverrideKJ", (-2450, -280), (360, 150),
                 [1024, 80, True, 1, 12, "none"],
                 ins=[("model", "MODEL")], outs=[("MODEL", "MODEL")],
                 title="Live preview (no TAEH3 file installed - standard preview)")
    clip = b.add("CLIPLoader", (-2450, -190), (360, 106), [CLIPN, "minimax", "default"],
                 outs=[("CLIP", "CLIP")])
    vvae = b.add("VAELoader", (-2450, -30), (360, 58),
                 ["minimax_h3_video_vae_fp16.safetensors"], outs=[("VAE", "VAE")])
    avae = b.add("VAELoader", (-2450, 80), (360, 58),
                 ["minimax_h3_audio_vae_fp32.safetensors"], outs=[("VAE", "VAE")],
                 title="VAE Loader (AUDIO)")
    ksel = b.add("KSamplerSelect", (-2450, 190), (360, 58), ["euler"],
                 outs=[("SAMPLER", "SAMPLER")])
    sched = b.add("BasicScheduler", (-2450, 300), (360, 106), ["beta", 8, 1.0],
                  ins=[("model", "MODEL")], outs=[("SIGMAS", "SIGMAS")],
                  title="turbo schedule (8 = reliable seams, 4 = fast draft)")
    b.link(unet, 0, lora, "model", "MODEL")
    b.link(lora, 0, prev, "model", "MODEL")
    b.link(prev, 0, sched, "model", "MODEL")

    # ---- SONG / TIMELINE / CONCEPT ---------------------------------------
    song = b.add("LoadAudio", (-2000, -650), (340, 100), ["track.mp3"],
                 outs=[("audio", "AUDIO")], title="Load the track")
    beat = b.add("SyntaxBeatAnalyzer", (-2000, -490), (340, 150), [4, 0.0, 0.0, 30.0],
                 ins=[("audio", "AUDIO")],
                 outs=[("timeline", "SYNTAX_TIMELINE"), ("report", "STRING")],
                 title="Beat grid (30s test window)")
    shotlist = b.add("SyntaxShotList", (-2000, -290), (340, 330), [HINTS, 4, 24, "", ""],
                     ins=[("timeline", "SYNTAX_TIMELINE")],
                     outs=[("shotlist", "SYNTAX_SHOTLIST"), ("report", "STRING")],
                     title="Beat-sheet hints")
    concept = b.add("PrimitiveStringMultiline", (-2000, 100), (340, 200),
                    ["Describe your video concept: who the reference characters are, "
                     "where this happens, the arc across the song."],
                    outs=[("STRING", "STRING")], title="Concept (shared)")
    b.link(song, 0, beat, "audio", "AUDIO")
    b.link(beat, 0, shotlist, "timeline", "SYNTAX_TIMELINE")

    # ---- REFERENCES (two identity refs; add more via extra ImageBatch) ----
    refs = []
    for i in range(2):
        refs.append(b.add("LoadImage", (-1560, -650 + i * 340), (300, 314),
                          ["example.png", "image"],
                          outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
                          title=f"<Picture {i + 1}> reference"))
    ib3 = b.add("ImageBatch", (-1560, 40), (220, 60), [],
                ins=[("image1", "IMAGE"), ("image2", "IMAGE")], outs=[("IMAGE", "IMAGE")],
                title="ref batch (each frame = a <Picture>)")
    b.link(refs[0], 0, ib3, "image1", "IMAGE")
    b.link(refs[1], 0, ib3, "image2", "IMAGE")

    # ---- one shot block ---------------------------------------------------
    def shot_block(x, k, prev_block):
        gs = b.add("SyntaxGetShot", (x, -650), (320, 220), [k, "fixed", RUN_ID],
                   ins=[("shotlist", "SYNTAX_SHOTLIST"), ("audio", "AUDIO")],
                   outs=[("prompt", "STRING"), ("gen_frames", "INT"), ("exact_frames", "INT"),
                         ("start_time", "FLOAT"), ("shot_count", "INT"), ("shot_audio", "AUDIO"),
                         ("index", "INT"), ("run_id", "STRING"), ("refs", "STRING")],
                   title=f"Shot {k}: beat window")
        b.link(shotlist, 0, gs, "shotlist", "SYNTAX_SHOTLIST")
        b.link(song, 0, gs, "audio", "AUDIO")

        delim = (" || CONTINUATION - the first tile of the attached image is the "
                 "previous shot's final frame. Concept: " if prev_block else
                 " || OPENING SHOT. Concept: ")
        cat = b.add("StringConcatenate", (x, -380), (320, 110), ["", "", delim],
                    ins=[conv("string_a", "STRING"), conv("string_b", "STRING")],
                    outs=[("STRING", "STRING")])
        b.link(gs, 0, cat, "string_a", "STRING")
        b.link(concept, 0, cat, "string_b", "STRING")

        if prev_block:
            tail1 = b.add("SyntaxTailFrames", (x, -220), (240, 80), [1],
                          ins=[("images", "IMAGE")], outs=[("IMAGE", "IMAGE")],
                          title="prev LAST VISIBLE frame (anchor)")
            b.link(prev_block["save"], 0, tail1, "images", "IMAGE")
            ibc = b.add("ImageBatch", (x + 250, -220), (200, 60), [],
                        ins=[("image1", "IMAGE"), ("image2", "IMAGE")],
                        outs=[("IMAGE", "IMAGE")], title="prev frame + refs")
            b.link(tail1, 0, ibc, "image1", "IMAGE")
            b.link(ib3, 0, ibc, "image2", "IMAGE")
            claude_img = ibc
            tail22 = b.add("SyntaxTailFrames", (x, -110), (240, 80), [22],
                           ins=[("images", "IMAGE")], outs=[("IMAGE", "IMAGE")],
                           title="prev 22 VISIBLE frames (<Video 1>)")
            b.link(prev_block["save"], 0, tail22, "images", "IMAGE")
        else:
            claude_img = ib3

        cl = b.add("SyntaxClaudePrivate", (x, 20), (340, 420),
                   ["", "Login default", "high", system_prompt, 1000 + k, "fixed"],
                   ins=[("image", "IMAGE"), conv("prompt", "STRING")],
                   outs=[("text", "STRING")], title=f"Shot {k}: Claude writes the prompt")
        b.link(cat, 0, cl, "prompt", "STRING")
        b.link(claude_img, 0, cl, "image", "IMAGE")

        seam = b.add("SyntaxMiniMaxH3ContextToVideo", (x + 380, -650), (340, 420),
                     list(SEAM_W),
                     ins=list(SEAM_INS) + [conv("prompt", "STRING"), conv("length", "INT")],
                     outs=list(SEAM_OUTS), title=f"Shot {k}: conditioning seam")
        b.link(clip, 0, seam, "clip", "CLIP")
        b.link(vvae, 0, seam, "vae", "VAE")
        b.link(avae, 0, seam, "audio_vae", "VAE")
        b.link(ib3, 0, seam, "ref_images", "IMAGE")
        b.link(cl, 0, seam, "prompt", "STRING")
        b.link(gs, 1, seam, "length", "INT")
        if prev_block:
            # anchor + <Video 1> context, both from the VISIBLE (beat-cut) frames.
            # Latent motion pinning (context_latent) is deliberately unwired: it
            # forced trim bookkeeping and its raw-tail frames sit past the cut.
            b.link(tail1, 0, seam, "first_frame", "IMAGE")
            b.link(tail22, 0, seam, "context_frames", "IMAGE")

        lock = b.add("SyntaxMiniMaxH3AudioLock", (x + 380, -170), (300, 150),
                     [1.0, "trim_pad"],
                     ins=[("latent", "LATENT"), ("audio", "AUDIO"), ("audio_vae", "VAE")],
                     outs=[("latent", "LATENT"), ("fitted_audio", "AUDIO")],
                     title=f"Shot {k}: audio lock")
        b.link(seam, 1, lock, "latent", "LATENT")
        b.link(gs, 5, lock, "audio", "AUDIO")
        b.link(avae, 0, lock, "audio_vae", "VAE")

        if prev_block:
            # a quarter of the previous shot's semantics bleeds forward; the
            # dict (refs/keyframes) stays this shot's own (nearer endpoint)
            lerp = b.add("SyntaxConditioningLerp", (x + 380, -720), (300, 100), [0.8],
                         ins=[("conditioning_a", "CONDITIONING"),
                              ("conditioning_b", "CONDITIONING")],
                         outs=[("CONDITIONING", "CONDITIONING")],
                         title=f"Shot {k}: blend prev mood (a=prev, b=this)")
            b.link(prev_block["seam"], 0, lerp, "conditioning_a", "CONDITIONING")
            b.link(seam, 0, lerp, "conditioning_b", "CONDITIONING")
            cond_src = lerp
        else:
            cond_src = seam
        noise = b.add("RandomNoise", (x + 380, 40), (300, 82), [3210124 + k, "fixed"],
                      outs=[("NOISE", "NOISE")])
        guide = b.add("BasicGuider", (x + 380, 170), (300, 60), [],
                      ins=[("model", "MODEL"), ("conditioning", "CONDITIONING")],
                      outs=[("GUIDER", "GUIDER")])
        p = b.add("SamplerCustomAdvanced", (x + 380, 290), (300, 120), [],
                  ins=[("noise", "NOISE"), ("guider", "GUIDER"), ("sampler", "SAMPLER"),
                       ("sigmas", "SIGMAS"), ("latent_image", "LATENT")],
                  outs=[("output", "LATENT"), ("denoised_output", "LATENT")],
                  title=f"Shot {k}: sample (4 steps)")
        b.link(prev, 0, guide, "model", "MODEL")
        b.link(cond_src, 0, guide, "conditioning", "CONDITIONING")
        b.link(noise, 0, p, "noise", "NOISE")
        b.link(guide, 0, p, "guider", "GUIDER")
        b.link(ksel, 0, p, "sampler", "SAMPLER")
        b.link(sched, 0, p, "sigmas", "SIGMAS")
        b.link(lock, 0, p, "latent_image", "LATENT")

        dec = b.add("VAEDecode", (x + 740, -650), (240, 60), [],
                    ins=[("samples", "LATENT"), ("vae", "VAE")], outs=[("IMAGE", "IMAGE")])
        b.link(p, 0, dec, "samples", "LATENT")
        b.link(vvae, 0, dec, "vae", "VAE")
        save = b.add("SyntaxSaveShot", (x + 740, -520), (280, 190), [k, RUN_ID, 0, 0],
                     ins=[("images", "IMAGE"), ("latent", "LATENT"),
                          conv("index", "INT"), conv("run_id", "STRING"),
                          conv("trim_head", "INT"), conv("exact_frames", "INT")],
                     outs=[("images", "IMAGE"), ("info", "STRING")],
                     title=f"Shot {k}: cache (outputs VISIBLE frames)")
        b.link(dec, 0, save, "images", "IMAGE")
        b.link(p, 0, save, "latent", "LATENT")
        b.link(gs, 6, save, "index", "INT")
        b.link(gs, 7, save, "run_id", "STRING")
        b.link(seam, 2, save, "trim_head", "INT")
        b.link(gs, 2, save, "exact_frames", "INT")

        pv = b.add("CreateVideo", (x + 740, -280), (260, 120), [24.0, 8],
                   ins=[("images", "IMAGE"), ("audio", "AUDIO")], outs=[("VIDEO", "VIDEO")])
        sv = b.add("SaveVideo", (x + 740, -100), (280, 140),
                   [f"syntax_longform/shot_{k}", "mp4", "h264"],
                   ins=[("video", "VIDEO")], outs=[], title=f"Shot {k}: preview")
        b.link(save, 0, pv, "images", "IMAGE")
        b.link(lock, 1, pv, "audio", "AUDIO")
        b.link(pv, 0, sv, "video", "VIDEO")

        return {"gs": gs, "sampler": p, "save": save, "seam": seam, "x": x}

    blocks, prev_blk = [], None
    for k in range(4):
        prev_blk = shot_block(-1150 + k * 1120, k, prev_blk)
        blocks.append(prev_blk)

    # ---- FINAL CUT --------------------------------------------------------
    fx = -1150 + 4 * 1120
    asm = b.add("SyntaxAssembleTimeline", (fx, -650), (320, 160), [RUN_ID, False],
                ins=[("shotlist", "SYNTAX_SHOTLIST"), ("audio", "AUDIO"),
                     ("wait_for", "IMAGE"), conv("run_id", "STRING")],
                outs=[("images", "IMAGE"), ("audio", "AUDIO"), ("report", "STRING")],
                title="FINAL CUT — assemble to the beat")
    b.link(shotlist, 0, asm, "shotlist", "SYNTAX_SHOTLIST")
    b.link(song, 0, asm, "audio", "AUDIO")
    b.link(blocks[0]["gs"], 7, asm, "run_id", "STRING")
    b.link(blocks[-1]["save"], 0, asm, "wait_for", "IMAGE")  # waits for the LAST shot
    fv = b.add("CreateVideo", (fx, -440), (260, 120), [24.0, 8],
               ins=[("images", "IMAGE"), ("audio", "AUDIO")], outs=[("VIDEO", "VIDEO")])
    fs = b.add("SaveVideo", (fx, -260), (280, 140),
               ["syntax_longform/final", "mp4", "h264"],
               ins=[("video", "VIDEO")], outs=[], title="Save the music video")
    b.link(asm, 0, fv, "images", "IMAGE")
    b.link(asm, 1, fv, "audio", "AUDIO")
    b.link(fv, 0, fs, "video", "VIDEO")
    b.add("MarkdownNote", (fx, -80), (480, 420), [NOTE], title="How to use / extend")

    b.group("MODELS + SAMPLER (shared)", -2480, -730, 440, 1180, "#444488")
    b.group("SONG / BEAT / CONCEPT", -2030, -730, 420, 1080, "#3f789e")
    b.group("REFERENCES", -1590, -730, 380, 1760, "#88663f")
    shot_colors = ["#3f6688", "#3f8866", "#886a3f", "#883f66"]
    for k in range(4):
        b.group(f"SHOT {k}", -1180 + k * 1120, -800, 1090, 1320, shot_colors[k])
    b.group("FINAL CUT", fx - 30, -730, 560, 1120, "#3f8855")

    wf = b.dump()
    nodes = {n["id"]: n for n in wf["nodes"]}
    for lid, o, oslot, t, tslot, _ in wf["links"]:
        assert nodes[t]["inputs"][tslot]["link"] == lid
        assert lid in nodes[o]["outputs"][oslot]["links"]
    json.dump(wf, open(DST, "w", encoding="utf-8"), indent=1)
    print(f"wrote {DST}")
    print(f"nodes: {len(wf['nodes'])}  links: {len(wf['links'])}  groups: {len(wf['groups'])}")


if __name__ == "__main__":
    main()
