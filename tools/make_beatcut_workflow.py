"""Build Syntax_H3_BeatCut.json — the ONE-QUEUE beat-cut music video workflow.

Track -> beat grid -> shot script -> SyntaxBeatCutRunner (generates every
shot in a single execution: chained context, pinned motion, locked per-shot
audio, crash-resume, redo_shot retakes) -> beat-exact assembled mp4 with the
original track. No queue/mute/re-queue dance.

Run: & "G:\comfyui build\venv\Scripts\python.exe" tools\make_beatcut_workflow.py
"""
import json
import os

DST = r"G:\comfyui build\ComfyUI\user\default\workflows\Syntax_H3_BeatCut.json"

SCRIPT = """\
# Fallback script — normally Claude overwrites this via its wired output.
# Format: optional '@style:' and '@constraints:' lines, then one shot per line.
# @bars N overrides a shot's length.
@style: Continuing directly from <Video 1>: describe your shared visual style here.
@constraints: describe global rules here (character counts, no text, etc.)
the subject from <Picture 1> turns toward camera @bars 2
"""

PREFIX = ""   # supplied per-run by the script's @style: line
SUFFIX = ""   # supplied per-run by the script's @constraints: line

H3_WRITER_SYSTEM = """\
You are the shot-script writer for a MiniMax H3 (fl2va) beat-cut music video \
pipeline. Your entire output is fed VERBATIM into a shot-list parser — return \
ONLY script lines, no preamble, no numbering, no markdown, no sign-off.

OUTPUT FORMAT (strict):
- FIRST LINE: `@style: Continuing directly from <Video 1>: <the shared visual style>`.
  Derive the style from the ATTACHED IMAGE, which tiles the reference images in
  reading order (<Picture 1> top-left, <Picture 2> top-right, <Picture 3> bottom-left,
  <Picture 4> bottom-right; ignore black or placeholder tiles). Name the actual
  medium, palette, linework and lighting you see - do not invent a different style.
- SECOND LINE: `@constraints: <global rules>` - character-count rules fitted to the
  refs you actually see (e.g. "exactly one X, never duplicated"), plus standard
  hygiene (no other people unless asked, no on-screen text unless asked, correct
  English if text appears).
- Then one shot per line. Lines starting with # are ignored.
- Optional tag per line: @bars N (how many bars the shot holds; omit for the default).
- Each line = ONE continuous shot: subject, action, camera, lighting/mood. No timestamps
  (the beat grid handles timing). No blank filler words.

HOW MINIMAX H3 READS PROMPTS:
- Concrete, filmable language. Order: subject -> action -> camera move -> light/mood.
- The model renders contradictions as UNIONS: conflicting descriptions add together
  instead of replacing each other. Never describe two versions of the same thing.
- One clear motion per shot. Short beat-cut shots hold exactly one action or camera move
  (walk, turn, whip-pan, slow push, handheld sway) - multiple beats of action smear.
- References are injected by the pipeline: <Picture 1..4> are identity references,
  <Video 1> is the previous shot. Anchor identity with "the X from <Picture 1>" whenever
  a recurring character appears. Continuation from <Video 1> is already in the shared
  style prefix - do not repeat it.
- The audio is the real track, locked per shot. Describe PERFORMANCE relative to it
  ("she sings the line straight to camera", "the hit lands as the light snaps") rather
  than describing music or sounds.
- On-screen text: quote it exactly, keep English spelling correct, use it sparingly.
- Keep negatives out of shot lines (no "no X", no "avoid Y") - the pipeline carries a
  global constraint suffix for that.

TASK: You receive a creative concept and a beat analysis (bpm, bar count, duration,
seconds per bar). Write a script whose shots cover the full song at the given bars-per-shot
default. Vary @bars for dynamics: 1-2 bars for punchy cuts in energetic sections, 4+ for
held moments. Escalate the visual narrative across the song's arc. Reuse recurring
characters via their <Picture> tags for identity consistency."""

NOTE = """## Beat-Cut Runner — ONE queue does everything
1. Load the track, pick your reference images, write the shot script.
2. Queue ONCE. The runner generates every shot in sequence (previous-shot
   context + motion pin + per-shot locked audio), caches each to
   output/syntax_shots/<run_id>/, trims to exact beat windows, and outputs
   the assembled video muxed with the original track.
- Interrupted? Queue again: `resume` skips finished shots.
- Retake shot N: set `redo_shot` to N (turn on `redo_cascade` to also
  regenerate everything after it, since their context changes) and queue.
- New song/version: change `run_id` so the cache starts fresh.
- **Testing:** Beat Analyzer ships with `max_duration_s = 30` so runs are cheap.
  Set it to 0 for the full song (and change `run_id` - shot windows move!).

**Prompt Writer (optional):** the Claude group writes the shot script from your
concept + the beat analysis, seeing <Picture 1> and following the H3 prompting
guide baked into its system prompt. Don't want it? Disconnect Claude's text
output from Shot List and the script widget comes back for hand editing.
Bump Claude's `seed` to get a fresh script."""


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
        return {"id": "syntax-h3-beatcut", "revision": 0,
                "last_node_id": self.nid, "last_link_id": self.lid,
                "nodes": self.nodes, "links": self.links, "groups": self.groups,
                "config": {}, "extra": {}, "version": 0.4}


def main():
    b = B()

    # models
    unet = b.add("UNETLoader", (-1500, -600), (340, 82),
                 ["minimax_h3_fl2va_pruned_fp8_scaled.safetensors", "default"],
                 outs=[("MODEL", "MODEL")])
    shift = b.add("MiniMaxH3SigmaShift", (-1500, -460), (340, 106), [12.0, 3.0],
                  ins=[("model", "MODEL")], outs=[("MODEL", "MODEL")])
    clip = b.add("CLIPLoader", (-1500, -300), (340, 106),
                 ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "minimax", "default"],
                 outs=[("CLIP", "CLIP")])
    vvae = b.add("VAELoader", (-1500, -140), (340, 58),
                 ["minimax_h3_video_vae_fp16.safetensors"], outs=[("VAE", "VAE")])
    avae = b.add("VAELoader", (-1500, -30), (340, 58),
                 ["minimax_h3_audio_vae_fp32.safetensors"], outs=[("VAE", "VAE")],
                 title="VAE Loader (AUDIO)")
    b.link(unet, 0, shift, "model", "MODEL")

    # song + beat grid + script
    song = b.add("LoadAudio", (-1080, -600), (320, 100), ["track.mp3"],
                 outs=[("audio", "AUDIO")], title="Load the track")
    beat = b.add("SyntaxBeatAnalyzer", (-1080, -440), (320, 150), [4, 0.0, 0.0, 30.0],
                 ins=[("audio", "AUDIO")],
                 outs=[("timeline", "SYNTAX_TIMELINE"), ("report", "STRING")],
                 title="1. Analyse the beat")
    shotlist = b.add("SyntaxShotList", (-1080, -250), (340, 420),
                     [SCRIPT, 4, 24, PREFIX, SUFFIX],
                     ins=[("timeline", "SYNTAX_TIMELINE"),
                          {"name": "script", "type": "STRING", "link": None,
                           "widget": {"name": "script"}}],
                     outs=[("shotlist", "SYNTAX_SHOTLIST"), ("report", "STRING")],
                     title="2. Shot script on the beat grid")
    b.link(song, 0, beat, "audio", "AUDIO")
    b.link(beat, 0, shotlist, "timeline", "SYNTAX_TIMELINE")

    # reference images
    refs = []
    for i, label in enumerate(["<Picture 1>", "<Picture 2>", "<Picture 3>", "<Picture 4>"]):
        refs.append(b.add("LoadImage", (-660, -600 + i * 340), (300, 314),
                          ["example.png", "image"],
                          outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
                          title=f"{label} reference"))

    # prompt writer: concept + beat report -> Claude (H3 guide system prompt)
    concept = b.add("PrimitiveStringMultiline", (-2000, -600), (380, 220),
                    ["Describe your music video concept here: who the characters are "
                     "(they are the reference images), where it happens, and the arc "
                     "across the song. Claude derives the visual style from the "
                     "reference images themselves."],
                    outs=[("STRING", "STRING")], title="0. Concept (edit me)")
    cat = b.add("StringConcatenate", (-2000, -320), (380, 110), ["", "", " -- BEAT ANALYSIS: "],
                ins=[{"name": "string_a", "type": "STRING", "link": None,
                      "widget": {"name": "string_a"}},
                     {"name": "string_b", "type": "STRING", "link": None,
                      "widget": {"name": "string_b"}}],
                outs=[("STRING", "STRING")])
    claude = b.add("SyntaxClaudePrivate", (-2000, -150), (380, 360),
                   ["", "Login default", "high", H3_WRITER_SYSTEM, 0],
                   ins=[("image", "IMAGE"),
                        {"name": "prompt", "type": "STRING", "link": None,
                         "widget": {"name": "prompt"}}],
                   outs=[("text", "STRING")],
                   title="0b. Claude writes the shot script")
    # tile all four refs into one image so Claude sees every reference
    ib1 = b.add("ImageBatch", (-2000, 260), (200, 60), [],
                ins=[("image1", "IMAGE"), ("image2", "IMAGE")], outs=[("IMAGE", "IMAGE")])
    ib2 = b.add("ImageBatch", (-2000, 360), (200, 60), [],
                ins=[("image1", "IMAGE"), ("image2", "IMAGE")], outs=[("IMAGE", "IMAGE")])
    ib3 = b.add("ImageBatch", (-2000, 460), (200, 60), [],
                ins=[("image1", "IMAGE"), ("image2", "IMAGE")], outs=[("IMAGE", "IMAGE")],
                title="refs tiled for Claude")
    b.link(refs[0], 0, ib1, "image1", "IMAGE")
    b.link(refs[1], 0, ib1, "image2", "IMAGE")
    b.link(refs[2], 0, ib2, "image1", "IMAGE")
    b.link(refs[3], 0, ib2, "image2", "IMAGE")
    b.link(ib1, 0, ib3, "image1", "IMAGE")
    b.link(ib2, 0, ib3, "image2", "IMAGE")

    b.link(concept, 0, cat, "string_a", "STRING")
    b.link(beat, 1, cat, "string_b", "STRING")
    b.link(cat, 0, claude, "prompt", "STRING")
    b.link(ib3, 0, claude, "image", "IMAGE")
    b.link(claude, 0, shotlist, "script", "STRING")

    # the runner
    runner = b.add("SyntaxBeatCutRunner", (-280, -600), (360, 520),
                   [3712, "fixed", 25, 1.0, "res_multistep", "simple", 864, 480, "22",
                    1.0, "mv_run", True, -1, False],
                   ins=[("model", "MODEL"), ("clip", "CLIP"), ("vae", "VAE"),
                        ("audio_vae", "VAE"), ("shotlist", "SYNTAX_SHOTLIST"),
                        ("audio", "AUDIO"),
                        ("ref_image_1", "IMAGE"), ("ref_image_2", "IMAGE"),
                        ("ref_image_3", "IMAGE"), ("ref_image_4", "IMAGE")],
                   outs=[("images", "IMAGE"), ("audio", "AUDIO"), ("report", "STRING")],
                   title="3. Beat-Cut Runner — queue ONCE")
    b.link(shift, 0, runner, "model", "MODEL")
    b.link(clip, 0, runner, "clip", "CLIP")
    b.link(vvae, 0, runner, "vae", "VAE")
    b.link(avae, 0, runner, "audio_vae", "VAE")
    b.link(shotlist, 0, runner, "shotlist", "SYNTAX_SHOTLIST")
    b.link(song, 0, runner, "audio", "AUDIO")
    for i, r in enumerate(refs):
        b.link(r, 0, runner, f"ref_image_{i + 1}", "IMAGE")

    # output
    vid = b.add("CreateVideo", (140, -600), (280, 120), [24.0, 8],
                ins=[("images", "IMAGE"), ("audio", "AUDIO")], outs=[("VIDEO", "VIDEO")])
    save = b.add("SaveVideo", (140, -420), (300, 140),
                 ["syntax_beatcut/final", "mp4", "h264"],
                 ins=[("video", "VIDEO")], outs=[], title="4. Save the music video")
    b.link(runner, 0, vid, "images", "IMAGE")
    b.link(runner, 1, vid, "audio", "AUDIO")
    b.link(vid, 0, save, "video", "VIDEO")
    b.add("MarkdownNote", (140, -220), (480, 380), [NOTE], title="How to use")

    b.group("0 · PROMPT WRITER (Claude)", -2030, -680, 460, 940, "#663f88")
    b.group("MODELS", -1530, -680, 420, 780, "#444488")
    b.group("SONG / SHOTS", -1110, -680, 420, 900, "#3f789e")
    b.group("REFERENCES", -690, -680, 360, 1440, "#88663f")
    b.group("RUN + OUTPUT", -310, -680, 960, 900, "#3f8855")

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
