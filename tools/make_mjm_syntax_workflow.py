"""Refactor the MJM multi-cut workflow onto Syntax nodes.

Reads C:\\Users\\chris\\Downloads\\MJM_H3_Multi-cut.json (someone else's node
pack) and rewrites every MJM* node to its Syntax equivalent, preserving the
original layout, notes and groups. Adds what MJM doesn't have:
  - SyntaxMiniMaxH3AudioLock: the shot's audio slice frozen into the latent
    (video generates in sync INSIDE the shot, not just cut on beats)
  - SyntaxMiniMaxH3MotionContext: previous shot's tail latent pinned at this
    shot's head (real motion continuation on top of the <Video 1> refs)

Run: & "G:\comfyui build\venv\Scripts\python.exe" tools\make_mjm_syntax_workflow.py
"""
import json
import os

SRC = r"C:\Users\chris\Downloads\MJM_H3_Multi-cut.json"
DST = r"G:\comfyui build\ComfyUI\user\default\workflows\MJM_H3_Multi-cut_SYNTAX.json"

SCRIPT_TEMPLATE = """\
# One shot per line. @bars N overrides the shot length, @refs 1,2 is carried through.
# Shot 0 has no previous clip: the <Video 1> mention is ignored gracefully there.
the oni turns toward camera as neon rain sheets down @bars 2
the geisha walks the alley, television static crawling the walls @refs 1,2
the colossal mask-face rises over the skyline @refs 3
the tiger breaks through the static, full sprint @refs 4 @bars 2
"""

STYLE_PREFIX = ("Continuing directly from <Video 1>: Flat psychedelic ukiyo-e "
                "illustration, saturated inks, hard black outlines, neon rain and "
                "crackling television static woven through the world.")
STYLE_SUFFIX = ("exactly one oni and one geisha exist in this video, neither "
                "duplicated -- single body, one head, never appearing twice; no other people")
RUN_ID = "midnight_static"


def main():
    wf = json.load(open(SRC, encoding="utf-8"))
    nodes = {n["id"]: n for n in wf["nodes"]}
    links = {l[0]: l for l in wf["links"]}

    def find_link(o, oslot, t, tslot=None):
        out = [l for l in wf["links"]
               if l[1] == o and l[2] == oslot and l[3] == t and (tslot is None or l[4] == tslot)]
        return out[0] if out else None

    def drop_link(l):
        if l is None:
            return
        wf["links"].remove(l)
        outs = nodes[l[1]]["outputs"][l[2]].get("links")
        if outs and l[0] in outs:
            outs.remove(l[0])
        links.pop(l[0], None)

    def new_link(o, oslot, t, in_name, ltype):
        wf["last_link_id"] += 1
        lid = wf["last_link_id"]
        tslot = next(i for i, e in enumerate(nodes[t]["inputs"]) if e["name"] == in_name)
        wf["links"].append([lid, o, oslot, t, tslot, ltype])
        lst = nodes[o]["outputs"][oslot].setdefault("links", [])
        if lst is None:
            nodes[o]["outputs"][oslot]["links"] = lst = []
        lst.append(lid)
        nodes[t]["inputs"][tslot]["link"] = lid
        return lid

    def rebuild(nid, new_type, ins, outs, widgets, title=None):
        """ins: (name, type, widget_converted). Old links must be reattached by caller."""
        n = nodes[nid]
        # drop every existing inbound link (callers re-add the survivors)
        for e in n["inputs"]:
            if e.get("link") is not None:
                drop_link(links.get(e["link"]))
        n["type"] = new_type
        n["properties"] = {"Node name for S&R": new_type}
        n["inputs"] = []
        for name, t, conv in ins:
            e = {"name": name, "type": t, "link": None}
            if conv:
                e["widget"] = {"name": name}
            n["inputs"].append(e)
        # remap outputs by index; keep outgoing link rows whose slot still exists
        old_outputs = n["outputs"]
        n["outputs"] = []
        for i, (name, t) in enumerate(outs):
            kept = old_outputs[i].get("links") if i < len(old_outputs) else []
            n["outputs"].append({"name": name, "type": t, "links": kept or [], "slot_index": i})
            for lid in (kept or []):
                links[lid][5] = t
        for i in range(len(outs), len(old_outputs)):        # slots that vanished
            for lid in list(old_outputs[i].get("links") or []):
                drop_link(links.get(lid))
        n["widgets_values"] = widgets
        if title:
            n["title"] = title
        return n

    def add_node(new_type, pos, size, ins, outs, widgets, title):
        wf["last_node_id"] += 1
        nid = wf["last_node_id"]
        node = {"id": nid, "type": new_type, "pos": list(pos), "size": list(size),
                "flags": {}, "order": 0, "mode": 0, "inputs": [], "outputs": [],
                "properties": {"Node name for S&R": new_type},
                "widgets_values": widgets, "title": title}
        for name, t, conv in ins:
            e = {"name": name, "type": t, "link": None}
            if conv:
                e["widget"] = {"name": name}
            node["inputs"].append(e)
        for i, (name, t) in enumerate(outs):
            node["outputs"].append({"name": name, "type": t, "links": [], "slot_index": i})
        wf["nodes"].append(node)
        nodes[nid] = node
        return nid

    # remember key old links before any surgery
    l_cond_to_guider = find_link(151, 0, 126)          # positive -> BasicGuider
    l_lat_to_sampler = find_link(151, 1, 125)          # latent -> SamplerCustomAdvanced
    l_shotaudio_to_preview = find_link(149, 5, 130)    # shot_audio -> per-shot CreateVideo
    drop_link(find_link(149, 2, 152))                  # exact_frames: assembler reads shotlist now
    drop_link(find_link(149, 8, 151))                  # active_refs: not used by Syntax node
    drop_link(find_link(146, 0, 148))                  # ShotList takes no audio input

    # 147: beat analyzer ----------------------------------------------------
    rebuild(147, "SyntaxBeatAnalyzer",
            [("audio", "AUDIO", False)],
            [("timeline", "SYNTAX_TIMELINE"), ("report", "STRING")],
            [4, 0.0, 0.0], title="1. Analyse the beat (Syntax)")
    new_link(146, 0, 147, "audio", "AUDIO")

    # 148: shot list --------------------------------------------------------
    rebuild(148, "SyntaxShotList",
            [("timeline", "SYNTAX_TIMELINE", False)],
            [("shotlist", "SYNTAX_SHOTLIST"), ("report", "STRING")],
            [SCRIPT_TEMPLATE, 4, 24, STYLE_PREFIX, STYLE_SUFFIX],
            title="2. Shot list -- prompts on the beat grid (Syntax)")
    new_link(147, 0, 148, "timeline", "SYNTAX_TIMELINE")

    # 149: get shot ---------------------------------------------------------
    rebuild(149, "SyntaxGetShot",
            [("shotlist", "SYNTAX_SHOTLIST", False), ("audio", "AUDIO", False)],
            [("prompt", "STRING"), ("gen_frames", "INT"), ("exact_frames", "INT"),
             ("start_time", "FLOAT"), ("shot_count", "INT"), ("shot_audio", "AUDIO"),
             ("index", "INT"), ("run_id", "STRING"), ("refs", "STRING")],
            [0, "increment", RUN_ID], title="3. Pick the shot  <-- the ONLY index to change")
    new_link(148, 0, 149, "shotlist", "SYNTAX_SHOTLIST")
    new_link(146, 0, 149, "audio", "AUDIO")

    # 150: previous shot ----------------------------------------------------
    rebuild(150, "SyntaxLoadPrevShot",
            [("index", "INT", True), ("run_id", "STRING", True)],
            [("context_latent", "LATENT"), ("context_images", "IMAGE"),
             ("has_context", "BOOLEAN"), ("info", "STRING")],
            [0, RUN_ID, 22], title="4. Context from the previous shot (follows)")
    new_link(149, 6, 150, "index", "INT")
    new_link(149, 7, 150, "run_id", "STRING")

    # 151: conditioning -----------------------------------------------------
    wired_151 = [(128, 0, "clip", "CLIP"), (119, 0, "vae", "VAE"), (120, 0, "audio_vae", "VAE"),
                 (137, 0, "ref_image_1", "IMAGE"), (139, 0, "ref_image_2", "IMAGE"),
                 (157, 0, "ref_image_3", "IMAGE"), (158, 0, "ref_image_4", "IMAGE"),
                 (150, 1, "context_frames", "IMAGE"), (149, 0, "prompt", "STRING"),
                 (115, 0, "width", "INT"), (115, 1, "height", "INT"), (149, 1, "length", "INT")]
    rebuild(151, "SyntaxMiniMaxH3ContextToVideo",
            [("clip", "CLIP", False), ("vae", "VAE", False), ("audio_vae", "VAE", False),
             ("first_frame", "IMAGE", False), ("last_frame", "IMAGE", False),
             ("ref_image_1", "IMAGE", False), ("ref_image_2", "IMAGE", False),
             ("ref_image_3", "IMAGE", False), ("ref_image_4", "IMAGE", False),
             ("context_frames", "IMAGE", False), ("context_audio", "AUDIO", False),
             ("ref_audio", "AUDIO", False),
             ("prompt", "STRING", True), ("width", "INT", True),
             ("height", "INT", True), ("length", "INT", True)],
            [("positive", "CONDITIONING"), ("latent", "LATENT")],
            ["", 1344, 768, 158, "match", 22],
            title="5. Context conditioning (Syntax)")
    for o, oslot, name, t in wired_151:
        new_link(o, oslot, 151, name, t)

    # new: motion context + audio lock --------------------------------------
    p = nodes[151]["pos"]
    mc = add_node("SyntaxMiniMaxH3MotionContext", [p[0], p[1] + 480], [320, 190],
                  [("conditioning", "CONDITIONING", False), ("context_latent", "LATENT", False),
                   ("context_audio", "AUDIO", False), ("audio_vae", "VAE", False),
                   ("length", "INT", True)],
                  [("conditioning", "CONDITIONING"), ("trim_frames", "INT")],
                  ["22", "0", 73], "5b. Motion pin -- prev tail latent (Syntax)")
    al = add_node("SyntaxMiniMaxH3AudioLock", [p[0] + 360, p[1] + 480], [300, 150],
                  [("latent", "LATENT", False), ("audio", "AUDIO", False),
                   ("audio_vae", "VAE", False)],
                  [("latent", "LATENT"), ("fitted_audio", "AUDIO")],
                  [1.0, "trim_pad"], "5c. Audio lock -- shot slice (Syntax)")

    # conditioning path: 151.positive -> MC -> guider
    drop_link(l_cond_to_guider)
    new_link(151, 0, mc, "conditioning", "CONDITIONING")
    new_link(150, 0, mc, "context_latent", "LATENT")
    new_link(149, 1, mc, "length", "INT")
    new_link(mc, 0, 126, "conditioning", "CONDITIONING")
    # latent path: 151.latent -> AL -> sampler; shot audio into the lock
    drop_link(l_lat_to_sampler)
    new_link(151, 1, al, "latent", "LATENT")
    new_link(149, 5, al, "audio", "AUDIO")
    new_link(120, 0, al, "audio_vae", "VAE")
    new_link(al, 0, 125, "latent_image", "LATENT")
    # per-shot preview muxes the fitted (bit-perfect) slice
    drop_link(l_shotaudio_to_preview)
    new_link(al, 1, 130, "audio", "AUDIO")

    # 152: save shot --------------------------------------------------------
    rebuild(152, "SyntaxSaveShot",
            [("images", "IMAGE", False), ("latent", "LATENT", False),
             ("index", "INT", True), ("run_id", "STRING", True), ("trim_head", "INT", True)],
            [("images", "IMAGE"), ("info", "STRING")],
            [0, RUN_ID, 0], title="6. Cache the shot (follows)")
    new_link(122, 0, 152, "images", "IMAGE")
    new_link(125, 0, 152, "latent", "LATENT")
    new_link(149, 6, 152, "index", "INT")
    new_link(149, 7, 152, "run_id", "STRING")
    new_link(mc, 1, 152, "trim_head", "INT")

    # 153: assemble ---------------------------------------------------------
    rebuild(153, "SyntaxAssembleTimeline",
            [("shotlist", "SYNTAX_SHOTLIST", False), ("audio", "AUDIO", False),
             ("run_id", "STRING", True), ("missing_ok", "BOOLEAN", True)],
            [("images", "IMAGE"), ("audio", "AUDIO"), ("report", "STRING")],
            [RUN_ID, False], title="7. FINAL CUT -- queue THIS group only")
    new_link(148, 0, 153, "shotlist", "SYNTAX_SHOTLIST")
    new_link(146, 0, 153, "audio", "AUDIO")
    new_link(149, 7, 153, "run_id", "STRING")

    # validate --------------------------------------------------------------
    for lid, o, oslot, t, tslot, _ in wf["links"]:
        assert nodes[t]["inputs"][tslot]["link"] == lid, f"link {lid}: target {t}[{tslot}] mismatch"
        assert lid in (nodes[o]["outputs"][oslot].get("links") or []), f"link {lid}: origin {o}[{oslot}] mismatch"
    for n in wf["nodes"]:
        for e in n["inputs"]:
            if e.get("link") is not None:
                assert e["link"] in links or e["link"] in {l[0] for l in wf["links"]}, \
                    f"node {n['id']} input {e['name']} dangles"

    json.dump(wf, open(DST, "w", encoding="utf-8"), indent=1)
    print(f"wrote {DST}")
    print(f"nodes: {len(wf['nodes'])}  links: {len(wf['links'])}")


if __name__ == "__main__":
    main()
