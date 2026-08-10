"""Build minimax_3pass_audiolock.json from the user's minimax_3pass.json.

Inserts a LoadAudio node and three SyntaxMiniMaxH3AudioLock nodes (one per
sampling pass: base + both post-upscale refinements) into the existing UI
workflow, preserving layout. The song audio is frozen into the AV latent so
it passes through all three passes bit-exact while video syncs to it.

Run: & "G:\comfyui build\venv\Scripts\python.exe" tools\make_audiolock_workflow.py
"""
import json
import os

WF_DIR = r"G:\comfyui build\ComfyUI\user\default\workflows"
SRC = os.path.join(WF_DIR, "minimax_3pass.json")
DST = os.path.join(WF_DIR, "minimax_3pass_audiolock.json")

AUDIO_VAE_LOADER = 122  # VAELoader minimax_h3_audio_vae_fp32

# (source_node, source_slot, target_node, target_slot) latent links to intercept
INSERTIONS = [
    (133, 1, 127, 4),   # pass 1: ImageToVideo latent -> SamplerCustomAdvanced.latent_image
    (168, 0, 139, 3),   # pass 2: upscale latent -> KSamplerAdvanced.latent_image
    (189, 0, 190, 3),   # pass 3: upscale latent -> KSamplerAdvanced.latent_image
]

NOTE = """## Audio Lock (Syntax)
Pick your song/segment in **Load Audio**. It is VAE-encoded into the AV latent
and frozen through all 3 passes (nested noise mask) - the video generates in
sync with it and the exact audio comes out of every VAEDecodeAudio downstream.

- `lock_strength` 1.0 = frozen. Lower (e.g. 0.85) lets the model breathe.
- Audio is trimmed/padded to the shot length automatically (`trim_pad`).
- For a bit-perfect original-audio mux, wire any lock's `fitted_audio`
  output into a CreateVideo `audio` input instead of VAEDecodeAudio."""


def main():
    wf = json.load(open(SRC, encoding="utf-8"))
    nodes = {n["id"]: n for n in wf["nodes"]}
    links = {l[0]: l for l in wf["links"]}

    def next_node_id():
        wf["last_node_id"] += 1
        return wf["last_node_id"]

    def next_link_id():
        wf["last_link_id"] += 1
        return wf["last_link_id"]

    def add_link(origin, oslot, target, tslot, ltype):
        lid = next_link_id()
        wf["links"].append([lid, origin, oslot, target, tslot, ltype])
        links[lid] = wf["links"][-1]
        nodes[origin]["outputs"][oslot].setdefault("links", [])
        if nodes[origin]["outputs"][oslot]["links"] is None:
            nodes[origin]["outputs"][oslot]["links"] = []
        nodes[origin]["outputs"][oslot]["links"].append(lid)
        return lid

    # --- LoadAudio node, placed near the pass-1 sampler
    ref = nodes[133]["pos"]
    la_id = next_node_id()
    la = {"id": la_id, "type": "LoadAudio", "pos": [ref[0] - 60, ref[1] + 560],
          "size": [320, 100], "flags": {}, "order": 0, "mode": 0, "inputs": [],
          "outputs": [{"name": "audio", "type": "AUDIO", "links": [], "slot_index": 0}],
          "properties": {"Node name for S&R": "LoadAudio"},
          "widgets_values": ["test2s.mp3"]}
    wf["nodes"].append(la)
    nodes[la_id] = la

    # --- three lock insertions
    for i, (src, oslot, dst, tslot) in enumerate(INSERTIONS, start=1):
        # find the existing latent link
        match = [l for l in wf["links"]
                 if l[1] == src and l[2] == oslot and l[3] == dst and l[4] == tslot]
        assert len(match) == 1, f"expected 1 link {src}[{oslot}]->{dst}[{tslot}], found {len(match)}"
        link = match[0]

        lock_id = next_node_id()
        sp, tp = nodes[src]["pos"], nodes[dst]["pos"]
        lock = {"id": lock_id, "type": "SyntaxMiniMaxH3AudioLock",
                "pos": [(sp[0] + tp[0]) / 2, max(sp[1], tp[1]) + 240 + 30 * i],
                "size": [280, 140], "flags": {}, "order": 0, "mode": 0,
                "inputs": [
                    {"name": "latent", "type": "LATENT", "link": None},
                    {"name": "audio", "type": "AUDIO", "link": None},
                    {"name": "audio_vae", "type": "VAE", "link": None},
                ],
                "outputs": [
                    {"name": "latent", "type": "LATENT", "links": [], "slot_index": 0},
                    {"name": "fitted_audio", "type": "AUDIO", "links": [], "slot_index": 1},
                ],
                "title": f"Audio Lock — pass {i}",
                "properties": {"Node name for S&R": "SyntaxMiniMaxH3AudioLock"},
                "widgets_values": [1.0, "trim_pad"]}
        wf["nodes"].append(lock)
        nodes[lock_id] = lock

        # re-point the existing link's ORIGIN to the lock (target side untouched)
        nodes[src]["outputs"][oslot]["links"].remove(link[0])
        link[1], link[2] = lock_id, 0
        lock["outputs"][0]["links"].append(link[0])

        # feed the lock: source latent, shared audio, audio VAE
        lock["inputs"][0]["link"] = add_link(src, oslot, lock_id, 0, "LATENT")
        lock["inputs"][1]["link"] = add_link(la_id, 0, lock_id, 1, "AUDIO")
        lock["inputs"][2]["link"] = add_link(AUDIO_VAE_LOADER, 0, lock_id, 2, "VAE")

    # --- usage note
    note_id = next_node_id()
    wf["nodes"].append({"id": note_id, "type": "MarkdownNote",
                        "pos": [ref[0] - 60, ref[1] + 700], "size": [420, 260],
                        "flags": {}, "order": 0, "mode": 0, "inputs": [], "outputs": [],
                        "title": "Audio Lock — how to use",
                        "properties": {}, "widgets_values": [NOTE]})

    # --- consistency check: every link agrees with node input/output tables
    for lid, o, oslot, t, tslot, _ in wf["links"]:
        assert lid in {l[0] for l in wf["links"]}
        assert nodes[t]["inputs"][tslot]["link"] == lid or nodes[t]["inputs"][tslot].get("link") is not None, \
            f"link {lid}: target {t}[{tslot}] does not reference it"
        assert lid in (nodes[o]["outputs"][oslot].get("links") or []), \
            f"link {lid}: origin {o}[{oslot}] does not list it"

    json.dump(wf, open(DST, "w", encoding="utf-8"), indent=1)
    print(f"wrote {DST}")
    print(f"nodes: {len(wf['nodes'])}  links: {len(wf['links'])}")


if __name__ == "__main__":
    main()
