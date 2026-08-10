"""Build minimax_multicut_context.json — a clean shot-continuation workflow.

Previous shot video in -> last-22-frame context + anchor frame + locked song
slice -> 3-pass MiniMax H3 (base / 1.5x refine / 1.5x refine, Spectrum on the
refine passes) -> final mp4 muxed with the ORIGINAL audio (bit-perfect).

Run: & "G:\comfyui build\venv\Scripts\python.exe" tools\make_multicut_workflow.py
"""
import json
import os

WF_DIR = r"G:\comfyui build\ComfyUI\user\default\workflows"
DST = os.path.join(WF_DIR, "minimax_multicut_context.json")

PROMPT = ("Continuing seamlessly from <Video 1>, the same character and location. "
          "She sings the line directly to camera, natural handheld motion. "
          "Keep wardrobe, lighting, color grade and camera style consistent with <Video 1>.")

NOTE = """## Multi-cut shot continuation (Syntax)
Per shot:
1. **Load Video** = the PREVIOUS shot's rendered clip (context comes from its tail,
   last 22 frames by default - `max_context_frames`).
2. **Load Image** = anchor first frame for THIS shot (e.g. IDV2V splice frame,
   or the previous clip's last frame).
3. **Load Audio** = the song sliced to THIS shot's time range. It is frozen into
   the latent (Audio Lock) so video syncs to it; the final mp4 muxes the
   bit-perfect original via `fitted_audio`.
4. **Prompt**: refer to the previous shot as `<Video 1>` and (if you wire
   `ref_audio`) audio as `<Audio 1>`. The anchor frame is `<Picture 1>`.
5. **Length** node: frames at 24fps, snaps to the 17k+5 grid (73 = ~3s).

3 passes: 25 steps base -> 1.5x latent upscale, refine from step 5 ->
1.5x again, refine from step 15 (Spectrum-accelerated refines)."""


class B:
    def __init__(self):
        self.nodes, self.links, self.groups = [], [], []
        self.nid, self.lid = 0, 0
        self.by_id = {}

    def add(self, type_, pos, size, widgets=None, ins=None, outs=None, title=None):
        self.nid += 1
        node = {"id": self.nid, "type": type_, "pos": list(pos), "size": list(size),
                "flags": {}, "order": 0, "mode": 0,
                "inputs": [], "outputs": [],
                "properties": {"Node name for S&R": type_},
                "widgets_values": widgets if widgets is not None else []}
        for name, t in (ins or []):
            entry = {"name": name, "type": t, "link": None}
            node["inputs"].append(entry)
        for i, (name, t) in enumerate(outs or []):
            node["outputs"].append({"name": name, "type": t, "links": [], "slot_index": i})
        if title:
            node["title"] = title
        self.nodes.append(node)
        self.by_id[self.nid] = node
        return self.nid

    def widget_input(self, nid, name, t):
        """Convert a widget to an input socket (frontend matches by 'widget' key)."""
        self.by_id[nid]["inputs"].append({"name": name, "type": t, "link": None,
                                          "widget": {"name": name}})

    def _in_slot(self, nid, name):
        for i, e in enumerate(self.by_id[nid]["inputs"]):
            if e["name"] == name:
                return i
        raise KeyError(f"node {nid} has no input '{name}'")

    def link(self, src, oslot, dst, in_name, t):
        self.lid += 1
        tslot = self._in_slot(dst, in_name)
        self.links.append([self.lid, src, oslot, dst, tslot, t])
        self.by_id[src]["outputs"][oslot]["links"].append(self.lid)
        self.by_id[dst]["inputs"][tslot]["link"] = self.lid

    def group(self, title, x, y, w, h, color="#3f789e"):
        self.groups.append({"id": len(self.groups) + 1, "title": title,
                            "bounding": [x, y, w, h], "color": color,
                            "font_size": 24, "flags": {}})

    def dump(self):
        return {"id": "syntax-multicut-context", "revision": 0,
                "last_node_id": self.nid, "last_link_id": self.lid,
                "nodes": self.nodes, "links": self.links, "groups": self.groups,
                "config": {}, "extra": {}, "version": 0.4}


CTX_INS = [("clip", "CLIP"), ("vae", "VAE"), ("audio_vae", "VAE"),
           ("first_frame", "IMAGE"), ("last_frame", "IMAGE"),
           ("ref_image_1", "IMAGE"), ("ref_image_2", "IMAGE"),
           ("context_frames", "IMAGE"), ("context_audio", "AUDIO"),
           ("ref_audio", "AUDIO")]
CTX_OUTS = [("positive", "CONDITIONING"), ("latent", "LATENT")]
# pass-1 canvas 864x480 (16:9 @ 0.4MP, the proven ladder: 864x480 -> 1280x704 -> 1920x1056).
# Starting at the model's full 1344x768 canvas and upscaling PAST it produces heavy artifacts.
CTX_W = [PROMPT, 864, 480, 73, "match", 22]  # prompt,width,height,length,context_size,max_context_frames
LOCK_INS = [("latent", "LATENT"), ("audio", "AUDIO"), ("audio_vae", "VAE")]
LOCK_OUTS = [("latent", "LATENT"), ("fitted_audio", "AUDIO")]
SEED = 3712


def main():
    b = B()

    # ---- column A: models -------------------------------------------------
    unet = b.add("UNETLoader", (-1980, -640), (340, 82),
                 ["minimax_h3_fl2va_pruned_fp8_scaled.safetensors", "default"],
                 outs=[("MODEL", "MODEL")])
    clip = b.add("CLIPLoader", (-1980, -500), (340, 106),
                 ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "minimax", "default"],
                 outs=[("CLIP", "CLIP")])
    vvae = b.add("VAELoader", (-1980, -340), (340, 58),
                 ["minimax_h3_video_vae_fp16.safetensors"], outs=[("VAE", "VAE")])
    avae = b.add("VAELoader", (-1980, -230), (340, 58),
                 ["minimax_h3_audio_vae_fp32.safetensors"], outs=[("VAE", "VAE")],
                 title="VAE Loader (AUDIO)")
    sol = b.add("SolAttnPatch", (-1980, -110), (340, 300),
                [1.3, 0.2, 0.9, 4096, True, "exact_kv_and_rows", False, "2d_frame", False, False, ""],
                ins=[("model", "MODEL")], outs=[("MODEL", "MODEL")])
    spec = b.add("SpectrumApplyMiniMaxH3", (-1980, 240), (340, 320),
                 [True, 0.5, 4, 0.1, 2, 0.75, 5, 1, 8, False, "system_ram"],
                 ins=[("model", "MODEL")], outs=[("MODEL", "MODEL")],
                 title="Spectrum (refine passes)")
    b.link(unet, 0, sol, "model", "MODEL")
    b.link(sol, 0, spec, "model", "MODEL")

    # ---- column B: shot inputs -------------------------------------------
    prevvid = b.add("LoadVideo", (-1560, -640), (320, 82), ["previous_shot.mp4"],
                    outs=[("VIDEO", "VIDEO")], title="Load Video — PREVIOUS shot")
    comp = b.add("GetVideoComponents", (-1560, -500), (320, 106), [],
                 ins=[("video", "VIDEO")],
                 outs=[("images", "IMAGE"), ("audio", "AUDIO"), ("fps", "FLOAT"), ("bit_depth", "INT")])
    anchor = b.add("LoadImage", (-1560, -340), (320, 314), ["example.png", "image"],
                   outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
                   title="Load Image — anchor first frame")
    song = b.add("LoadAudio", (-1560, 40), (320, 100), ["test2s.mp3"],
                 outs=[("audio", "AUDIO")], title="Load Audio — song slice for THIS shot")
    prompt = b.add("PrimitiveStringMultiline", (-1560, 200), (320, 210), [PROMPT],
                   outs=[("STRING", "STRING")], title="Prompt (shared, all passes)")
    length = b.add("PrimitiveInt", (-1560, 470), (320, 82), [73, "fixed"],
                   outs=[("INT", "INT")], title="Length (frames @24fps, 17k+5)")
    b.link(prevvid, 0, comp, "video", "VIDEO")

    def context_node(x, y, title, with_wh_inputs):
        cid = b.add("SyntaxMiniMaxH3ContextToVideo", (x, y), (330, 360), list(CTX_W),
                    ins=list(CTX_INS), outs=list(CTX_OUTS), title=title)
        b.widget_input(cid, "prompt", "STRING")
        b.widget_input(cid, "length", "INT")
        if with_wh_inputs:
            b.widget_input(cid, "width", "INT")
            b.widget_input(cid, "height", "INT")
        b.link(clip, 0, cid, "clip", "CLIP")
        b.link(vvae, 0, cid, "vae", "VAE")
        b.link(avae, 0, cid, "audio_vae", "VAE")
        b.link(anchor, 0, cid, "first_frame", "IMAGE")
        b.link(comp, 0, cid, "context_frames", "IMAGE")
        b.link(comp, 1, cid, "context_audio", "AUDIO")
        b.link(prompt, 0, cid, "prompt", "STRING")
        b.link(length, 0, cid, "length", "INT")
        return cid

    def lock_node(x, y, title, latent_src, latent_slot):
        lid = b.add("SyntaxMiniMaxH3AudioLock", (x, y), (280, 140), [1.0, "trim_pad"],
                    ins=list(LOCK_INS), outs=list(LOCK_OUTS), title=title)
        b.link(latent_src, latent_slot, lid, "latent", "LATENT")
        b.link(song, 0, lid, "audio", "AUDIO")
        b.link(avae, 0, lid, "audio_vae", "VAE")
        return lid

    # ---- column C: pass 1 -------------------------------------------------
    c1 = context_node(-1140, -640, "Context Conditioning — pass 1", False)
    z1 = b.add("ConditioningZeroOut", (-1140, -220), (280, 40), [],
               ins=[("conditioning", "CONDITIONING")], outs=[("CONDITIONING", "CONDITIONING")])
    b.link(c1, 0, z1, "conditioning", "CONDITIONING")
    lock1 = lock_node(-1140, -130, "Audio Lock — pass 1", c1, 1)
    noise = b.add("RandomNoise", (-1140, 70), (280, 82), [SEED, "fixed"],
                  outs=[("NOISE", "NOISE")])
    ksel = b.add("KSamplerSelect", (-1140, 200), (280, 58), ["res_multistep"],
                 outs=[("SAMPLER", "SAMPLER")])
    sched = b.add("BasicScheduler", (-1140, 310), (280, 106), ["simple", 25, 1.0],
                  ins=[("model", "MODEL")], outs=[("SIGMAS", "SIGMAS")])
    guide = b.add("BasicGuider", (-1140, 470), (280, 60), [],
                  ins=[("model", "MODEL"), ("conditioning", "CONDITIONING")],
                  outs=[("GUIDER", "GUIDER")])
    p1 = b.add("SamplerCustomAdvanced", (-1140, 590), (280, 120), [],
               ins=[("noise", "NOISE"), ("guider", "GUIDER"), ("sampler", "SAMPLER"),
                    ("sigmas", "SIGMAS"), ("latent_image", "LATENT")],
               outs=[("output", "LATENT"), ("denoised_output", "LATENT")],
               title="Pass 1 — base sample (25 steps)")
    b.link(unet, 0, sched, "model", "MODEL")
    b.link(unet, 0, guide, "model", "MODEL")
    b.link(c1, 0, guide, "conditioning", "CONDITIONING")
    b.link(noise, 0, p1, "noise", "NOISE")
    b.link(guide, 0, p1, "guider", "GUIDER")
    b.link(ksel, 0, p1, "sampler", "SAMPLER")
    b.link(sched, 0, p1, "sigmas", "SIGMAS")
    b.link(lock1, 0, p1, "latent_image", "LATENT")

    # ---- refine pass builder ---------------------------------------------
    UP_INS = [("samples", "LATENT"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING")]
    UP_OUTS = [("latent", "LATENT"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
               ("width", "INT"), ("height", "INT")]

    def refine_pass(x, prev_latent, prev_lslot, prev_pos, prev_neg, start_step, tag):
        up = b.add("MiniMaxH3VideoLatentUpscale", (x, -640), (300, 150), [1.5, "bislerp"],
                   ins=list(UP_INS), outs=list(UP_OUTS), title=f"Latent Upscale 1.5x — {tag}")
        b.link(prev_latent, prev_lslot, up, "samples", "LATENT")
        b.link(prev_pos, 0, up, "positive", "CONDITIONING")
        b.link(prev_neg, 0, up, "negative", "CONDITIONING")
        c = context_node(x, -430, f"Context Conditioning — {tag}", True)
        b.link(up, 3, c, "width", "INT")
        b.link(up, 4, c, "height", "INT")
        z = b.add("ConditioningZeroOut", (x, -10), (280, 40), [],
                  ins=[("conditioning", "CONDITIONING")], outs=[("CONDITIONING", "CONDITIONING")])
        b.link(c, 0, z, "conditioning", "CONDITIONING")
        lk = lock_node(x, 80, f"Audio Lock — {tag}", up, 0)
        ks = b.add("KSamplerAdvanced", (x, 280), (300, 320),
                   ["enable", SEED, "fixed", 25, 1.0, "res_multistep", "simple",
                    start_step, 10000, "disable"],
                   ins=[("model", "MODEL"), ("positive", "CONDITIONING"),
                        ("negative", "CONDITIONING"), ("latent_image", "LATENT")],
                   outs=[("LATENT", "LATENT")],
                   title=f"{tag} — refine from step {start_step}")
        b.link(spec, 0, ks, "model", "MODEL")
        b.link(c, 0, ks, "positive", "CONDITIONING")
        b.link(z, 0, ks, "negative", "CONDITIONING")
        b.link(lk, 0, ks, "latent_image", "LATENT")
        return ks, c, z

    p2, c2, z2 = refine_pass(-640, p1, 0, c1, z1, 5, "pass 2")
    p3, c3, z3 = refine_pass(-180, p2, 0, c2, z2, 15, "pass 3")

    # ---- output -----------------------------------------------------------
    dec = b.add("VAEDecode", (300, -640), (240, 60), [],
                ins=[("samples", "LATENT"), ("vae", "VAE")], outs=[("IMAGE", "IMAGE")])
    vid = b.add("CreateVideo", (300, -520), (280, 120), [24.0, 8],
                ins=[("images", "IMAGE"), ("audio", "AUDIO")], outs=[("VIDEO", "VIDEO")],
                title="Create Video — ORIGINAL audio mux")
    save = b.add("SaveVideo", (300, -340), (300, 140),
                 ["minimax_multicut/shot", "mp4", "h264"],
                 ins=[("video", "VIDEO")], outs=[], title="Save shot")
    b.link(p3, 0, dec, "samples", "LATENT")
    b.link(vvae, 0, dec, "vae", "VAE")
    b.link(dec, 0, vid, "images", "IMAGE")
    b.link(lock1, 1, vid, "audio", "AUDIO")  # fitted_audio: bit-perfect original
    b.link(vid, 0, save, "video", "VIDEO")
    b.add("MarkdownNote", (300, -140), (460, 380), [NOTE], title="How to use")

    # ---- groups -----------------------------------------------------------
    b.group("1 · MODELS", -2010, -720, 420, 1320, "#444488")
    b.group("2 · SHOT INPUTS", -1590, -720, 400, 1320, "#3f789e")
    b.group("3 · PASS 1 — BASE", -1170, -720, 360, 1440, "#88663f")
    b.group("4 · PASS 2 — REFINE 1.5x", -670, -720, 360, 1440, "#886a3f")
    b.group("5 · PASS 3 — REFINE 1.5x", -210, -720, 360, 1440, "#88553f")
    b.group("6 · OUTPUT", 270, -720, 520, 990, "#3f8855")

    wf = b.dump()
    # consistency check
    nodes = {n["id"]: n for n in wf["nodes"]}
    for lid, o, oslot, t, tslot, _ in wf["links"]:
        assert nodes[t]["inputs"][tslot]["link"] == lid, f"link {lid} target mismatch"
        assert lid in nodes[o]["outputs"][oslot]["links"], f"link {lid} origin mismatch"
    json.dump(wf, open(DST, "w", encoding="utf-8"), indent=1)
    print(f"wrote {DST}")
    print(f"nodes: {len(wf['nodes'])}  links: {len(wf['links'])}  groups: {len(wf['groups'])}")


if __name__ == "__main__":
    main()
