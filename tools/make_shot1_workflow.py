"""Build minimax_shot1_reflock.json — seed-shot workflow with NO video input.

Identity reference image(s) + locked song slice only: ref2va-style `<Picture 1>`
conditioning through all 3 passes, audio frozen into the latent, final mp4
muxed with the bit-perfect original audio. Use this for the FIRST shot of a
sequence; switch to minimax_multicut_context.json once you have a previous
shot to feed as context.

Run: & "G:\comfyui build\venv\Scripts\python.exe" tools\make_shot1_workflow.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_multicut_workflow import (B, CTX_INS, CTX_OUTS, LOCK_INS, LOCK_OUTS, SEED, WF_DIR)

DST = os.path.join(WF_DIR, "minimax_shot1_reflock.json")

PROMPT = ("The woman from <Picture 1> sings the line directly to camera in a warm "
          "kitchen, close-up, her lips following the vocal line, natural handheld "
          "motion, cinematic lighting.")

NOTE = """## Seed shot (Syntax) — no video input
First shot of a sequence: identity ref image(s) + song slice only.
1. **Load Image** = identity reference -> `ref_image_1` = `<Picture 1>` in the prompt.
   (A second reference can be wired to `ref_image_2` = `<Picture 2>`.)
2. **Load Audio** = the song sliced to this shot. Frozen into the latent
   (Audio Lock): video syncs to it, final mp4 muxes the bit-perfect original.
3. No anchor frame, no context video - the model composes the shot freely
   around the identity refs.
Next shots: use minimax_multicut_context.json and feed THIS shot's mp4 as
the previous-shot context."""

# pass-1 canvas 864x480 (16:9 @ 0.4MP): proven ladder 864x480 -> 1280x704 -> 1920x1056.
CTX_W = [PROMPT, 864, 480, 73, "match", 22]


def context_node(b, x, y, title, deps, with_wh_inputs):
    clip, vvae, avae, refimg, prompt, length = deps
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
    b.link(refimg, 0, cid, "ref_image_1", "IMAGE")
    b.link(prompt, 0, cid, "prompt", "STRING")
    b.link(length, 0, cid, "length", "INT")
    return cid


def lock_node(b, x, y, title, latent_src, latent_slot, song, avae):
    lid = b.add("SyntaxMiniMaxH3AudioLock", (x, y), (280, 140), [1.0, "trim_pad"],
                ins=list(LOCK_INS), outs=list(LOCK_OUTS), title=title)
    b.link(latent_src, latent_slot, lid, "latent", "LATENT")
    b.link(song, 0, lid, "audio", "AUDIO")
    b.link(avae, 0, lid, "audio_vae", "VAE")
    return lid


def main():
    b = B()

    # ---- models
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

    # ---- shot inputs (no video!)
    refimg = b.add("LoadImage", (-1560, -640), (320, 314), ["example.png", "image"],
                   outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
                   title="Load Image — identity reference (<Picture 1>)")
    song = b.add("LoadAudio", (-1560, -270), (320, 100), ["test2s.mp3"],
                 outs=[("audio", "AUDIO")], title="Load Audio — song slice for THIS shot")
    prompt = b.add("PrimitiveStringMultiline", (-1560, -110), (320, 210), [PROMPT],
                   outs=[("STRING", "STRING")], title="Prompt (shared, all passes)")
    length = b.add("PrimitiveInt", (-1560, 160), (320, 82), [73, "fixed"],
                   outs=[("INT", "INT")], title="Length (frames @24fps, 17k+5)")

    deps = (clip, vvae, avae, refimg, prompt, length)

    # ---- pass 1
    c1 = context_node(b, -1140, -640, "Ref Conditioning — pass 1", deps, False)
    z1 = b.add("ConditioningZeroOut", (-1140, -220), (280, 40), [],
               ins=[("conditioning", "CONDITIONING")], outs=[("CONDITIONING", "CONDITIONING")])
    b.link(c1, 0, z1, "conditioning", "CONDITIONING")
    lock1 = lock_node(b, -1140, -130, "Audio Lock — pass 1", c1, 1, song, avae)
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

    # ---- refine passes
    UP_INS = [("samples", "LATENT"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING")]
    UP_OUTS = [("latent", "LATENT"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
               ("width", "INT"), ("height", "INT")]

    def refine_pass(x, prev_latent, prev_lslot, prev_pos, prev_neg, start_step, tag):
        up = b.add("MiniMaxH3VideoLatentUpscale", (x, -640), (300, 150), [1.5, "bislerp"],
                   ins=list(UP_INS), outs=list(UP_OUTS), title=f"Latent Upscale 1.5x — {tag}")
        b.link(prev_latent, prev_lslot, up, "samples", "LATENT")
        b.link(prev_pos, 0, up, "positive", "CONDITIONING")
        b.link(prev_neg, 0, up, "negative", "CONDITIONING")
        c = context_node(b, x, -430, f"Ref Conditioning — {tag}", deps, True)
        b.link(up, 3, c, "width", "INT")
        b.link(up, 4, c, "height", "INT")
        z = b.add("ConditioningZeroOut", (x, -10), (280, 40), [],
                  ins=[("conditioning", "CONDITIONING")], outs=[("CONDITIONING", "CONDITIONING")])
        b.link(c, 0, z, "conditioning", "CONDITIONING")
        lk = lock_node(b, x, 80, f"Audio Lock — {tag}", up, 0, song, avae)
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

    # ---- output
    dec = b.add("VAEDecode", (300, -640), (240, 60), [],
                ins=[("samples", "LATENT"), ("vae", "VAE")], outs=[("IMAGE", "IMAGE")])
    vid = b.add("CreateVideo", (300, -520), (280, 120), [24.0, 8],
                ins=[("images", "IMAGE"), ("audio", "AUDIO")], outs=[("VIDEO", "VIDEO")],
                title="Create Video — ORIGINAL audio mux")
    save = b.add("SaveVideo", (300, -340), (300, 140),
                 ["minimax_multicut/shot01", "mp4", "h264"],
                 ins=[("video", "VIDEO")], outs=[], title="Save shot")
    b.link(p3, 0, dec, "samples", "LATENT")
    b.link(vvae, 0, dec, "vae", "VAE")
    b.link(dec, 0, vid, "images", "IMAGE")
    b.link(lock1, 1, vid, "audio", "AUDIO")  # fitted_audio: bit-perfect original
    b.link(vid, 0, save, "video", "VIDEO")
    b.add("MarkdownNote", (300, -140), (460, 340), [NOTE], title="How to use")

    b.group("1 · MODELS", -2010, -720, 420, 1320, "#444488")
    b.group("2 · SHOT INPUTS (no video)", -1590, -720, 400, 1020, "#3f789e")
    b.group("3 · PASS 1 — BASE", -1170, -720, 360, 1440, "#88663f")
    b.group("4 · PASS 2 — REFINE 1.5x", -670, -720, 360, 1440, "#886a3f")
    b.group("5 · PASS 3 — REFINE 1.5x", -210, -720, 360, 1440, "#88553f")
    b.group("6 · OUTPUT", 270, -720, 520, 950, "#3f8855")

    wf = b.dump()
    wf["id"] = "syntax-shot1-reflock"
    nodes = {n["id"]: n for n in wf["nodes"]}
    for lid, o, oslot, t, tslot, _ in wf["links"]:
        assert nodes[t]["inputs"][tslot]["link"] == lid, f"link {lid} target mismatch"
        assert lid in nodes[o]["outputs"][oslot]["links"], f"link {lid} origin mismatch"
    json.dump(wf, open(DST, "w", encoding="utf-8"), indent=1)
    print(f"wrote {DST}")
    print(f"nodes: {len(wf['nodes'])}  links: {len(wf['links'])}  groups: {len(wf['groups'])}")


if __name__ == "__main__":
    main()
