"""Build Syntax_H3_SceneTransition.json - drop two images, get ONE scene that
contains BOTH and shifts focus A->B. Uses the existing ContextToVideo seam:
both images become <Picture 1>/<Picture 2> refs (available every frame), first/
last anchors drive the direction, and the scene prompt composes both. No new
node - the seam is already registered, so no ComfyUI restart is needed.
Run: & "G:\comfyui build\venv\Scripts\python.exe" tools\make_scene_transition_workflow.py
"""
import json

from make_longform_workflow import B, conv, UNET, TURBO, CLIPN

DST = r"G:\comfyui build\ComfyUI\user\default\workflows\Syntax_H3_SceneTransition.json"

SCENE_PROMPT = (
    "A cinematic close-up scene containing BOTH a red flower (<Picture 1>) and a "
    "woman (<Picture 2>) together in the same frame. It opens on the flower filling "
    "the frame, then the woman is revealed beside and behind it; both stay visible "
    "as the focus gradually shifts from the flower to the woman. Soft natural light, "
    "shallow depth of field, gentle handheld motion.")

# ContextToVideo widget order: prompt, width, height, length, inject_at,
# context_size, max_context_frames, anchor_mode, pin_context
SEAM_W = [SCENE_PROMPT, 864, 480, 45, "", "max", 22, "head", False]


def main():
    b = B()
    unet = b.add("UNETLoader", (-900, -400), (360, 82), [UNET, "default"],
                 outs=[("MODEL", "MODEL")])
    lora = b.add("LoraLoaderModelOnly", (-900, -300), (360, 82), [TURBO, 1.0],
                 ins=[("model", "MODEL")], outs=[("MODEL", "MODEL")],
                 title="Turbo LoRA (4-step)")
    prev = b.add("ModelPreviewOverrideKJ", (-900, -180), (360, 150),
                 [1024, 80, True, 1, 12, "none"],
                 ins=[("model", "MODEL")], outs=[("MODEL", "MODEL")], title="Live preview")
    clip = b.add("CLIPLoader", (-900, 10), (360, 106), [CLIPN, "minimax", "default"],
                 outs=[("CLIP", "CLIP")])
    vvae = b.add("VAELoader", (-900, 150), (360, 58),
                 ["minimax_h3_video_vae_fp16.safetensors"], outs=[("VAE", "VAE")])
    avae = b.add("VAELoader", (-900, 230), (360, 58),
                 ["minimax_h3_audio_vae_fp32.safetensors"], outs=[("VAE", "VAE")],
                 title="VAE Loader (AUDIO)")
    ksel = b.add("KSamplerSelect", (-900, 330), (360, 58), ["euler"],
                 outs=[("SAMPLER", "SAMPLER")])
    sched = b.add("BasicScheduler", (-900, 420), (360, 106), ["beta", 8, 1.0],
                  ins=[("model", "MODEL")], outs=[("SIGMAS", "SIGMAS")],
                  title="turbo schedule (8 steps)")
    b.link(unet, 0, lora, "model", "MODEL")
    b.link(lora, 0, prev, "model", "MODEL")
    b.link(prev, 0, sched, "model", "MODEL")

    img_a = b.add("LoadImage", (-500, -400), (300, 314), ["example.png", "image"],
                  outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
                  title="Image A = <Picture 1> + first frame")
    img_b = b.add("LoadImage", (-500, -60), (300, 314), ["example.png", "image"],
                  outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
                  title="Image B = <Picture 2> + last frame")
    refs = b.add("ImageBatch", (-160, -400), (220, 60), [],
                 ins=[("image1", "IMAGE"), ("image2", "IMAGE")], outs=[("IMAGE", "IMAGE")],
                 title="ref batch: A=<Picture 1>, B=<Picture 2>")
    b.link(img_a, 0, refs, "image1", "IMAGE")
    b.link(img_b, 0, refs, "image2", "IMAGE")

    seam = b.add("SyntaxMiniMaxH3ContextToVideo", (100, -400), (360, 420), list(SEAM_W),
                 ins=[("clip", "CLIP"), ("vae", "VAE"), ("audio_vae", "VAE"),
                      ("first_frame", "IMAGE"), ("last_frame", "IMAGE"),
                      ("ref_images", "IMAGE")],
                 outs=[("positive", "CONDITIONING"), ("latent", "LATENT"), ("trim_frames", "INT")],
                 title="Scene seam: both as refs + A/B anchors")
    b.link(clip, 0, seam, "clip", "CLIP")
    b.link(vvae, 0, seam, "vae", "VAE")
    b.link(avae, 0, seam, "audio_vae", "VAE")
    b.link(img_a, 0, seam, "first_frame", "IMAGE")
    b.link(img_b, 0, seam, "last_frame", "IMAGE")
    b.link(refs, 0, seam, "ref_images", "IMAGE")

    noise = b.add("RandomNoise", (520, -400), (300, 82), [777, "fixed"],
                  outs=[("NOISE", "NOISE")])
    guide = b.add("BasicGuider", (520, -290), (300, 60),
                  ins=[("model", "MODEL"), ("conditioning", "CONDITIONING")],
                  outs=[("GUIDER", "GUIDER")])
    samp = b.add("SamplerCustomAdvanced", (520, -190), (300, 120),
                 ins=[("noise", "NOISE"), ("guider", "GUIDER"), ("sampler", "SAMPLER"),
                      ("sigmas", "SIGMAS"), ("latent_image", "LATENT")],
                 outs=[("output", "LATENT"), ("denoised_output", "LATENT")])
    b.link(prev, 0, guide, "model", "MODEL")
    b.link(seam, 0, guide, "conditioning", "CONDITIONING")
    b.link(noise, 0, samp, "noise", "NOISE")
    b.link(guide, 0, samp, "guider", "GUIDER")
    b.link(ksel, 0, samp, "sampler", "SAMPLER")
    b.link(sched, 0, samp, "sigmas", "SIGMAS")
    b.link(seam, 1, samp, "latent_image", "LATENT")

    dec = b.add("VAEDecode", (870, -400), (240, 60),
                ins=[("samples", "LATENT"), ("vae", "VAE")], outs=[("IMAGE", "IMAGE")])
    b.link(samp, 0, dec, "samples", "LATENT")
    b.link(vvae, 0, dec, "vae", "VAE")
    vid = b.add("CreateVideo", (870, -300), (260, 100), [24.0, 8],
                ins=[("images", "IMAGE"), ("audio", "AUDIO")], outs=[("VIDEO", "VIDEO")])
    b.link(dec, 0, vid, "images", "IMAGE")
    sv = b.add("SaveVideo", (870, -160), (280, 140),
               ["syntax_scene/transition", "mp4", "h264"],
               ins=[("video", "VIDEO")], outs=[], title="Save scene transition")
    b.link(vid, 0, sv, "video", "VIDEO")

    note = ("SCENE TRANSITION - both images live in ONE scene, focus shifts A->B.\n"
            "- Both images are refs (<Picture 1>=A, <Picture 2>=B) so both stay "
            "available every frame; first/last anchors set the direction.\n"
            "- The PROMPT is the main dial: name both pictures and describe them "
            "co-present + the focus shift.\n"
            "- If the ENDS snap too hard to one image, disconnect last_frame (and/or "
            "first_frame) and let refs+prompt carry it.\n"
            "- context_size=max keeps ref identity; length 45 keeps the scene short.")
    b.add("MarkdownNote", (100, 60), (360, 200), [note], title="How to use")

    wf = b.dump()
    nodes = {n["id"]: n for n in wf["nodes"]}
    for lid, o, oslot, t, tslot, _ in wf["links"]:
        assert nodes[t]["inputs"][tslot]["link"] == lid
        assert lid in nodes[o]["outputs"][oslot]["links"]
    json.dump(wf, open(DST, "w", encoding="utf-8"), indent=1)
    print(f"wrote {DST}  nodes={len(wf['nodes'])} links={len(wf['links'])}")


if __name__ == "__main__":
    main()
