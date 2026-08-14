"""Build Syntax_H3_ImageMorph.json - drop two images, get a morph clip that
passes through a real mix. Spec: docs/specs/2026-08-14-h3-image-morph-design.md.
Run: & "G:\comfyui build\venv\Scripts\python.exe" tools\make_image_morph_workflow.py
"""
import json

from make_longform_workflow import B, conv, UNET, TURBO, CLIPN

DST = r"G:\comfyui build\ComfyUI\user\default\workflows\Syntax_H3_ImageMorph.json"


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
    ksel = b.add("KSamplerSelect", (-900, 250), (360, 58), ["euler"],
                 outs=[("SAMPLER", "SAMPLER")])
    sched = b.add("BasicScheduler", (-900, 340), (360, 106), ["beta", 8, 1.0],
                  ins=[("model", "MODEL")], outs=[("SIGMAS", "SIGMAS")],
                  title="turbo schedule (8 steps)")
    b.link(unet, 0, lora, "model", "MODEL")
    b.link(lora, 0, prev, "model", "MODEL")
    b.link(prev, 0, sched, "model", "MODEL")

    img_a = b.add("LoadImage", (-500, -400), (300, 314), ["example.png", "image"],
                  outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")], title="Image A -> frame 0")
    img_b = b.add("LoadImage", (-500, -60), (300, 314), ["example.png", "image"],
                  outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")], title="Image B -> last frame")

    morph = b.add("SyntaxMiniMaxH3ImageMorph", (-150, -300), (360, 340),
                  [864, 480, 22, 3, "ease",
                   "a single red flower, close up, soft light",
                   "a woman standing, close up, soft light"],
                  ins=[("clip", "CLIP"), ("vae", "VAE"),
                       ("image_a", "IMAGE"), ("image_b", "IMAGE"),
                       conv("prompt_a", "STRING"), conv("prompt_b", "STRING")],
                  outs=[("positive", "CONDITIONING"), ("latent", "LATENT")],
                  title="Image Morph (A -> mix -> B)")
    b.link(clip, 0, morph, "clip", "CLIP")
    b.link(vvae, 0, morph, "vae", "VAE")
    b.link(img_a, 0, morph, "image_a", "IMAGE")
    b.link(img_b, 0, morph, "image_b", "IMAGE")

    noise = b.add("RandomNoise", (250, -400), (300, 82), [777, "fixed"],
                  outs=[("NOISE", "NOISE")])
    guide = b.add("BasicGuider", (250, -290), (300, 60),
                  ins=[("model", "MODEL"), ("conditioning", "CONDITIONING")],
                  outs=[("GUIDER", "GUIDER")])
    samp = b.add("SamplerCustomAdvanced", (250, -190), (300, 120),
                 ins=[("noise", "NOISE"), ("guider", "GUIDER"), ("sampler", "SAMPLER"),
                      ("sigmas", "SIGMAS"), ("latent_image", "LATENT")],
                 outs=[("output", "LATENT"), ("denoised_output", "LATENT")])
    b.link(prev, 0, guide, "model", "MODEL")
    b.link(morph, 0, guide, "conditioning", "CONDITIONING")
    b.link(noise, 0, samp, "noise", "NOISE")
    b.link(guide, 0, samp, "guider", "GUIDER")
    b.link(ksel, 0, samp, "sampler", "SAMPLER")
    b.link(sched, 0, samp, "sigmas", "SIGMAS")
    b.link(morph, 1, samp, "latent_image", "LATENT")

    dec = b.add("VAEDecode", (600, -400), (240, 60),
                ins=[("samples", "LATENT"), ("vae", "VAE")], outs=[("IMAGE", "IMAGE")])
    b.link(samp, 0, dec, "samples", "LATENT")
    b.link(vvae, 0, dec, "vae", "VAE")
    vid = b.add("CreateVideo", (600, -300), (260, 100), [24.0, 8],
                ins=[("images", "IMAGE"), ("audio", "AUDIO")], outs=[("VIDEO", "VIDEO")])
    b.link(dec, 0, vid, "images", "IMAGE")
    sv = b.add("SaveVideo", (600, -160), (280, 140),
               ["syntax_morph/morph", "mp4", "h264"],
               ins=[("video", "VIDEO")], outs=[], title="Save morph clip")
    b.link(vid, 0, sv, "video", "VIDEO")

    wf = b.dump()
    nodes = {n["id"]: n for n in wf["nodes"]}
    for lid, o, oslot, t, tslot, _ in wf["links"]:
        assert nodes[t]["inputs"][tslot]["link"] == lid
        assert lid in nodes[o]["outputs"][oslot]["links"]
    json.dump(wf, open(DST, "w", encoding="utf-8"), indent=1)
    print(f"wrote {DST}  nodes={len(wf['nodes'])} links={len(wf['links'])}")


if __name__ == "__main__":
    main()
