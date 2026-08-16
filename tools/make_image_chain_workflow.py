"""Build Syntax_H3_ImageChain.json - drop N images (10-15), get ONE continuous
video that flows through all of them. Each consecutive pair img[k]->img[k+1] is a
scene-transition shot (both images as <Picture 1>/<Picture 2> refs, first/last
anchors, scene prompt) via the existing ContextToVideo seam; shots share their
boundary image so they concatenate into one seamless clip. No new node -> no
ComfyUI restart needed. Mash any image in by pointing each LoadImage at a file.

Run (default 12 images):
  & "G:\comfyui build\venv\Scripts\python.exe" tools\make_image_chain_workflow.py
Run with N images (e.g. 3 for a quick test, 15 for the full thing):
  & "G:\comfyui build\venv\Scripts\python.exe" tools\make_image_chain_workflow.py 3
"""
import json
import sys

from make_longform_workflow import B, conv, UNET, TURBO, CLIPN

DST = r"G:\comfyui build\ComfyUI\user\default\workflows\Syntax_H3_ImageChain.json"

# per-shot scene prompt (edit any seam's widget to art-direct a specific hop)
SCENE_PROMPT = (
    "A cinematic scene containing BOTH <Picture 1> and <Picture 2> together in the "
    "same frame; it opens on <Picture 1> and the focus gradually shifts to reveal "
    "<Picture 2>, both visible throughout. Soft natural light, gentle motion.")

# ContextToVideo widget order: prompt, width, height, length, inject_at,
# context_size, max_context_frames, anchor_mode, pin_context
SEAM_W = [SCENE_PROMPT, 864, 480, 45, "", "max", 22, "head", False]


def main(n_images=12):
    n_images = max(2, n_images)
    b = B()

    # ---- shared models -----------------------------------------------------
    unet = b.add("UNETLoader", (-1000, -700), (360, 82), [UNET, "default"],
                 outs=[("MODEL", "MODEL")])
    lora = b.add("LoraLoaderModelOnly", (-1000, -600), (360, 82), [TURBO, 1.0],
                 ins=[("model", "MODEL")], outs=[("MODEL", "MODEL")], title="Turbo LoRA (4-step)")
    prev = b.add("ModelPreviewOverrideKJ", (-1000, -480), (360, 150),
                 [1024, 80, True, 1, 12, "none"],
                 ins=[("model", "MODEL")], outs=[("MODEL", "MODEL")], title="Live preview")
    clip = b.add("CLIPLoader", (-1000, -290), (360, 106), [CLIPN, "minimax", "default"],
                 outs=[("CLIP", "CLIP")])
    vvae = b.add("VAELoader", (-1000, -150), (360, 58),
                 ["minimax_h3_video_vae_fp16.safetensors"], outs=[("VAE", "VAE")])
    avae = b.add("VAELoader", (-1000, -70), (360, 58),
                 ["minimax_h3_audio_vae_fp32.safetensors"], outs=[("VAE", "VAE")],
                 title="VAE Loader (AUDIO)")
    ksel = b.add("KSamplerSelect", (-1000, 30), (360, 58), ["euler"],
                 outs=[("SAMPLER", "SAMPLER")])
    sched = b.add("BasicScheduler", (-1000, 120), (360, 106), ["beta", 8, 1.0],
                  ins=[("model", "MODEL")], outs=[("SIGMAS", "SIGMAS")],
                  title="turbo schedule (8 steps)")
    b.link(unet, 0, lora, "model", "MODEL")
    b.link(lora, 0, prev, "model", "MODEL")
    b.link(prev, 0, sched, "model", "MODEL")

    # ---- the N image slots (mash any image into these) ---------------------
    imgs = []
    for i in range(n_images):
        node = b.add("LoadImage", (-560, -700 + i * 150), (280, 130), ["example.png", "image"],
                     outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")], title=f"image[{i}]")
        imgs.append(node)

    # ---- one scene-transition shot per consecutive pair --------------------
    shot_frames = []
    for k in range(n_images - 1):
        x = -180 + k * 560
        refs = b.add("ImageBatch", (x, -700), (220, 60), [],
                     ins=[("image1", "IMAGE"), ("image2", "IMAGE")], outs=[("IMAGE", "IMAGE")],
                     title=f"shot {k}: refs [{k}]+[{k + 1}]")
        b.link(imgs[k], 0, refs, "image1", "IMAGE")
        b.link(imgs[k + 1], 0, refs, "image2", "IMAGE")

        seam = b.add("SyntaxMiniMaxH3ContextToVideo", (x, -620), (340, 400), list(SEAM_W),
                     ins=[("clip", "CLIP"), ("vae", "VAE"), ("audio_vae", "VAE"),
                          ("first_frame", "IMAGE"), ("last_frame", "IMAGE"),
                          ("ref_images", "IMAGE")],
                     outs=[("positive", "CONDITIONING"), ("latent", "LATENT"),
                           ("trim_frames", "INT")],
                     title=f"shot {k}: img[{k}] -> img[{k + 1}]")
        b.link(clip, 0, seam, "clip", "CLIP")
        b.link(vvae, 0, seam, "vae", "VAE")
        b.link(avae, 0, seam, "audio_vae", "VAE")
        b.link(imgs[k], 0, seam, "first_frame", "IMAGE")
        b.link(imgs[k + 1], 0, seam, "last_frame", "IMAGE")
        b.link(refs, 0, seam, "ref_images", "IMAGE")

        noise = b.add("RandomNoise", (x, -190), (300, 82), [4210 + k, "fixed"],
                      outs=[("NOISE", "NOISE")])
        guide = b.add("BasicGuider", (x, -90), (300, 60),
                      ins=[("model", "MODEL"), ("conditioning", "CONDITIONING")],
                      outs=[("GUIDER", "GUIDER")])
        samp = b.add("SamplerCustomAdvanced", (x, 10), (300, 120),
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

        dec = b.add("VAEDecode", (x, 150), (240, 60),
                    ins=[("samples", "LATENT"), ("vae", "VAE")], outs=[("IMAGE", "IMAGE")],
                    title=f"shot {k}: frames")
        b.link(samp, 0, dec, "samples", "LATENT")
        b.link(vvae, 0, dec, "vae", "VAE")
        shot_frames.append(dec)

    # ---- concatenate every shot into one continuous clip -------------------
    fx = -180 + (n_images - 1) * 560
    acc = shot_frames[0]
    for k in range(1, len(shot_frames)):
        cat = b.add("ImageBatch", (fx, -700 + k * 80), (220, 60), [],
                    ins=[("image1", "IMAGE"), ("image2", "IMAGE")], outs=[("IMAGE", "IMAGE")],
                    title=f"join shots 0..{k}")
        b.link(acc, 0, cat, "image1", "IMAGE")
        b.link(shot_frames[k], 0, cat, "image2", "IMAGE")
        acc = cat

    vid = b.add("CreateVideo", (fx, 40), (260, 100), [24.0, 8],
                ins=[("images", "IMAGE"), ("audio", "AUDIO")], outs=[("VIDEO", "VIDEO")])
    b.link(acc, 0, vid, "images", "IMAGE")
    sv = b.add("SaveVideo", (fx, 200), (280, 140), ["syntax_chain/image_chain", "mp4", "h264"],
               ins=[("video", "VIDEO")], outs=[], title="Save the chained video")
    b.link(vid, 0, sv, "video", "VIDEO")

    note = (f"IMAGE CHAIN - {n_images} images -> {n_images - 1} transition shots -> "
            "one continuous video.\n"
            "- Point each image[i] LoadImage at any file; consecutive pairs become a "
            "both-in-scene transition (both as <Picture 1>/<Picture 2> refs).\n"
            "- Shots share their boundary image, so they concatenate smoothly.\n"
            "- The PROMPT (per seam) is the dial. Regenerate with a different N: "
            "make_image_chain_workflow.py 3  (quick test) ... 15 (full).\n"
            "- Long: N-1 shots x 45 frames. Test with N=3 before the full run.")
    b.add("MarkdownNote", (-560, -750 + n_images * 150), (520, 200), [note], title="How to use")

    wf = b.dump()
    nodes = {n["id"]: n for n in wf["nodes"]}
    for lid, o, oslot, t, tslot, _ in wf["links"]:
        assert nodes[t]["inputs"][tslot]["link"] == lid
        assert lid in nodes[o]["outputs"][oslot]["links"]
    json.dump(wf, open(DST, "w", encoding="utf-8"), indent=1)
    print(f"wrote {DST}  ({n_images} images, {n_images - 1} shots)  "
          f"nodes={len(wf['nodes'])} links={len(wf['links'])}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    main(n)
