"""Build Syntax_H3_AudioImageChain.json - drop a song + N images, get a
beat-synced video that transitions between the images ON the musical breaks.

The song drives the timing: SyntaxBeatAnalyzer finds the beat grid, SyntaxShotList
splits it into (N-1) beat-aligned windows, and per shot SyntaxGetShot hands the
beat-derived frame count (gen_frames) + the exact beat-cut length (exact_frames).
Each shot is a both-in-scene transition img[k]->img[k+1] (both images as
<Picture 1>/<Picture 2> refs on the existing ContextToVideo seam), its length
wired from the beat window. SyntaxSaveShot caches each shot and
SyntaxAssembleTimeline cuts every shot to its beat window and muxes the track.

No new node -> no ComfyUI restart needed.

Run (default 8 images, 30s window):
  & "G:\comfyui build\venv\Scripts\python.exe" tools\make_audio_image_chain_workflow.py
Scale up (N images, duration seconds):
  & "G:\comfyui build\venv\Scripts\python.exe" tools\make_audio_image_chain_workflow.py 12 60
"""
import io
import json
import os
import sys

from make_longform_workflow import B, conv, UNET, TURBO, CLIPN

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = r"G:\comfyui build\ComfyUI\user\default\workflows\Syntax_H3_AudioImageChain.json"
RUN_ID = "imgchain"

# Per shot, Claude looks at the two images and writes the seam prompt (its system
# prompt is the pack's H3 prompt guide). Instruction steers it to the both-in-scene
# transition goal and to reference the images as <Picture 1>/<Picture 2>.
CLAUDE_INSTRUCTION = (
    "You are given TWO images batched together: the FIRST is <Picture 1>, the "
    "SECOND is <Picture 2>. Write ONE MiniMax H3 video prompt for a single shot "
    "that transitions from <Picture 1> to <Picture 2> while keeping BOTH visible "
    "in the same frame, the focus shifting from the first to the second across the "
    "shot. Reference them as <Picture 1> and <Picture 2>. Output ONLY the prompt.")

# Fallback if a seam's prompt link is removed (normally Claude drives it).
SCENE_PROMPT = (
    "A cinematic scene containing BOTH <Picture 1> and <Picture 2> together in the "
    "same frame; it opens on <Picture 1> and the focus gradually shifts to reveal "
    "<Picture 2>, both visible throughout. Soft natural light, gentle motion.")

# ContextToVideo widget order: prompt, width, height, length, inject_at,
# context_size, max_context_frames, anchor_mode, pin_context  (length is wired
# from the beat window, so its widget value is a placeholder)
SEAM_W = [SCENE_PROMPT, 864, 480, 45, "", "max", 22, "head", False]


def main(n_images=8, max_duration_s=30.0):
    n_images = max(2, n_images)
    n_shots = n_images - 1
    # SyntaxShotList divides the beat grid into shots of `bars_per_shot` bars, so
    # the shot COUNT is song-dependent (bars = tempo x duration). Estimate bars
    # from a 120 BPM / 4-4 assumption (bars ~= 0.5 * seconds) and pick
    # bars_per_shot so the count lands near n_shots. Tempo varies -> the Shot List
    # report shows the real count; tune bars_per_shot if it doesn't match.
    est_bars = max(1, round(max_duration_s * 0.5))
    bars_per_shot = max(1, round(est_bars / n_shots))
    # Claude's system prompt = the pack's H3 prompt guide (same file the long-form
    # builder uses). ShotList needs one non-empty line per shot; the seam prompt
    # comes from Claude, so these are just placeholders that define the shots.
    guide = io.open(os.path.join(PACK, "docs", "h3_prompt_guide_system.md"),
                    encoding="utf-8-sig").read().strip()
    script = "\n".join(f"transition {k + 1}" for k in range(n_shots))
    b = B()

    # ---- shared models -----------------------------------------------------
    unet = b.add("UNETLoader", (-2450, -650), (360, 82), [UNET, "default"],
                 outs=[("MODEL", "MODEL")])
    lora = b.add("LoraLoaderModelOnly", (-2450, -520), (360, 82), [TURBO, 1.0],
                 ins=[("model", "MODEL")], outs=[("MODEL", "MODEL")], title="Turbo LoRA (4-step)")
    prev = b.add("ModelPreviewOverrideKJ", (-2450, -390), (360, 150),
                 [1024, 80, True, 1, 12, "none"],
                 ins=[("model", "MODEL")], outs=[("MODEL", "MODEL")], title="Live preview")
    clip = b.add("CLIPLoader", (-2450, -200), (360, 106), [CLIPN, "minimax", "default"],
                 outs=[("CLIP", "CLIP")])
    vvae = b.add("VAELoader", (-2450, -60), (360, 58),
                 ["minimax_h3_video_vae_fp16.safetensors"], outs=[("VAE", "VAE")])
    avae = b.add("VAELoader", (-2450, 20), (360, 58),
                 ["minimax_h3_audio_vae_fp32.safetensors"], outs=[("VAE", "VAE")],
                 title="VAE Loader (AUDIO)")
    ksel = b.add("KSamplerSelect", (-2450, 120), (360, 58), ["euler"],
                 outs=[("SAMPLER", "SAMPLER")])
    sched = b.add("BasicScheduler", (-2450, 220), (360, 106), ["beta", 8, 1.0],
                  ins=[("model", "MODEL")], outs=[("SIGMAS", "SIGMAS")],
                  title="turbo schedule (8 steps)")
    b.link(unet, 0, lora, "model", "MODEL")
    b.link(lora, 0, prev, "model", "MODEL")
    b.link(prev, 0, sched, "model", "MODEL")

    # ---- song / beat grid / shot list (the audio-reactive "math") ----------
    song = b.add("LoadAudio", (-2000, -650), (340, 100), ["track.mp3"],
                 outs=[("audio", "AUDIO")], title="Load the track")
    beat = b.add("SyntaxBeatAnalyzer", (-2000, -490), (340, 150),
                 [4, 0.0, 0.0, float(max_duration_s)],
                 ins=[("audio", "AUDIO")],
                 outs=[("timeline", "SYNTAX_TIMELINE"), ("report", "STRING")],
                 title=f"Beat grid ({int(max_duration_s)}s window)")
    # target_shots = n_shots: EXACTLY one beat-aligned shot per image pair,
    # tempo-independent (no bars_per_shot guessing, no count mismatch).
    shotlist = b.add("SyntaxShotList", (-2000, -290), (340, 330),
                     [script, bars_per_shot, 24, "", "", n_shots],
                     ins=[("timeline", "SYNTAX_TIMELINE")],
                     outs=[("shotlist", "SYNTAX_SHOTLIST"), ("report", "STRING")],
                     title=f"exactly {n_shots} shots (target_shots) - tempo-independent")
    b.link(song, 0, beat, "audio", "AUDIO")
    b.link(beat, 0, shotlist, "timeline", "SYNTAX_TIMELINE")

    # ---- the N image slots (mash any image into these) ---------------------
    imgs = []
    for i in range(n_images):
        node = b.add("LoadImage", (-1600, -650 + i * 150), (280, 130), ["example.png", "image"],
                     outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")], title=f"image[{i}]")
        imgs.append(node)

    # ---- one beat-timed scene-transition shot per consecutive pair ---------
    shots = []
    for k in range(n_shots):
        x = -1250 + k * 620
        gs = b.add("SyntaxGetShot", (x, -650), (320, 220), [k, "fixed", RUN_ID],
                   ins=[("shotlist", "SYNTAX_SHOTLIST"), ("audio", "AUDIO")],
                   outs=[("prompt", "STRING"), ("gen_frames", "INT"), ("exact_frames", "INT"),
                         ("start_time", "FLOAT"), ("shot_count", "INT"), ("shot_audio", "AUDIO"),
                         ("index", "INT"), ("run_id", "STRING"), ("refs", "STRING")],
                   title=f"shot {k}: beat window")
        b.link(shotlist, 0, gs, "shotlist", "SYNTAX_SHOTLIST")
        b.link(song, 0, gs, "audio", "AUDIO")

        refs = b.add("ImageBatch", (x, -400), (220, 60), [],
                     ins=[("image1", "IMAGE"), ("image2", "IMAGE")], outs=[("IMAGE", "IMAGE")],
                     title=f"refs [{k}]+[{k + 1}]")
        b.link(imgs[k], 0, refs, "image1", "IMAGE")
        b.link(imgs[k + 1], 0, refs, "image2", "IMAGE")

        # Claude reads the two images and writes this shot's prompt
        cl = b.add("SyntaxClaudePrivate", (x + 340, -650), (320, 300),
                   [CLAUDE_INSTRUCTION, "Login default", "high", guide, 1000 + k, "fixed"],
                   ins=[("image", "IMAGE")], outs=[("text", "STRING")],
                   title=f"shot {k}: Claude writes the prompt")
        b.link(refs, 0, cl, "image", "IMAGE")

        seam = b.add("SyntaxMiniMaxH3ContextToVideo", (x, -310), (340, 400), list(SEAM_W),
                     ins=[("clip", "CLIP"), ("vae", "VAE"), ("audio_vae", "VAE"),
                          ("first_frame", "IMAGE"), ("last_frame", "IMAGE"),
                          ("ref_images", "IMAGE"), conv("prompt", "STRING"),
                          conv("length", "INT")],
                     outs=[("positive", "CONDITIONING"), ("latent", "LATENT"),
                           ("trim_frames", "INT")],
                     title=f"shot {k}: img[{k}] -> img[{k + 1}]")
        b.link(clip, 0, seam, "clip", "CLIP")
        b.link(vvae, 0, seam, "vae", "VAE")
        b.link(avae, 0, seam, "audio_vae", "VAE")
        b.link(imgs[k], 0, seam, "first_frame", "IMAGE")
        b.link(imgs[k + 1], 0, seam, "last_frame", "IMAGE")
        b.link(refs, 0, seam, "ref_images", "IMAGE")
        b.link(cl, 0, seam, "prompt", "STRING")       # Claude-written prompt
        b.link(gs, 1, seam, "length", "INT")          # beat window drives frame count

        noise = b.add("RandomNoise", (x, 130), (300, 82), [4210 + k, "fixed"],
                      outs=[("NOISE", "NOISE")])
        guide = b.add("BasicGuider", (x, 230), (300, 60),
                      ins=[("model", "MODEL"), ("conditioning", "CONDITIONING")],
                      outs=[("GUIDER", "GUIDER")])
        samp = b.add("SamplerCustomAdvanced", (x, 330), (300, 120),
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

        dec = b.add("VAEDecode", (x, 480), (240, 60),
                    ins=[("samples", "LATENT"), ("vae", "VAE")], outs=[("IMAGE", "IMAGE")])
        b.link(samp, 0, dec, "samples", "LATENT")
        b.link(vvae, 0, dec, "vae", "VAE")

        save = b.add("SyntaxSaveShot", (x, 560), (280, 190), [k, RUN_ID, 0, 0],
                     ins=[("images", "IMAGE"), ("latent", "LATENT"), conv("index", "INT"),
                          conv("run_id", "STRING"), conv("trim_head", "INT"),
                          conv("exact_frames", "INT")],
                     outs=[("images", "IMAGE"), ("info", "STRING")],
                     title=f"shot {k}: cache (beat-cut frames)")
        b.link(dec, 0, save, "images", "IMAGE")
        b.link(samp, 0, save, "latent", "LATENT")
        b.link(gs, 6, save, "index", "INT")
        b.link(gs, 7, save, "run_id", "STRING")
        b.link(seam, 2, save, "trim_head", "INT")     # trim any pinned context (0 here)
        b.link(gs, 2, save, "exact_frames", "INT")    # cut to the beat window
        shots.append({"gs": gs, "save": save})

    # ---- FINAL CUT: assemble every cached shot to the beat + the track -----
    fx = -1250 + n_shots * 620
    asm = b.add("SyntaxAssembleTimeline", (fx, -650), (320, 160), [RUN_ID, True],
                ins=[("shotlist", "SYNTAX_SHOTLIST"), ("audio", "AUDIO"),
                     ("wait_for", "IMAGE"), conv("run_id", "STRING")],
                outs=[("images", "IMAGE"), ("audio", "AUDIO"), ("report", "STRING")],
                title="FINAL CUT - assemble to the beat")
    b.link(shotlist, 0, asm, "shotlist", "SYNTAX_SHOTLIST")
    b.link(song, 0, asm, "audio", "AUDIO")
    b.link(shots[0]["gs"], 7, asm, "run_id", "STRING")
    b.link(shots[-1]["save"], 0, asm, "wait_for", "IMAGE")   # waits for the LAST shot
    fv = b.add("CreateVideo", (fx, -440), (260, 120), [24.0, 8],
               ins=[("images", "IMAGE"), ("audio", "AUDIO")], outs=[("VIDEO", "VIDEO")])
    fs = b.add("SaveVideo", (fx, -260), (280, 140), ["syntax_chain/audio_image_chain", "mp4", "h264"],
               ins=[("video", "VIDEO")], outs=[], title="Save the beat-synced video")
    b.link(asm, 0, fv, "images", "IMAGE")
    b.link(asm, 1, fv, "audio", "AUDIO")
    b.link(fv, 0, fs, "video", "VIDEO")

    note = (f"AUDIO IMAGE CHAIN - {n_images} images, ~{n_shots} beat-timed shots, "
            f"{int(max_duration_s)}s window (bars_per_shot={bars_per_shot}).\n"
            "- Load a song into 'Load the track'; Beat Analyzer + Shot List split it "
            "into beat-aligned windows; each image transition fills one window.\n"
            "- Mash any image into each image[i] slot; consecutive pairs become a "
            "both-in-scene transition (both as <Picture 1>/<Picture 2>).\n"
            "- Per shot, Claude reads the two images and writes the prompt (system "
            "prompt = the H3 guide). To hand-write a shot instead, disconnect its "
            "Claude 'text' link and type into that seam's prompt box. Claude adds "
            "~1-3 min/shot.\n"
            "- Each shot's LENGTH is wired from its beat window (gen_frames); shots are "
            "cut to their exact beat (exact_frames) and assembled with the track.\n"
            "- SHOT COUNT is locked: Shot List 'target_shots' = image pairs, so it "
            "always makes exactly that many beat-aligned shots covering the track, "
            "any tempo (set target_shots=0 to fall back to bars_per_shot).\n"
            "- Scale: make_audio_image_chain_workflow.py 12 60  (12 images, 60s).")
    b.add("MarkdownNote", (-1600, -700 + n_images * 150), (560, 220), [note], title="How to use")

    wf = b.dump()
    nodes = {n["id"]: n for n in wf["nodes"]}
    for lid, o, oslot, t, tslot, _ in wf["links"]:
        assert nodes[t]["inputs"][tslot]["link"] == lid
        assert lid in nodes[o]["outputs"][oslot]["links"]
    json.dump(wf, open(DST, "w", encoding="utf-8"), indent=1)
    print(f"wrote {DST}  ({n_images} images, {n_shots} shots, {int(max_duration_s)}s)  "
          f"nodes={len(wf['nodes'])} links={len(wf['links'])}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    dur = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    main(n, dur)
