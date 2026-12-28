"""Tracking HUD: films footage on a virtual LED screen while a tracker locks onto typed text or
lyrics. Port of ff-tracking by Mustafa Saraç (MIT), see tracking_hud/LICENSE-ff-tracking."""
import hashlib
import os

import numpy as np
import torch
from PIL import Image

import comfy.model_management
import comfy.utils
import folder_paths

try:
    from .tracking_hud.hud import plan_shot, camera, draw_screen, compose_screen, draw_overlay, layout
    from .tracking_hud.lens import render as lens_render, PALETTES
    from .tracking_hud.script import (text_shots, blank_shots, align_lyrics, lyric_shots, segments_to_lines,
                                      transcript_text, transcribe)
except ImportError:  # direct import in unit tests
    from tracking_hud.hud import plan_shot, camera, draw_screen, compose_screen, draw_overlay, layout
    from tracking_hud.lens import render as lens_render, PALETTES
    from tracking_hud.script import (text_shots, blank_shots, align_lyrics, lyric_shots, segments_to_lines,
                                     transcript_text, transcribe)

_whisper_memo = {"key": None, "segments": None}


def _transcribe(audio, model_name, prompt, device):
    """Whisper segments for this audio; the last result is kept so look tweaks don't re-transcribe."""
    wave = audio["waveform"]
    key = (hashlib.sha1(wave.cpu().numpy().tobytes()).hexdigest(), audio["sample_rate"], model_name, prompt)
    if _whisper_memo["key"] != key:
        _whisper_memo["segments"] = transcribe(wave, audio["sample_rate"], model_name,
                                               os.path.join(folder_paths.models_dir, "whisper"), device, prompt)
        _whisper_memo["key"] = key
    return _whisper_memo["segments"]


class SyntaxTrackingHUD:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.001}),
                "color_mode": (["video color", "palette"], {"tooltip": "Keep the footage's colours, or remap brightness through a screen palette"}),
                "palette": (["auto"] + list(PALETTES), {"tooltip": "Palette mode only. auto cycles the original looks per shot"}),
                "text": ("STRING", {"multiline": True, "default": "",
                                    "tooltip": "One line per shot. With audio connected: your exact lyrics, timed to the audio"}),
                "shot_seconds": ("FLOAT", {"default": 0.6, "min": 0.1, "max": 30.0, "step": 0.05,
                                           "tooltip": "Shot length for text without audio. With audio: how long a line holds after its last word"}),
                "audio_offset_s": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.01,
                                             "tooltip": "Where the first frame sits in the audio"}),
                "whisper_model": (["tiny", "base", "small", "medium", "large-v3"], {"default": "small",
                                  "tooltip": "Lyric mode only. Downloaded to models/whisper on first use"}),
                "camera_intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                               "tooltip": "Scales tilt, zoom, pan and sway. 0 = flat, straight on"}),
                "screen_dim": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05,
                                         "tooltip": "Brightness of the footage behind the text"}),
                "text_size": ("FLOAT", {"default": 1.0, "min": 0.3, "max": 2.0, "step": 0.05}),
                "led_grid": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "bloom": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "focus_blur": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05}),
                "lock_fx": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                      "tooltip": "Red, tear and colour fringing when a word locks"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Lyric mode: words type on screen as they are sung or spoken"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "transcript")
    FUNCTION = "render"
    CATEGORY = "SyntaxNodes/Processing"

    def render(self, images, fps, color_mode, palette, text, shot_seconds, audio_offset_s, whisper_model,
               camera_intensity, screen_dim, text_size, led_grid, bloom, focus_blur, lock_fx, seed, audio=None):
        device = comfy.model_management.get_torch_device()
        N, H, W = images.shape[:3]
        duration = N / fps
        lines = [l for l in text.splitlines() if l.strip()]

        if audio is not None:
            segments = _transcribe(audio, whisper_model, " ".join(lines), "cuda" if device.type == "cuda" else "cpu")
            segments = [{"words": [dict(w, start=w["start"] - audio_offset_s, end=w["end"] - audio_offset_s)
                                   for w in s["words"]]} for s in segments]
            timed = align_lyrics(lines, [w for s in segments for w in s["words"]]) if lines else segments_to_lines(segments)
            shots = lyric_shots(timed, shot_seconds, duration)
            lines = [l["text"] for l in timed]
        elif lines:
            shots = text_shots(lines, shot_seconds, duration)
        else:
            shots = blank_shots(shot_seconds, duration)

        # Frame -> (plan, frame inside the shot). Shots shorter than a frame are skipped.
        frame_plan = []
        for k, shot in enumerate(shots):
            first, last = round(shot["start"] * fps), min(round(shot["end"] * fps), N)
            if last > first:
                plan = plan_shot(k, shot, first, last - first, fps, seed=seed, text_size=text_size,
                                 camera_intensity=camera_intensity, log_lines=lines)
                frame_plan += [(plan, f) for f in range(last - first)]
        if N == 1:
            plan = frame_plan[0][0]
            frame_plan = [(plan, min(plan.type_end, plan.frames - 1))]

        mix = 1.0 if color_mode == "palette" else 0.0
        S, ox, oy, view_h = layout(W, H)
        to_src = lambda q: (ox + q[0] * S, oy + q[1] * S)
        pbar = comfy.utils.ProgressBar(N)
        out = []
        for i in range(N):
            comfy.model_management.throw_exception_if_processing_interrupted()
            plan, f = frame_plan[i]
            cam = camera(plan, f)
            pal = plan.palette if palette == "auto" else palette
            screen, mark = compose_screen(images[i], draw_screen(plan, f, i, W, H), screen_dim, device)
            frame = lens_render(screen, mark, (H, W), device, aim=to_src(cam["aim"]), focus=to_src(cam["focus"]),
                                zoom=cam["zoom"] * H / (S * view_h), rot=cam["rot"], blur=cam["blur"] * focus_blur, palette=pal,
                                palette_mix=mix, led=led_grid, bloom=bloom, bloom_threshold=0.5 * (1 - mix),
                                lock=lock_fx if cam["lock"] else 0.0, lock_red=lock_fx, cut=cam["cut"],
                                seed=seed * 100003 + i, time=i / fps)
            ink = (20, 20, 20) if mix and pal == "paper" else (255, 255, 255)
            hud = draw_overlay(Image.new("RGBA", (W, H), (0, 0, 0, 0)), plan, f, cam, ink)
            hud = torch.from_numpy(np.asarray(hud, dtype=np.float32) / 255).to(device)
            frame = frame * (1 - hud[..., 3:]) + hud[..., :3] * hud[..., 3:]
            out.append(frame.cpu())
            pbar.update(1)
        return (torch.stack(out), transcript_text(shots))
