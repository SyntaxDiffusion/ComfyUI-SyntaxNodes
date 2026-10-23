"""Tracking HUD tests (script timing, shot planning, lens). CPU only, no whisper model needed.
Run: & "G:\comfyui build\venv\Scripts\python.exe" tests\test_tracking_hud.py
"""
import os
import sys

_PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PACK)
sys.path.insert(0, r"G:\comfyui build\ComfyUI")

from tracking_hud.script import (text_shots, blank_shots, align_lyrics, lyric_shots,
                                 segments_to_lines, transcript_text)


def approx(a, b, eps=1e-6):
    return abs(a - b) < eps


def test_text_shots_loop_and_cover():
    shots = text_shots(["one", "", "two words", "three"], 0.5, 2.2)
    assert [s["text"] for s in shots] == ["one", "two words", "three", "one", "two words"]
    assert all(s["kind"] == "typing" and s["char_times"] is None for s in shots)
    assert approx(shots[0]["start"], 0.0) and approx(shots[1]["start"], 0.5)
    assert approx(shots[-1]["end"], 2.2)
    for a, b in zip(shots, shots[1:]):
        assert approx(a["end"], b["start"])


def test_blank_shots():
    shots = blank_shots(0.6, 1.5)
    assert [s["kind"] for s in shots] == ["blank"] * 3
    assert approx(shots[-1]["end"], 1.5)


def _words(*items):
    return [{"text": t, "start": s, "end": e} for t, s, e in items]


def test_align_exact():
    words = _words(("Hello", 1.0, 1.4), ("dark", 1.5, 1.9), ("world.", 2.0, 2.6))
    lines = align_lyrics(["Hello, dark world!"], words)
    assert lines[0]["text"] == "Hello, dark world!"
    assert lines[0]["times"] == [(1.0, 1.4), (1.5, 1.9), (2.0, 2.6)]


def test_align_misheard_and_dropped():
    # whisper hears "cold" instead of "bold" and misses "the" entirely
    words = _words(("we", 0.0, 0.2), ("are", 0.3, 0.5), ("cold", 0.6, 1.0), ("night", 1.4, 1.8))
    lines = align_lyrics(["we are bold", "the night"], words)
    t = lines[0]["times"]
    assert t[0] == (0.0, 0.2) and t[1] == (0.3, 0.5)
    # "bold" sits between "are" (ends 0.5) and "night" (starts 1.4), "the" after it
    bold, the = t[2], lines[1]["times"][0]
    assert 0.5 <= bold[0] < bold[1] <= the[0] < the[1] <= 1.4
    assert lines[1]["times"][1] == (1.4, 1.8)


def test_align_no_matches_spreads_evenly():
    words = _words(("xx", 1.0, 1.5), ("yy", 2.0, 3.0))
    lines = align_lyrics(["a b", "c d"], words)
    flat = [w for l in lines for w in l["times"]]
    assert approx(flat[0][0], 1.0) and approx(flat[-1][1], 3.0)
    assert all(a[1] <= b[0] + 1e-9 for a, b in zip(flat, flat[1:]))


def test_lyric_shots_gaps_and_char_times():
    lines = [{"text": "hi there", "times": [(1.0, 1.2), (1.4, 1.8)]},
             {"text": "yo", "times": [(2.0, 2.4)]},
             {"text": "late", "times": [(4.0, 4.5)]}]
    shots = lyric_shots(lines, 0.6, 6.0)
    kinds = [(s["kind"], s["text"]) for s in shots]
    # leading silence (1.0 s > 0.6) is a cursor shot, 2.4->4.0 gap is a cursor shot, tail too
    assert kinds == [("cursor", ""), ("typing", "hi there"), ("typing", "yo"),
                     ("cursor", ""), ("typing", "late"), ("cursor", "")]
    hi = shots[1]
    assert approx(hi["start"], 1.0) and approx(hi["end"], 2.0)
    ct = hi["char_times"]
    assert len(ct) == len("hi there")
    assert approx(ct[0], 1.0) and approx(ct[1], 1.1)
    assert approx(ct[2], 1.4)  # the space appears with the next word
    assert approx(ct[3], 1.4)
    assert approx(shots[2]["end"], 2.4 + 0.6)  # holds a beat after the last word
    for a, b in zip(shots, shots[1:]):
        assert approx(a["end"], b["start"])
    assert approx(shots[-1]["end"], 6.0)


def test_lyric_shots_short_gap_extends_previous():
    lines = [{"text": "a", "times": [(0.0, 0.3)]}, {"text": "b", "times": [(0.5, 0.8)]}]
    shots = lyric_shots(lines, 0.6, 0.9)
    assert [s["text"] for s in shots] == ["a", "b"]
    assert approx(shots[0]["end"], 0.5) and approx(shots[1]["end"], 0.9)


def test_lyric_shots_offset_drops_past_lines():
    lines = [{"text": "gone", "times": [(-2.0, -1.5)]}, {"text": "here", "times": [(0.0, 0.4)]}]
    shots = lyric_shots(lines, 0.6, 1.0)
    assert [s["text"] for s in shots] == ["here"]


def test_segments_to_lines():
    segs = [{"words": _words((" Hello", 0.0, 0.4), (" world", 0.5, 0.9))}, {"words": []}]
    lines = segments_to_lines(segs)
    assert lines == [{"text": "Hello world", "times": [(0.0, 0.4), (0.5, 0.9)]}]


def test_transcript_text():
    shots = [{"kind": "cursor", "text": "", "start": 0.0, "end": 1.0, "char_times": None},
             {"kind": "typing", "text": "hey", "start": 1.0, "end": 2.25, "char_times": None}]
    assert transcript_text(shots) == "[0.00-1.00] (cursor)\n[1.00-2.25] hey"


def _lens(screen, mark=None, **kw):
    import torch
    from tracking_hud.lens import render
    H, W = screen.shape[:2]
    mark = torch.zeros(H, W) if mark is None else mark
    args = dict(aim=(W / 2, H / 2), focus=(W / 2, H / 2), zoom=1.5, rot=(0.2, -0.3, 0.05), blur=1.0,
                palette="thermal", palette_mix=0.0, led=1.0, bloom=1.0, bloom_threshold=0.5,
                lock=0.0, lock_red=1.0, cut=0.0, seed=3, time=0.0)
    args.update(kw)
    return render(screen, mark, (H, W), "cpu", **args)


def test_lens_shapes():
    import torch
    for h, w in ((61, 97), (97, 61)):
        for mix in (0.0, 1.0):
            out = _lens(torch.rand(h, w, 3), palette_mix=mix, lock=1.0, cut=1.0)
            assert out.shape == (h, w, 3) and out.dtype == torch.float32
            assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_lens_video_color_keeps_grey_neutral():
    import torch
    out = _lens(torch.full((64, 64, 3), 0.5), led=0.0, bloom=0.0, rot=(0.0, 0.0, 0.0), zoom=1.0)
    c = out[32, 32]
    assert abs(float(c[0] - c[1])) < 0.02 and abs(float(c[1] - c[2])) < 0.02


def test_lens_mark_stays_red_in_palette():
    import torch
    out = _lens(torch.full((64, 64, 3), 0.5), torch.ones(64, 64), palette="phosphor", palette_mix=1.0,
                led=0.0, bloom=0.0, rot=(0.0, 0.0, 0.0), zoom=1.0)
    c = out[32, 32]
    assert float(c[0]) > float(c[1]) + 0.3


def _plan(shot, first=0, frames=15, fps=30.0, **kw):
    from tracking_hud.hud import plan_shot
    args = dict(seed=0, text_size=1.0, camera_intensity=1.0, log_lines=[])
    args.update(kw)
    return plan_shot(2, shot, first, frames, fps, **args)


def test_plan_text_typing_and_lock():
    from tracking_hud.hud import track
    p = _plan({"kind": "typing", "text": "reading 14 files", "start": 0, "end": 0.5, "char_times": None})
    assert p.vis == sorted(p.vis) and p.vis[0] >= 1
    assert p.vis[p.type_end] == len("reading 14 files")
    locks = [f for f in range(p.frames) if track(p, f)["lock"]]
    assert locks == [p.lock_at, p.lock_at + 1]
    tr = track(p, p.lock_at)
    assert tr["boxes"][-1]["locked"] and tr["focus"] == (tr["boxes"][-1]["x"] + tr["boxes"][-1]["w"] / 2,
                                                          tr["boxes"][-1]["y"] + tr["boxes"][-1]["h"] / 2)


def test_plan_lyric_follows_char_times():
    text = "hi yo"
    shot = {"kind": "typing", "text": text, "start": 1.0, "end": 2.0,
            "char_times": [1.0, 1.1, 1.5, 1.5, 1.7]}
    p = _plan(shot, first=10, frames=10, fps=10.0)
    assert p.vis[:8] == [1, 2, 2, 2, 2, 4, 4, 5]
    assert p.type_end == 7 and p.lock_at == 8


def test_plan_long_line_shrinks():
    p = _plan({"kind": "typing", "text": "x" * 50, "start": 0, "end": 1, "char_times": None})
    assert 48 <= p.size and p.hero[0] >= 100 and p.hero[0] + 50 * p.size * 0.6 <= 1820 + 1e-6
    p = _plan({"kind": "typing", "text": "x" * 200, "start": 0, "end": 1, "char_times": None})
    assert p.size == 48


def test_blank_has_no_boxes_and_project_centres_aim():
    from tracking_hud.hud import track, camera, project
    p = _plan({"kind": "blank", "text": "", "start": 0, "end": 0.5, "char_times": None})
    assert track(p, 3)["boxes"] == []
    cam = camera(p, 3)
    x, y = project(cam, cam["aim"], 640, 360)
    assert abs(x - 320) < 1e-3 and abs(y - 180) < 1e-3


def test_layout_fits_portrait():
    from tracking_hud.hud import layout, camera, project
    S, ox, oy, view_h = layout(1080, 1920)
    assert abs(S - 0.5625) < 1e-9 and ox == 0 and abs(oy - (1920 - 1080 * S) / 2) < 1e-9
    assert abs(view_h - 1920 * 1920 / 1080) < 1e-6
    p = _plan({"kind": "typing", "text": "portrait", "start": 0, "end": 0.5, "char_times": None})
    cam = camera(p, 5)
    x, y = project(cam, cam["aim"], 1080, 1920)
    assert abs(x - 540) < 1e-3 and abs(y - 960) < 1e-3
    assert layout(1920, 1080) == (1.0, 0.0, 0.0, 1080.0)


def test_draw_layers_and_overlay():
    import torch
    from PIL import Image
    from tracking_hud.hud import track, camera, draw_screen, compose_screen, draw_overlay
    p = _plan({"kind": "typing", "text": "lock on", "start": 0, "end": 0.5, "char_times": None})
    layers = draw_screen(p, p.lock_at, p.lock_at, 160, 90)
    screen, mark = compose_screen(torch.rand(90, 160, 3), layers, 0.6, "cpu")
    assert screen.shape == (90, 160, 3) and mark.shape == (90, 160) and float(mark.max()) > 0
    img = draw_overlay(Image.new("RGB", (160, 90)), p, p.lock_at, camera(p, p.lock_at), (255, 255, 255))
    assert img.size == (160, 90)
    blank = _plan({"kind": "blank", "text": "", "start": 0, "end": 0.5, "char_times": None})
    assert draw_screen(blank, 0, 0, 160, 90) is None


def _node_args(**kw):
    args = dict(fps=24.0, color_mode="video color", palette="auto", text="", shot_seconds=0.1,
                audio_offset_s=0.0, whisper_model="tiny", camera_intensity=1.0, screen_dim=0.6, text_size=1.0,
                led_grid=1.0, bloom=1.0, focus_blur=1.0, lock_fx=1.0, seed=0)
    args.update(kw)
    return args


def test_node_text_and_blank_modes():
    import torch
    from tracking_hud_node import SyntaxTrackingHUD
    images = torch.rand(6, 36, 64, 3)
    node = SyntaxTrackingHUD()
    out, transcript = node.render(images, **_node_args(text="hello\nworld", color_mode="palette"))
    assert out.shape == images.shape and out.dtype == torch.float32 and out.device.type == "cpu"
    assert transcript.splitlines()[0].endswith("hello") and "world" in transcript
    out, transcript = node.render(images, **_node_args())
    assert out.shape == images.shape and "(blank)" in transcript


def test_node_single_image():
    import torch
    from tracking_hud_node import SyntaxTrackingHUD
    out, _ = SyntaxTrackingHUD().render(torch.rand(1, 48, 48, 3), **_node_args(text="still"))
    assert out.shape == (1, 48, 48, 3)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("test_tracking_hud: ALL PASS")
