"""Shot planning, tracker, camera and drawing for the Tracking HUD.

Port of ff-tracking's `hud`, `flat` and the lens pass's camera tracker (MIT, Mustafa Saraç),
generalized from a fixed 12-scene film to timed shots of any text and length. Layout lives in
hud space, 1920x1080; the screen is drawn at the footage's size, scaled by H/1080 and centered.
"""
import math
import os
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HW, HH = 1920.0, 1080.0
FOCAL = 1.7
MONO_ADV = 0.6
LOG_SIZE, LOG_LINE, LOG_X = 26.0, 46.0, 150.0
SCREEN_X0, SCREEN_X1 = 100.0, 1820.0
MIN_SIZE = 48.0
TYPED_AT_CUT = 0.35
CHAIN = 5
LOCK_FRAMES = 2
CENTER = (HW / 2, HH / 2)
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")

# The original ten typing shots: camera (tilt_x, tilt_y, roll, zoom from, zoom to, pan x, pan y,
# blur, shake), hero line start, font size, palette.
SETUPS = [
    ((0.18, 0.62, -0.05, 3.3, 3.7, 10, 0, 1.1, 0), (720, 560), 120, "paper"),
    ((0.38, -0.22, 0.04, 2.5, 2.8, 50, 0, 1.2, 0), (560, 540), 104, "thermal"),
    ((0.12, -0.55, 0.06, 2.1, 2.3, 60, -10, 1.0, 0), (330, 600), 84, "mono"),
    ((-0.12, 0.5, -0.03, 2.7, 2.7, 0, 0, 1.7, 0), (420, 480), 92, "mono"),
    ((0.78, 0.1, -0.12, 1.9, 2.2, 30, 0, 1.2, 0), (230, 560), 64, "phosphor"),
    ((0.26, -0.36, 0.0, 1.6, 3.1, 0, 0, 1.0, 0), (250, 540), 72, "thermal"),
    ((0.2, 0.32, 0.05, 2.3, 2.3, -170, 0, 1.1, 0), (230, 520), 76, "mono"),
    ((0.32, -0.26, -0.02, 3.1, 2.1, 0, 0, 1.3, 0), (560, 560), 112, "amber"),
    ((0.15, -0.16, 0.0, 2.05, 2.1, 0, 0, 0.8, 4.0), (300, 520), 74, "navy"),
    ((0.22, 0.62, -0.08, 2.5, 2.7, 20, 0, 1.2, 0), (500, 560), 100, "phosphor"),
]

AGENT_LOG = [
    "› plan  1/4  map the request to scenes", "  read  src/lib.rs              412 lines",
    "  read  src/render.rs           188 lines", "  grep  \"render_frame\"         9 matches",
    "› think  boxes must follow real glyphs", "  tool  measure_text(\"JetBrains Mono\")",
    "  ok    advance 0.6 em", "  read  shaders/lens.sksl        96 lines",
    "› plan  2/4  camera, focus, palette", "  tool  render_frame(42)        12 ms",
    "  warn  focus drifted 3 px, correcting", "  ok    lock  x: 1180 y: 512",
]

M32 = 0xFFFFFFFF


def rnd(a, b):
    """Deterministic noise in 0..1, the original's integer hash."""
    h = ((a * 0x9E3779B1) & M32) ^ ((b * 0x85EBCA77) & M32) ^ 0x27D4EB2F
    h ^= h >> 15
    h = (h * 0x2C1B3C6D) & M32
    h ^= h >> 12
    h = (h * 0x297A2D39) & M32
    h ^= h >> 15
    return h / M32


class ShotPlan:
    """Everything about one shot that does not change per frame."""

    def __init__(self, index, key, kind, text, hero, size, cam, palette, frames, vis, type_end, lock_at, log_rows):
        self.index, self.key, self.kind, self.text = index, key, kind, text
        self.hero, self.size, self.cam, self.palette = hero, size, cam, palette
        self.frames, self.vis, self.type_end, self.lock_at = frames, vis, type_end, lock_at
        self.log_rows = log_rows

    def cell(self, i):
        """Cell of character i of the hero line: x, y (top), w, h."""
        adv = self.size * MONO_ADV
        return (self.hero[0] + i * adv, self.hero[1] - self.size * 0.78, adv, self.size * 0.98)


def plan_shot(index, shot, first_frame, frames, fps, *, seed, text_size, camera_intensity, log_lines):
    cam_t, hero, size, palette = SETUPS[index % len(SETUPS)]
    ci = camera_intensity
    tx, ty, roll, z0, z1, pan_x, pan_y, blur, shake = cam_t
    cam = dict(tilt_x=tx * ci, tilt_y=ty * ci, roll=roll * ci, zoom=(1 + (z0 - 1) * ci, 1 + (z1 - 1) * ci),
               pan=(pan_x * ci, pan_y * ci), blur=blur, shake=shake * ci, sway=ci)
    kind = shot["kind"]
    text = "›" if kind == "cursor" else shot["text"]
    n = len(text)

    size = size * text_size
    hero_x = float(hero[0])
    if n and hero_x + n * size * MONO_ADV > SCREEN_X1:
        size = max(MIN_SIZE, min(size, (SCREEN_X1 - SCREEN_X0) / (n * MONO_ADV)))
        hero_x = max(SCREEN_X0, min(hero_x, SCREEN_X1 - n * size * MONO_ADV))

    if kind != "typing":
        vis = [n] * frames
        type_end = 0
    elif shot["char_times"] is None:
        type_end = max(1, round(frames * 8 / 15))
        vis = [min(n, math.ceil(n * (TYPED_AT_CUT + (1 - TYPED_AT_CUT) * min(f / type_end, 1.0))))
               for f in range(frames)]
    else:
        ct = shot["char_times"]
        vis = [sum(1 for t in ct if t <= (first_frame + f) / fps + 1e-6) for f in range(frames)]
        type_end = next((f for f in range(frames) if vis[f] == n), frames - 1)
    lock_at = min(type_end + 1, max(frames - LOCK_FRAMES, 0))

    key = index + seed * 7919
    hero_y = float(hero[1])
    lines = log_lines or AGENT_LOG
    rows = []
    for r in range(24):
        y = 70.0 + r * LOG_LINE
        if y > HH - 40:
            break
        if abs(y - hero_y) < size * 0.95 + 10 and y < hero_y + 30:
            continue
        if hero_y < y < hero_y + 40:
            continue
        rows.append((lines[(r + index * 2) % len(lines)], LOG_X, y))
    return ShotPlan(index, key, kind, text, (hero_x, hero_y), size, cam, palette, frames, vis, type_end, lock_at, rows)


def _icons(p):
    return [(LOG_X - 64.0, y - 24.0, 30.0) for r, (_, _, y) in enumerate(p.log_rows) if rnd(p.key + 50, r) > 0.62]


def _jitter(p, f, k, amp):
    a = p.key * 1000 + k * 37
    return ((rnd(a, f) - 0.5) * 2 * amp, (rnd(a + 1, f + 999) - 0.5) * 2 * amp)


def _box(x, y, w, h, pad, j, hatch, locked=False):
    return dict(x=x - pad + j[0], y=y - pad + j[1], w=w + 2 * pad, h=h + 2 * pad, hatch=hatch, locked=locked)


def _center(b):
    return (b["x"] + b["w"] / 2, b["y"] + b["h"] / 2)


def track(p, f):
    """Tracker boxes, off-frame tails and focus point for frame f of the shot."""
    lock = p.kind != "blank" and p.lock_at <= f < p.lock_at + LOCK_FRAMES
    if p.kind == "blank":
        return dict(boxes=[], tails=[], focus=CENTER, lock=False)
    boxes = []
    anchors = sorted(_icons(p), key=lambda a: abs(a[1] - p.hero[1]))[:2]
    for k, (x, y, sz) in enumerate(anchors):
        boxes.append(_box(x, y, sz, sz, 5.0, _jitter(p, f, 90 + k, 1.2), k == 0))
    if p.kind == "typing":
        n = p.vis[f]
        idx = [i for i in range(n) if not p.text[i].isspace()]
        for k, i in enumerate(idx[max(0, len(idx) - CHAIN):]):
            x, y, w, h = p.cell(i)
            span = 2.0 if rnd(p.key, i + 7) > 0.7 and i + 1 < n else 1.0
            pad = 2.0 + rnd(p.key + 3, i) * 8.0
            boxes.append(_box(x, y, w * span, h, pad, _jitter(p, f, k, 1.6), rnd(p.key + 9, i) > 0.35))
        if f >= p.lock_at and idx:
            start = n - 1
            while start > 0 and not p.text[start - 1].isspace():
                start -= 1
            x0, y, _, h = p.cell(start)
            x1, _, w1, _ = p.cell(n - 1)
            boxes[-1] = _box(x0, y, x1 + w1 - x0, h, 10.0, _jitter(p, f, 77, 0.8), True, lock)
    else:
        x, y, w, h = p.cell(0)
        boxes.append(_box(x, y, w, h, 6.0, _jitter(p, f, 1, 1.5), False))
        cx, cy, cw, ch = p.cell(2)
        boxes.append(_box(cx, cy, cw * 0.8, ch, 8.0, _jitter(p, f, 2, 1.5), True, lock))
    tails = []
    if boxes:
        for b, salt in ((boxes[0], 200), (boxes[-1], 201)):
            c = _center(b)
            a = rnd(p.key + salt, salt - 199) * math.tau
            tails.append((c, (c[0] + math.cos(a) * 2600, c[1] + math.sin(a) * 2600)))
    return dict(boxes=boxes, tails=tails, focus=_center(boxes[-1]) if boxes else p.hero, lock=lock)


def _ease_out(t):
    return 1 - (1 - t) ** 3


def camera(p, f):
    """Where the camera looks for frame f: aim follows the tracked box with a 4-frame lag."""
    c = p.cam
    t = f / max(p.frames - 1, 1)
    lag = [0.0, 0.0]
    for k in range(4):
        q = track(p, max(f - k, 0))["focus"]
        lag[0] += q[0] / 4
        lag[1] += q[1] / 4
    if p.kind == "blank":
        mid = CENTER
    else:
        x, y, w, h = p.cell(max(p.vis[f] - 1, 0) // 2)
        mid = (x + w / 2, y + h / 2)
    sh = ((rnd(p.key + 400, f) - 0.5) * 2 * c["shake"], (rnd(p.key + 401, f) - 0.5) * 2 * c["shake"])
    sway = math.sin(p.key * 1.7 + t * 1.3) * 0.015 * c["sway"]
    tr = track(p, f)
    return dict(aim=(lag[0] * 0.72 + mid[0] * 0.28 + c["pan"][0] * (t - 0.5) + sh[0],
                     lag[1] * 0.72 + mid[1] * 0.28 + c["pan"][1] * (t - 0.5) + sh[1]),
                focus=tr["focus"], zoom=c["zoom"][0] + (c["zoom"][1] - c["zoom"][0]) * _ease_out(t),
                rot=(c["tilt_x"] + sway, c["tilt_y"] - sway * 0.7, c["roll"] + sway * 0.4),
                blur=c["blur"], lock=tr["lock"], cut={0: 1.0, 1: 0.45, 2: 0.15}.get(f, 0.0))


def _rotate(rot, v):
    cx, sx, cy, sy, cz, sz = (math.cos(rot[0]), math.sin(rot[0]), math.cos(rot[1]), math.sin(rot[1]),
                              math.cos(rot[2]), math.sin(rot[2]))
    v = (v[0], cx * v[1] - sx * v[2], sx * v[1] + cx * v[2])
    v = (cy * v[0] + sy * v[2], v[1], -sy * v[0] + cy * v[2])
    return (cz * v[0] - sz * v[1], sz * v[0] + cz * v[1], v[2])


def layout(W, H):
    """Fit hud space inside a W x H frame: scale, x and y offset, and the hud height the camera sees at
    zoom 1. That height grows for frames narrower than 16:9, so a zoom shows the same width of text."""
    S = min(H / HH, W / HW)
    return S, (W - HW * S) / 2, (H - HH * S) / 2, max(HH, HW * H / W)


def project(cam, q, res_w, res_h):
    """hud-space point -> output pixel; the CPU copy of the lens camera. None behind the camera."""
    k = FOCAL * layout(res_w, res_h)[3] / cam["zoom"]
    lx, ly = (q[0] - cam["aim"][0]) / k, (q[1] - cam["aim"][1]) / k
    eu, ev = _rotate(cam["rot"], (1, 0, 0)), _rotate(cam["rot"], (0, 1, 0))
    p = (eu[0] * lx + ev[0] * ly, eu[1] * lx + ev[1] * ly, 1 + eu[2] * lx + ev[2] * ly)
    if p[2] <= 0.05:
        return None
    return (FOCAL * p[0] / p[2] * res_h + 0.5 * res_w, FOCAL * p[1] / p[2] * res_h + 0.5 * res_h)


_fonts = {}


def _font(size, bold=False):
    key = (max(1, round(size)), bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(os.path.join(FONT_DIR, "JetBrainsMono-Bold.ttf" if bold else "JetBrainsMono-Regular.ttf"), key[0])
    return _fonts[key]


def draw_screen(p, f, frame_index, W, H):
    """The flat pass at W x H: chrome, log, hero line, cursor and tracker boxes.
    Returns (ink RGBA, hatch mask, lock mask, scale) as float arrays, or None for a blank shot."""
    if p.kind == "blank":
        return None
    S, ox, oy, _ = layout(W, H)
    P = lambda x, y: (ox + x * S, oy + y * S)
    ink = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    hatch = Image.new("L", (W, H), 0)
    lockm = Image.new("L", (W, H), 0)
    d, dh, dl = ImageDraw.Draw(ink), ImageDraw.Draw(hatch), ImageDraw.Draw(lockm)
    line_w = max(1, round(1.5 * S))

    gray, ui = (92, 92, 92, 255), (58, 58, 58, 255)
    for cx in (104, 128, 152):
        x, y = P(cx, 30)
        d.ellipse([x - 7 * S, y - 7 * S, x + 7 * S, y + 7 * S], fill=ui)
    small = _font(18 * S)
    d.text(P(190, 36), "syntax — tracking hud  ·  ~/comfyui", font=small, fill=gray, anchor="ls")
    for yy in (48, 1016):
        d.rectangle([*P(SCREEN_X0, yy), *P(SCREEN_X1, yy + 1)], fill=ui)
    d.text(P(100, 1050), f"frame {frame_index + 1:04}  ·  shot {p.index + 1:02}  ·  lock {'ON ' if p.lock_at <= f < p.lock_at + LOCK_FRAMES else 'off'}",
           font=small, fill=gray, anchor="ls")

    logf = _font(LOG_SIZE * S)
    for text, x, y in p.log_rows:
        d.text(P(x, y), text, font=logf, fill=(122, 122, 122, 255) if text.startswith("›") else gray, anchor="ls")
    for x, y, sz in _icons(p):
        d.rounded_rectangle([*P(x, y), *P(x + sz, y + sz)], radius=max(1, round(7 * S)), fill=(21, 21, 21, 255),
                            outline=(74, 74, 74, 255), width=line_w)

    n = p.vis[f]
    hero_f = _font(p.size * S, True)
    for i, c in enumerate(p.text[:n]):
        fresh = n - 1 - i < 2 and f <= p.type_end and p.kind == "typing"
        d.text(P(p.cell(i)[0], p.hero[1]), c, font=hero_f, fill=(255, 255, 255, 255) if fresh else (233, 233, 233, 255), anchor="ls")
    cx, cy, cw, ch = p.cell(2 if p.kind == "cursor" else n)
    if p.kind == "typing" and f <= p.type_end or (f // 3) % 2 == 0:
        d.rectangle([*P(cx + cw * 0.12, cy), *P(cx + cw * 0.74, cy + ch)], fill=(255, 255, 255, 255))

    for b in track(p, f)["boxes"]:
        r = [*P(b["x"], b["y"]), *P(b["x"] + b["w"], b["y"] + b["h"])]
        if b["hatch"]:
            (dl if b["locked"] else dh).rectangle(r, fill=255)
        d.rectangle(r, outline=(255, 0, 0, 255) if b["locked"] else (255, 255, 255, 255), width=max(1, round(2.2 * S)))
    as_f = lambda im: np.asarray(im, dtype=np.float32) / 255
    return as_f(ink), as_f(hatch), as_f(lockm), S


def compose_screen(frame, layers, dim, device):
    """Footage frame [H, W, 3] + screen layers -> screen [H, W, 3] and lock mark [H, W] on device.
    Unlocked hatching is drawn in difference mode, so stripes turn dark over bright pixels."""
    frame = frame.to(device)
    if layers is None:
        return frame, torch.zeros(frame.shape[:2], device=device)
    ink, hatch, lockm, S = layers
    H, W = frame.shape[:2]
    yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    stripe = (torch.remainder((xx + yy) / (7 * S * math.sqrt(2)), 1.0) < 2.6 / 7).float()
    ink = torch.from_numpy(ink).to(device)
    a = ink[..., 3:]
    scr = frame * dim
    scr = scr * (1 - a) + ink[..., :3] * a
    hm = (torch.from_numpy(hatch).to(device) * stripe).unsqueeze(-1)
    scr = scr * (1 - hm) + (1 - scr) * hm
    lm = torch.from_numpy(lockm).to(device) * stripe
    scr = scr * (1 - lm.unsqueeze(-1)) + torch.tensor([1.0, 0.0, 0.0], device=device) * lm.unsqueeze(-1)
    mark = torch.maximum(lm, (a[..., 0] * (ink[..., 0] - ink[..., 1])).clamp(min=0))
    return scr, mark


def draw_overlay(img, p, f, cam, ink):
    """The camera's own tracker, drawn sharp over the filmed frame: links with a running dot,
    real pixel coordinates of each box, and brackets on the target."""
    if p.kind == "blank":
        return img
    W, H = img.size
    d = ImageDraw.Draw(img, "RGBA")
    red = (255, 59, 48)
    sc = math.sqrt(W * H / (HW * HH))
    tr = track(p, f)
    proj = lambda q: project(cam, q, W, H)
    centers = [proj(_center(b)) for b in tr["boxes"]]
    alpha = 235
    for a, b in tr["tails"]:
        pa, pm = proj(a), proj((a[0] + (b[0] - a[0]) * 0.12, a[1] + (b[1] - a[1]) * 0.12))
        if pa and pm:
            dx, dy = pm[0] - pa[0], pm[1] - pa[1]
            l = max(math.hypot(dx, dy), 1e-3)
            d.line([pa, (pa[0] + dx / l * 3000 * sc, pa[1] + dy / l * 3000 * sc)], fill=(*ink, 178), width=max(1, round(1.1 * sc)))
    for k in range(1, len(centers)):
        a, b = centers[k - 1], centers[k]
        if a and b:
            t = (f * 0.17 + k * 0.31) % 1.0
            m = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            d.line([a, b], fill=(*ink, alpha), width=max(1, round(1.3 * sc)))
            d.ellipse([m[0] - 3 * sc, m[1] - 3 * sc, m[0] + 3 * sc, m[1] + 3 * sc], fill=(*ink, alpha))
    taken = []
    label_f = _font(19 * sc)
    for k, (b, c) in enumerate(zip(tr["boxes"], centers)):
        below = k % 2 == 1 and not b["locked"]
        corner = proj((b["x"], b["y"] + b["h"]) if below else (b["x"], b["y"]))
        if not c or not corner:
            continue
        y = corner[1] + 24 * sc if below else corner[1] - 9 * sc
        col = red if b["locked"] else ink
        d.ellipse([c[0] - 3.2 * sc, c[1] - 3.2 * sc, c[0] + 3.2 * sc, c[1] + 3.2 * sc], fill=(*col, alpha))
        if not b["locked"] and any(abs(tx - corner[0]) <= 190 * sc and abs(ty - y) <= 26 * sc for tx, ty in taken):
            continue
        taken.append((corner[0], y))
        d.text((corner[0], y), f"{'LOCK ' if b['locked'] else ''}x: {c[0]:.0f} y: {c[1]:.0f}", font=label_f, fill=(*col, alpha), anchor="ls")
    if tr["boxes"]:
        b = tr["boxes"][-1]
        pts = [proj(q) for q in ((b["x"], b["y"]), (b["x"] + b["w"], b["y"]), (b["x"] + b["w"], b["y"] + b["h"]), (b["x"], b["y"] + b["h"]))]
        if all(pts):
            col = red if tr["lock"] else ink
            grow = (10 if tr["lock"] else 6) * sc
            cx, cy = sum(q[0] for q in pts) / 4, sum(q[1] for q in pts) / 4
            for i, q0 in enumerate(pts):
                ox, oy = q0[0] - cx, q0[1] - cy
                l = max(math.hypot(ox, oy), 1e-3)
                q = (q0[0] + ox / l * grow, q0[1] + oy / l * grow)

                def arm(nb):
                    dx, dy = nb[0] - q0[0], nb[1] - q0[1]
                    l2 = max(math.hypot(dx, dy), 1e-3)
                    a = min(18 * sc, l2 * 0.4)
                    return (q[0] + dx / l2 * a, q[1] + dy / l2 * a)

                d.line([arm(pts[(i + 3) % 4]), q, arm(pts[(i + 1) % 4])], fill=(*col, 255), width=max(1, round(2.4 * sc)))
    return img
