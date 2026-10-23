"""Torch port of ff-tracking's lens.sksl (MIT, Mustafa Saraç): a virtual camera filming a flat
screen. Order: tear -> perspective -> depth of field with chromatic aberration -> palette -> bloom
-> LED grid -> exposure, vignette, flicker, grain.

Positions are in the screen's own pixel space ("logical"); the output can be any size.
Generalized for footage: Rec.709 luminance instead of the green channel, the palette is a blend
with the original colour, and locked boxes come from an explicit mark channel instead of
"pixels more red than green".
"""
import math
import torch
import torch.nn.functional as F

FOCAL = 1.7
TAPS = 36
GLOW_TAPS = 16
GOLDEN = 2.39996323
LOCK_RED = (1.0, 0.13, 0.10)

PALETTES = {
    "paper": (0xecebe6, 0xc9c8c2, 0x77766f, 0x2a2a28, 0x0c0c0c),
    "thermal": (0x050310, 0x3a0b6b, 0xb3306a, 0xf6862a, 0xfcf6b4),
    "mono": (0x050506, 0x2b2c2e, 0x8a8c90, 0xd9dadc, 0xffffff),
    "phosphor": (0x010604, 0x05361b, 0x13a85a, 0x7dffb4, 0xeafff3),
    "amber": (0x070300, 0x3d1a02, 0xb35a09, 0xffae3d, 0xfff3d6),
    "navy": (0x071451, 0x0d2a8c, 0x4a63d6, 0xb8c4ff, 0xf4f6ff),
    "neon": (0x000502, 0x003d1e, 0x00c46a, 0x5dffae, 0xf0fff6),
}


def _stops(name, device):
    return torch.tensor([[((h >> 16) & 255) / 255, ((h >> 8) & 255) / 255, (h & 255) / 255]
                         for h in PALETTES[name]], device=device)


def _pal(x, stops):
    t = x.clamp(0, 1) * 4.0
    i = t.floor().clamp(max=3).long()
    f = (t - i).unsqueeze(-1)
    return stops[i] * (1 - f) + stops[i + 1] * f


def _luma(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def _smooth(e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def rotation(tilt_x, tilt_y, roll):
    """Camera rotation as a row-major 3x3 list, matching lens.sksl's column-major rz * ry * rx."""
    cx, sx, cy, sy, cz, sz = (math.cos(tilt_x), math.sin(tilt_x), math.cos(tilt_y), math.sin(tilt_y),
                              math.cos(roll), math.sin(roll))
    rx = [[1, 0, 0], [0, cx, -sx], [0, sx, cx]]
    ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    rz = [[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]
    mul = lambda a, b: [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return mul(rz, mul(ry, rx))


def _sample(src, q, lw, lh):
    g = torch.stack([q[..., 0] / lw * 2 - 1, q[..., 1] / lh * 2 - 1], -1).unsqueeze(0)
    out = F.grid_sample(src, g, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out[0].permute(1, 2, 0)


def render(screen, mark, out_hw, device, *, aim, focus, zoom, rot, blur, palette, palette_mix, led, bloom,
           bloom_threshold, lock, lock_red, cut, seed, time):
    """screen [LH, LW, 3] and mark [LH, LW] (1 = locked-box red) -> filmed frame [H, W, 3] on device."""
    lh, lw = screen.shape[:2]
    H, W = out_hw
    src = torch.cat([screen, mark.unsqueeze(-1)], -1).to(device).permute(2, 0, 1).unsqueeze(0)
    aim_t = torch.tensor(aim, device=device)
    cell = 3.0 * min(lh / 1080.0, lw / 1920.0)
    ps = math.sqrt(W * H / (1920.0 * 1080.0))  # output pixel sizes are tuned for 1080p
    stops = _stops(palette, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    rnd = lambda *s: torch.rand(*s, generator=gen, device=device)

    ys, xs = torch.meshgrid(torch.arange(H, device=device) + 0.5, torch.arange(W, device=device) + 0.5, indexing="ij")
    px = torch.stack([xs, ys], -1)

    # Tear: on a lock and right after a cut, a few rows slide sideways.
    shake = lock + cut
    if shake > 0:
        band = (ys / (16.0 * ps)).floor().long()
        nb = int(band.max()) + 1
        hit = (rnd(nb) >= 0.93 - 0.18 * shake).float()
        off = (rnd(nb) - 0.5) * 220.0 * shake * ps
        px = px.clone()
        px[..., 0] += (hit * off)[band]

    # Perspective: a ray per pixel hits the tilted screen plane.
    s = (px - 0.5 * torch.tensor([W, H], device=device)) / H
    d = torch.cat([s, torch.full_like(s[..., :1], FOCAL)], -1)
    R = torch.tensor(rotation(*rot), device=device)
    eu, ev, n = R[:, 0], R[:, 1], R[:, 2]
    dn = (d * n).sum(-1)
    valid = (dn > 1e-4).float().unsqueeze(-1)
    hit3 = d * (n[2] / dn.clamp(min=1e-4)).unsqueeze(-1)
    rel = hit3 - torch.tensor([0.0, 0.0, 1.0], device=device)
    k = FOCAL * lh / zoom
    base = aim_t + torch.stack([(rel * eu).sum(-1), (rel * ev).sum(-1)], -1) * k
    z = hit3[..., 2]

    # Depth of field: circle of confusion from the depth difference to the tracked target.
    fl = ((focus[0] - aim[0]) / k, (focus[1] - aim[1]) / k)
    zf = 1.0 + float(eu[2]) * fl[0] + float(ev[2]) * fl[1]
    coc = (blur * 190.0 * (1.0 - zf / z).abs()).clamp(0, 46)
    log_per_px = lh / (zoom * H) * z
    r_log = coc * log_per_px * ps

    # Chromatic aberration grows toward the edges and on a lock.
    ca = s * (0.006 + 0.016 * lock + 0.008 * cut) * (lh / zoom)

    spin = rnd(H, W) * 6.2831
    acc = torch.zeros(H, W, 4, device=device)
    acc_r = torch.zeros(H, W, 3, device=device)
    acc_b = torch.zeros(H, W, 3, device=device)
    wsum = torch.zeros(H, W, 1, device=device)
    for i in range(TAPS):
        a = i * GOLDEN + spin
        q = base + torch.stack([torch.cos(a), torch.sin(a)], -1) * (math.sqrt((i + 0.5) / TAPS) * r_log).unsqueeze(-1)
        if led > 0:
            # LED pixels: every tap reads the center of its cell.
            q = (q / cell).floor().add(0.5).mul(cell)
        g = _sample(src, q, lw, lh)
        w = (1.0 + 7.0 * _luma(g) ** 3).unsqueeze(-1)
        acc += g * w
        acc_r += _sample(src, q + ca, lw, lh)[..., :3] * w
        acc_b += _sample(src, q - ca, lw, lh)[..., :3] * w
        wsum += w
    acc /= wsum
    acc_r /= wsum
    acc_b /= wsum

    col = torch.stack([acc_r[..., 0], acc[..., 1], acc_b[..., 2]], -1)
    if palette_mix > 0:
        pal = torch.stack([_pal(_luma(acc_r), stops)[..., 0], _pal(_luma(acc), stops)[..., 1],
                           _pal(_luma(acc_b), stops)[..., 2]], -1)
        col = col * (1 - palette_mix) + pal * palette_mix
    red = (acc[..., 3:] * 1.4 * lock_red).clamp(0, 1)
    col = col * (1 - red) + torch.tensor(LOCK_RED, device=device) * red

    # Bloom: a wide ring of taps lifts everything around bright pixels.
    if bloom > 0:
        glow_r = 26.0 * log_per_px * ps + r_log * 0.6
        glow = torch.zeros(H, W, device=device)
        glow_c = torch.zeros(H, W, 3, device=device)
        glow_red = torch.zeros(H, W, device=device)
        for j in range(GLOW_TAPS):
            a = j * GOLDEN + spin * 0.5
            g = _sample(src, base + torch.stack([torch.cos(a), torch.sin(a)], -1) * (math.sqrt((j + 0.5) / GLOW_TAPS) * glow_r).unsqueeze(-1), lw, lh)
            lg = ((_luma(g) - bloom_threshold) / (1 - bloom_threshold)).clamp(min=0)
            glow += lg
            glow_c += g[..., :3] * lg.unsqueeze(-1)
            glow_red += g[..., 3]
        glow /= GLOW_TAPS
        glow_c = glow_c / GLOW_TAPS * (1 - palette_mix) + _pal((glow * 1.6).clamp(max=1), stops) * glow.unsqueeze(-1) * palette_mix
        col = col + (glow_c * 0.75 + torch.tensor((1.0, 0.1, 0.05), device=device) * (glow_red / GLOW_TAPS * 0.9 * lock_red).unsqueeze(-1)) * bloom

    # LED grid on the screen surface; it fades out of focus and where cells get too small.
    if led > 0:
        cu = base / cell
        cu = cu - cu.floor() - 0.5
        u = cu[..., 0:1] + 0.5
        sub = 0.5 + 0.5 * torch.cos(6.2831853 * (u - torch.tensor([0.1667, 0.5, 0.8333], device=device)))
        cellm = ((1 - _smooth(0.28, 0.5, cu[..., 1].abs())) * (1 - _smooth(0.36, 0.5, cu[..., 0].abs()))).unsqueeze(-1)
        amt = ((1 - _smooth(0.8, 3.5, r_log / cell)) * _smooth(2.2, 4.5, cell / log_per_px) * 0.9 * led).unsqueeze(-1)
        col = col * (1 - amt) + col * cellm * (0.4 + sub) * 1.3 * amt

    # Exposure kick on a cut, vignette, rolling flicker, grain.
    col = col * (1 + cut * 1.1) + cut * 0.06
    v = s * torch.tensor([0.85, 1.15], device=device)
    col = col * (1 - 0.42 * (v * v).sum(-1, keepdim=True))
    col = col * (1 - (0.035 - 0.035 * torch.sin(ys * 0.9 / ps - time * 55.0))).unsqueeze(-1)
    col = col + (rnd(H, W) - 0.5).unsqueeze(-1) * 0.06
    bg = _pal(torch.zeros(1, device=device), stops)[0] * palette_mix
    return (col * valid + bg * (1 - valid)).clamp(0, 1)
