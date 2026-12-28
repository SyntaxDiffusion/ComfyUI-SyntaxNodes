"""Beat-synced multi-cut orchestration for MiniMax H3 (SyntaxNodes).

The audio-sync layer: shots are cut on the song's beat grid, each shot
generates from its own audio slice (wire it into SyntaxMiniMaxH3AudioLock so
the video is in sync INSIDE the shot, not just at the cuts), shots are cached
per run, and the assembler trims every clip to its exact beat window and
muxes the original track. Composes with the Syntax context/motion/audio-lock
nodes.

Pipeline:
  LoadAudio -> BeatAnalyzer -> ShotList(script) -> GetShot(index)
    GetShot.shot_audio  -> AudioLock
    GetShot.prompt/gen_frames -> ContextToVideo (or ImageToVideo)
    LoadPrevShot(index) -> ContextToVideo.context_frames / MotionContext.context_latent
    sampler -> decode -> SaveShot (caches frames + AV latent)
  ...bump index, queue again per shot...
  AssembleTimeline(shotlist, audio, run_id) -> CreateVideo -> SaveVideo

Script format for ShotList (one shot per non-empty line):
    # comments start with '#'
    the oni turns toward camera, rain intensifies @bars 2
    wide shot, the geisha walks the neon alley @refs 1,2
@bars N overrides this shot's length; @refs is carried through as a string.
"""

import json
import os
import re

import torch

import comfy.nested_tensor

try:
    from .minimax_h3_shared import align_frame_count
except ImportError:
    from minimax_h3_shared import align_frame_count

TIMELINE_T = "SYNTAX_TIMELINE"
SHOTLIST_T = "SYNTAX_SHOTLIST"


def _mono(waveform):
    return waveform[0].mean(dim=0).numpy() if waveform.ndim == 3 else waveform.mean(dim=0).numpy()


def parse_script_full(script):
    """-> (shots, style, constraints).

    '#' lines are comments. Directive lines `@style: ...` / `@constraints: ...`
    let a prompt-writer (e.g. the Claude node) carry the shared style prefix
    and global constraints inside the same script, overriding the ShotList
    widgets. Everything else: one shot per line with optional @bars/@refs.
    """
    shots, style, constraints = [], None, None
    for line in (script or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        low = line.lower()
        if low.startswith("@style:"):
            style = line[len("@style:"):].strip()
            continue
        if low.startswith("@constraints:"):
            constraints = line[len("@constraints:"):].strip()
            continue
        bars = None
        m = re.search(r"@bars\s+(\d+)", line)
        if m:
            bars = int(m.group(1))
            line = line.replace(m.group(0), "")
        refs = ""
        m = re.search(r"@refs\s+([\d,\s]+)", line)
        if m:
            refs = m.group(1).strip().rstrip(",")
            line = line.replace(m.group(0), "")
        prompt = " ".join(line.split())
        if prompt:
            shots.append({"prompt": prompt, "bars": bars, "refs": refs})
    return shots, style, constraints


def parse_script(script):
    """-> [{prompt, bars(None|int), refs(str)}] (directives ignored)."""
    return parse_script_full(script)[0]


def build_shots(downbeats, duration, prompts, bars_per_shot, fps, style_prefix="", style_suffix=""):
    """Walk the downbeat grid, one shot per prompt, consuming @bars (default
    bars_per_shot) downbeat intervals each. Last shot extends to the track end
    if prompts run past the grid; extra grid is left uncut (reported)."""
    shots, i = [], 0
    for entry in prompts:
        bars = entry["bars"] or bars_per_shot
        if i >= len(downbeats) - 1:
            break
        j = min(i + bars, len(downbeats) - 1)
        start, end = downbeats[i], downbeats[j]
        if j == len(downbeats) - 1:
            end = duration
        exact = max(1, round((end - start) * fps))
        prompt = " ".join(p for p in (style_prefix.strip(), entry["prompt"], style_suffix.strip()) if p)
        shots.append({"prompt": prompt, "refs": entry["refs"], "start": float(start),
                      "end": float(end), "exact_frames": int(exact),
                      "gen_frames": int(align_frame_count(max(5, exact)))})
        i = j
    return shots


def build_shots_target(timeline, prompts, target, fps, style_prefix="", style_suffix=""):
    """Exactly `target` beat-aligned shots covering the whole timeline. The
    downbeat intervals (or the finer beat grid, if there aren't enough bars) are
    distributed as evenly as possible across the shots, so the shot COUNT always
    equals `target` no matter the tempo. Prompts are used in order, cycled if
    fewer than `target`. This is the tempo-independent alternative to
    bars_per_shot: the count matches your shot blocks every time."""
    if target < 1 or not prompts:
        return []
    duration = float(timeline["duration"])
    downbeats = [float(d) for d in timeline["downbeats"]]
    beats = [float(b) for b in (timeline.get("beats") or [])]
    start0 = downbeats[0]
    if len(downbeats) - 1 >= target:                      # enough bars: snap to bars
        grid = list(downbeats)
    elif len([b for b in beats if start0 <= b <= duration]) >= target:  # snap to beats
        grid = sorted(set([start0] + [b for b in beats if start0 < b < duration] + [duration]))
    else:                                                 # not enough beats: even time split
        grid = [start0 + (duration - start0) * k / target for k in range(target + 1)]
    if grid[-1] < duration:
        grid.append(duration)
    n = len(grid) - 1
    bounds = [min(round(k * n / target), n) for k in range(target + 1)]
    shots = []
    for i in range(target):
        a = bounds[i]
        b = min(max(bounds[i + 1], a + 1), n)
        start = grid[a]
        end = duration if i == target - 1 else grid[b]
        if end <= start:                                  # degenerate: minimal forward slice
            end = min(duration, start + max(1.0 / fps, (duration - start0) / target))
        exact = max(1, round((end - start) * fps))
        entry = prompts[i % len(prompts)]
        prompt = " ".join(p for p in (style_prefix.strip(), entry["prompt"], style_suffix.strip()) if p)
        shots.append({"prompt": prompt, "refs": entry["refs"], "start": float(start),
                      "end": float(end), "exact_frames": int(exact),
                      "gen_frames": int(align_frame_count(max(5, exact)))})
    return shots


class SyntaxBeatAnalyzer:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "beats_per_bar": ("INT", {"default": 4, "min": 1, "max": 16}),
            "bpm_hint": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 300.0,
                                   "tooltip": "0 = auto-detect"}),
            "start_offset_s": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0, "step": 0.01,
                                         "tooltip": "Ignore beats before this time (intros)"}),
            "max_duration_s": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.5,
                                         "tooltip": "0 = full track. Set e.g. 30 to cut the beat grid short for cheap test runs - every downstream node follows"}),
        }}

    RETURN_TYPES = (TIMELINE_T, "STRING")
    RETURN_NAMES = ("timeline", "report")
    FUNCTION = "analyze"
    CATEGORY = "SyntaxNodes/MiniMaxH3/Timeline"

    def analyze(self, audio, beats_per_bar=4, bpm_hint=0.0, start_offset_s=0.0,
                max_duration_s=0.0):
        import librosa
        sr = audio["sample_rate"]
        y = _mono(audio["waveform"].detach().cpu().float())
        duration = len(y) / sr
        if max_duration_s > 0:
            duration = min(duration, start_offset_s + max_duration_s)
        kwargs = {"sr": sr, "units": "time"}
        if bpm_hint > 0:
            kwargs["start_bpm"] = bpm_hint
        tempo, beats = librosa.beat.beat_track(y=y, **kwargs)
        beats = [float(b) for b in beats if start_offset_s <= b < duration]
        if len(beats) < 2:
            raise ValueError("beat analysis found fewer than 2 beats — check the audio / offset")
        downbeats = beats[::beats_per_bar]
        if downbeats[-1] < duration:
            downbeats = downbeats + [duration]
        tempo_f = float(tempo if not hasattr(tempo, "__len__") else tempo[0])
        timeline = {"bpm": tempo_f, "beats": beats, "downbeats": downbeats,
                    "duration": float(duration), "beats_per_bar": beats_per_bar}
        report = (f"{tempo_f:.1f} bpm | {len(beats)} beats | {len(downbeats) - 1} bars "
                  f"| {duration:.2f}s | bar ~ {(downbeats[1] - downbeats[0]):.2f}s")
        return (timeline, report)


class SyntaxShotList:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "timeline": (TIMELINE_T,),
            "script": ("STRING", {"multiline": True, "default": "# one shot per line; @bars N and @refs 1,2 are optional\n"}),
            "bars_per_shot": ("INT", {"default": 2, "min": 1, "max": 64}),
            "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
            "style_prefix": ("STRING", {"multiline": True, "default": ""}),
            "style_suffix": ("STRING", {"multiline": True, "default": ""}),
        }, "optional": {
            "target_shots": ("INT", {"default": 0, "min": 0, "max": 512,
                "tooltip": "0 = use bars_per_shot. >0 = make EXACTLY this many beat-aligned "
                           "shots covering the whole track (count is tempo-independent and "
                           "matches your shot blocks). Prompts cycle if fewer than target."}),
        }}

    RETURN_TYPES = (SHOTLIST_T, "STRING")
    RETURN_NAMES = ("shotlist", "report")
    FUNCTION = "build"
    CATEGORY = "SyntaxNodes/MiniMaxH3/Timeline"

    def build(self, timeline, script, bars_per_shot=2, fps=24, style_prefix="", style_suffix="",
              target_shots=0):
        prompts, style, constraints = parse_script_full(script)
        if not prompts:
            raise ValueError("shot script has no prompts (every line empty or commented)")
        if style is not None:       # @style: in the script wins over the widget
            style_prefix = style
        if constraints is not None:  # @constraints: likewise
            style_suffix = constraints
        if target_shots > 0:        # exactly target_shots, tempo-independent
            shots = build_shots_target(timeline, prompts, target_shots, fps,
                                       style_prefix, style_suffix)
        else:
            shots = build_shots(timeline["downbeats"], timeline["duration"], prompts,
                                bars_per_shot, fps, style_prefix, style_suffix)
        covered = shots[-1]["end"] if shots else 0.0
        lines = [f"{len(shots)} shots @ {timeline['bpm']:.1f} bpm, cover {covered:.2f}/{timeline['duration']:.2f}s"]
        for k, s in enumerate(shots):
            warn = "  [!] >362f untested" if s["gen_frames"] > 362 else ""
            lines.append(f"  {k:02d}  {s['start']:7.2f}-{s['end']:7.2f}s  exact {s['exact_frames']:3d}f  "
                         f"gen {s['gen_frames']:3d}f{warn}  {s['prompt'][:60]}")
        if len(prompts) > len(shots):
            lines.append(f"  [!] {len(prompts) - len(shots)} prompts beyond the beat grid were dropped")
        return ({"shots": shots, "fps": fps}, "\n".join(lines))


class SyntaxGetShot:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "shotlist": (SHOTLIST_T,),
            "audio": ("AUDIO",),
            "index": ("INT", {"default": 0, "min": 0, "max": 9999, "control_after_generate": True}),
            "run_id": ("STRING", {"default": "mv_run"}),
        }}

    RETURN_TYPES = ("STRING", "INT", "INT", "FLOAT", "INT", "AUDIO", "INT", "STRING", "STRING")
    RETURN_NAMES = ("prompt", "gen_frames", "exact_frames", "start_time", "shot_count",
                    "shot_audio", "index", "run_id", "refs")
    FUNCTION = "get"
    CATEGORY = "SyntaxNodes/MiniMaxH3/Timeline"
    DESCRIPTION = ("One shot's everything: prompt, frame counts, and the audio slice for the "
                   "GENERATED window (wire shot_audio into SyntaxMiniMaxH3AudioLock).")

    def get(self, shotlist, audio, index, run_id):
        shots = shotlist["shots"]
        if not shots:
            raise ValueError("shotlist has no shots — check the Shot List script/beat grid")
        # The graph has a fixed number of shot blocks, but the beat grid decides
        # how many shots actually exist (tempo-dependent). If a block asks past
        # the end, clamp to the last shot rather than crash the whole run — the
        # block re-generates the last window and is ignored by AssembleTimeline
        # (which only reads the real shot count). Returns the ORIGINAL index so
        # this cache write never collides with a real shot's file.
        lookup = index
        if index >= len(shots):
            print(f"[SyntaxGetShot] block index {index} >= shot count {len(shots)} — "
                  f"clamping to {len(shots) - 1}. There are fewer beat shots than shot "
                  f"blocks; lower bars_per_shot on the Shot List (or use fewer images) "
                  f"to use every block.")
            lookup = len(shots) - 1
        elif index < 0:
            lookup = 0
        s = shots[lookup]
        fps = shotlist["fps"]
        sr = audio["sample_rate"]
        wave = audio["waveform"]
        a = int(round(s["start"] * sr))
        b = int(round((s["start"] + s["gen_frames"] / fps) * sr))
        sliced = wave[..., a:min(b, wave.shape[-1])]
        if sliced.shape[-1] < b - a:  # gen window runs past the track: pad silence
            sliced = torch.nn.functional.pad(sliced, (0, (b - a) - sliced.shape[-1]))
        return (s["prompt"], s["gen_frames"], s["exact_frames"], s["start"], len(shots),
                {"waveform": sliced, "sample_rate": sr}, index, run_id, s["refs"])


def _shot_path(run_id, index):
    import folder_paths
    d = os.path.join(folder_paths.get_output_directory(), "syntax_shots", run_id)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"shot_{index:03d}.pt")


class SyntaxSaveShot:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "latent": ("LATENT",),
                "index": ("INT", {"default": 0, "min": 0, "max": 9999}),
                "run_id": ("STRING", {"default": "mv_run"}),
            },
            "optional": {
                "trim_head": ("INT", {"default": 0, "min": 0, "max": 10000,
                    "tooltip": "Pinned context frames to drop from the cached IMAGES (wire MotionContext.trim_frames). The latent is cached untrimmed - the next shot chains from its real tail."}),
                "exact_frames": ("INT", {"default": 0, "min": 0, "max": 10000,
                    "tooltip": "Beat-window length (wire GetShot.exact_frames): the images OUTPUT is cut to it so the next shot's anchor/context come from the frames that actually make the final cut. 0 = full clip. Cache is unaffected."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "SyntaxNodes/MiniMaxH3/Timeline"

    def save(self, images, latent, index, run_id, trim_head=0, exact_frames=0):
        samples = latent["samples"]
        if not getattr(samples, "is_nested", False):
            raise ValueError("SaveShot expects a MiniMax H3 AV latent")
        video, audio_lat = samples.unbind()[0], samples.unbind()[1]
        out_images = images[trim_head:] if trim_head else images
        path = _shot_path(run_id, index)
        torch.save({"images": (out_images.clamp(0, 1) * 255).to(torch.uint8).cpu(),
                    "latent_video": video.detach().cpu(),
                    "latent_audio": audio_lat.detach().cpu()}, path)
        visible = out_images[:exact_frames] if exact_frames > 0 else out_images
        info = (f"shot {index:03d} cached: {out_images.shape[0]}f "
                f"(visible {visible.shape[0]}f) -> {path}")
        print(f"[SyntaxSaveShot] {info}")
        return (visible, info)


class SyntaxLoadPrevShot:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "index": ("INT", {"default": 0, "min": 0, "max": 9999,
                              "tooltip": "CURRENT shot index; loads index-1"}),
            "run_id": ("STRING", {"default": "mv_run"}),
            "tail_frames": ("INT", {"default": 22, "min": 5, "max": 362, "step": 17}),
        }}

    RETURN_TYPES = ("LATENT", "IMAGE", "BOOLEAN", "STRING")
    RETURN_NAMES = ("context_latent", "context_images", "has_context", "info")
    FUNCTION = "load"
    CATEGORY = "SyntaxNodes/MiniMaxH3/Timeline"
    DESCRIPTION = ("Previous shot's cache for continuity. With no previous shot (index 0) it "
                   "emits tiny placeholders that ContextToVideo ignores, so one workflow "
                   "serves every shot.")

    def load(self, index, run_id, tail_frames=22):
        path = _shot_path(run_id, index - 1)
        if index <= 0 or not os.path.isfile(path):
            empty_lat = {"samples": comfy.nested_tensor.NestedTensor(
                (torch.zeros(1, 24, 1, 2, 2), torch.zeros(1, 32, 2, 1)))}
            return (empty_lat, torch.zeros(1, 8, 8, 3), False,
                    f"no previous shot for index {index} (run {run_id})")
        data = torch.load(path, weights_only=True)
        images = data["images"].to(torch.float32) / 255.0
        tail = images[-min(tail_frames, images.shape[0]):]
        lat = {"samples": comfy.nested_tensor.NestedTensor(
            (data["latent_video"], data["latent_audio"]))}
        return (lat, tail, True, f"loaded shot {index - 1:03d}: {tail.shape[0]}f tail")


class SyntaxTailFrames:
    """Last N frames of a batch (dependency-free GetLastFrameFromBatch)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "count": ("INT", {"default": 1, "min": 1, "max": 10000}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "tail"
    CATEGORY = "SyntaxNodes/MiniMaxH3/Timeline"

    def tail(self, images, count=1):
        return (images[-min(count, images.shape[0]):],)


class SyntaxAssembleTimeline:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "shotlist": (SHOTLIST_T,),
                "audio": ("AUDIO",),
                "run_id": ("STRING", {"default": "mv_run"}),
                "missing_ok": ("BOOLEAN", {"default": False,
                    "tooltip": "Skip missing shots (their beat window is dropped from the cut) instead of erroring"}),
            },
            "optional": {
                "wait_for": ("IMAGE", {"tooltip": "Execution-order gate: wire the LAST shot's SaveShot images here so assembly runs after every shot has cached. The data itself is unused."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "report")
    FUNCTION = "assemble"
    CATEGORY = "SyntaxNodes/MiniMaxH3/Timeline"
    DESCRIPTION = "Trim every cached shot to its exact beat window, concatenate, and mux the original track."

    def assemble(self, shotlist, audio, run_id, missing_ok=False, wait_for=None):
        shots, fps = shotlist["shots"], shotlist["fps"]
        parts, lines, kept_shots = [], [], []
        for k, s in enumerate(shots):
            path = _shot_path(run_id, k)
            if not os.path.isfile(path):
                if not missing_ok:
                    raise ValueError(f"shot {k:03d} not cached ({path}) — generate it first")
                lines.append(f"  {k:02d}  MISSING — skipped")
                continue
            images = torch.load(path, weights_only=True)["images"].to(torch.float32) / 255.0
            n = s["exact_frames"]
            if images.shape[0] < n:
                pad = images[-1:].repeat(n - images.shape[0], 1, 1, 1)
                images = torch.cat([images, pad], dim=0)
                lines.append(f"  {k:02d}  {images.shape[0]}f cached < exact {n}f — held last frame")
            parts.append(images[:n])
            kept_shots.append(s)
            lines.append(f"  {k:02d}  {n}f @ {s['start']:.2f}s")
        if not parts:
            raise ValueError("no cached shots to assemble")
        video = torch.cat(parts, dim=0)
        sr = audio["sample_rate"]
        a = int(round(kept_shots[0]["start"] * sr))
        b = a + int(round(video.shape[0] / fps * sr))
        track = audio["waveform"][..., a:min(b, audio["waveform"].shape[-1])]
        report = (f"assembled {len(parts)}/{len(shots)} shots, {video.shape[0]}f "
                  f"({video.shape[0] / fps:.2f}s)\n" + "\n".join(lines))
        return (video, {"waveform": track, "sample_rate": sr}, report)
