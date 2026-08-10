# MiniMax H3 Audio-Lock + Shot-Context Conditioning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Two new ComfyUI-SyntaxNodes nodes: `SyntaxMiniMaxH3AudioLock` (reference audio frozen into the AV latent via nested noise mask — true audio pass-through with synced video) and `SyntaxMiniMaxH3ContextToVideo` (fl2va keyframes + previous-shot 22-frame context refs combined via carrier blocks).

**Architecture:** Pure helpers in `minimax_h3_shared.py` (torch-only imports, unit-testable without booting ComfyUI); node modules lazy-import comfy pieces. Integration tests are headless API submissions to the running local ComfyUI at `http://127.0.0.1:8188`. Spec: `docs/specs/2026-08-10-minimax-audio-lock-context-design.md`.

**Tech Stack:** ComfyUI classic node API (INPUT_TYPES/RETURN_TYPES), `comfy.nested_tensor.NestedTensor`, core `comfy_extras.nodes_minimax_h3` helpers (imported, never modified), torch/torchaudio.

**Hard rules:** NO ComfyUI core edits. NO `git push` — local commits only. Work directly in the live pack (`G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes`) — no worktree, because ComfyUI must load the nodes for integration tests. Repo has pre-existing dirty files (`.gitignore`, `README.md`, `__init__.py`, `pyproject.toml`, untracked `minimax_h3_latent_upscale.py`, `style_travel.py`) — stage ONLY the files named in each commit step, never `git add -A`.

**Paths used throughout:**
- Pack root: `G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes`
- ComfyUI root: `G:\comfyui build\ComfyUI`
- Venv python: `G:\comfyui build\venv\Scripts\python.exe`
- ComfyUI input dir: `G:\comfyui build\ComfyUI\input`
- ComfyUI output dir: `G:\comfyui build\ComfyUI\output`
- Models (from `minimax_3pass.json`): UNET `minimax_h3_fl2va_pruned_fp8_scaled.safetensors`, CLIP `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (type `minimax`), video VAE `minimax_h3_video_vae_fp16.safetensors`, audio VAE `minimax_h3_audio_vae_fp32.safetensors`; sampler `res_multistep`, scheduler `simple`.

---

## Task 1: Shared pure helpers (`minimax_h3_shared.py`)

**Files:**
- Create: `minimax_h3_shared.py`
- Test: `tests\test_shared.py` (plain-assert script — no pytest dependency)

- [ ] **Step 1: Write the failing test**

Create `tests\test_shared.py`:

```python
"""Unit tests for minimax_h3_shared. Plain asserts, no pytest.
Run: & "G:\comfyui build\venv\Scripts\python.exe" tests\test_shared.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from minimax_h3_shared import (
    AUDIO_LATENT_FPS, DEFAULT_AUDIO_SR, FPS,
    fit_waveform, fit_audio_latent, front_trim_to_grid, build_carrier_blocks,
)


def test_fit_waveform():
    w = torch.randn(1, 2, 64000)  # 2s @ 32k
    # exact fit: no-op
    out = fit_waveform(w, 32000, 32000, 64000)
    assert out.shape == (1, 2, 64000) and torch.equal(out, w)
    # trim tail
    out = fit_waveform(w, 32000, 32000, 52000)
    assert out.shape == (1, 2, 52000) and torch.equal(out, w[..., :52000])
    # zero-pad tail
    out = fit_waveform(w, 32000, 32000, 70000)
    assert out.shape == (1, 2, 70000)
    assert torch.equal(out[..., :64000], w) and out[..., 64000:].abs().sum() == 0
    # resample path changes length
    out = fit_waveform(torch.randn(1, 2, 44100), 44100, 32000, 32000)
    assert out.shape == (1, 2, 32000)
    # error mode
    try:
        fit_waveform(w, 32000, 32000, 52000, fit="error_on_mismatch")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_fit_audio_latent():
    z = torch.randn(1, 32, 2, 80)
    assert torch.equal(fit_audio_latent(z, 80), z)
    assert fit_audio_latent(z, 65).shape == (1, 32, 2, 65)
    padded = fit_audio_latent(z, 90)
    assert padded.shape == (1, 32, 2, 90) and padded[..., 80:].abs().sum() == 0


def test_front_trim_to_grid():
    # 17k+5 grid: 5, 22, 39, ...
    assert front_trim_to_grid(22) == 22      # the design's sweet spot: untouched
    assert front_trim_to_grid(39) == 39
    assert front_trim_to_grid(30) == 22      # trims to largest valid <= n
    assert front_trim_to_grid(5) == 5
    assert front_trim_to_grid(4) == 0        # too short
    assert front_trim_to_grid(100, max_frames=39) == 39


def test_build_carrier_blocks():
    kfs = [{"resolved_frame_index": 0, "latent": torch.randn(1, 24, 1, 28, 48)}]
    blocks = build_carrier_blocks(kfs, latent_h=28, latent_w=48)
    assert len(blocks) == 1
    b = blocks[0]
    assert b["kind"] == "syntax_kf_carrier"          # unknown to PackedLayout: skipped
    assert b["latent"] is kfs[0]["latent"]           # harvested into cond_video_latents
    assert b["latent_t"] == 1 and b["latent_h"] == 28 and b["latent_w"] == 48
    assert b["ref_audio_t"] == 0                     # defensive for third-party consumers


if __name__ == "__main__":
    test_fit_waveform()
    test_fit_audio_latent()
    test_front_trim_to_grid()
    test_build_carrier_blocks()
    print("test_shared: ALL PASS")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `& "G:\comfyui build\venv\Scripts\python.exe" "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes\tests\test_shared.py"`
Expected: FAIL with `ModuleNotFoundError: No module named 'minimax_h3_shared'`

- [ ] **Step 3: Write the implementation**

Create `minimax_h3_shared.py`:

```python
"""Shared pure helpers for the MiniMax H3 Syntax nodes.

Deliberately imports only torch (torchaudio lazily) so unit tests run
without booting the ComfyUI app. Constants mirror
comfy_extras/nodes_minimax_h3.py (FPS=24, AUDIO_LATENT_FPS=40).
"""
import torch

FPS = 24
AUDIO_LATENT_FPS = 40
DEFAULT_AUDIO_SR = 32000


def fit_waveform(waveform, current_sr, target_sr, target_samples, fit="trim_pad"):
    """[B, C, L] -> [B, C, target_samples] at target_sr (trim / zero-pad the tail)."""
    if current_sr != target_sr:
        import torchaudio
        waveform = torchaudio.functional.resample(waveform, current_sr, target_sr)
    n = waveform.shape[-1]
    if n == target_samples:
        return waveform
    if fit == "error_on_mismatch":
        raise ValueError(
            f"reference audio is {n / target_sr:.3f}s but the latent expects "
            f"{target_samples / target_sr:.3f}s (use fit=trim_pad to auto-fit)")
    if n > target_samples:
        return waveform[..., :target_samples]
    return torch.nn.functional.pad(waveform, (0, target_samples - n))


def fit_audio_latent(z, audio_t):
    """[B, 32, 2, T] -> [B, 32, 2, audio_t] (trim / zero-pad the last axis)."""
    t = z.shape[-1]
    if t == audio_t:
        return z
    if t > audio_t:
        return z[..., :audio_t]
    return torch.nn.functional.pad(z, (0, audio_t - t))


def front_trim_to_grid(n_frames, max_frames=None):
    """Frames to KEEP from the END of a context batch: largest k <= n_frames
    (and <= max_frames) with k % 17 == 5 (the H3 frame grid). 0 if impossible.
    Trimming from the front keeps the frames nearest the cut."""
    n = n_frames if max_frames is None else min(n_frames, max_frames)
    while n >= 5 and n % 17 != 5:
        n -= 1
    return n if n >= 5 else 0


def build_carrier_blocks(keyframes, latent_h, latent_w):
    """Ref blocks of an unknown kind. PackedLayout's refs loop skips kinds it
    doesn't recognize (comfy/ldm/minimax/model.py:336-377), but
    model_base.MiniMaxH3.extra_conds still harvests each block's 'latent' into
    cond_video_latents (model_base.py:2098) — restoring the keyframe latents
    that the minimax_refs branch otherwise overwrites, in the exact order the
    layout consumes them (keyframe cond rows before ref rows). Dim fields are
    defensive defaults for third-party consumers that inspect ref blocks."""
    return [{"kind": "syntax_kf_carrier", "latent": kf["latent"],
             "latent_t": 1, "latent_h": latent_h, "latent_w": latent_w,
             "ref_audio_t": 0} for kf in keyframes]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `& "G:\comfyui build\venv\Scripts\python.exe" "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes\tests\test_shared.py"`
Expected: `test_shared: ALL PASS`

- [ ] **Step 5: Commit (local only — never push)**

```powershell
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" add minimax_h3_shared.py tests/test_shared.py
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" commit -m "feat: shared pure helpers for MiniMax H3 audio-lock/context nodes"
```

---

## Task 2: `SyntaxMiniMaxH3AudioLock` node

**Files:**
- Create: `minimax_h3_audio_lock.py`
- Modify: `__init__.py` (add `_NODE_SPECS` entry after the `idv2v_prep_nodes` entry, line 62)
- Test: `tests\test_audio_lock.py`

- [ ] **Step 1: Write the failing test**

Create `tests\test_audio_lock.py`:

```python
"""Unit test for SyntaxMiniMaxH3AudioLock with a stub audio VAE.
Needs the ComfyUI root on sys.path for comfy.nested_tensor (torch-only import).
Run: & "G:\comfyui build\venv\Scripts\python.exe" tests\test_audio_lock.py
"""
import os
import sys

_PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PACK)
sys.path.insert(0, r"G:\comfyui build\ComfyUI")

import torch
import comfy.nested_tensor

from minimax_h3_audio_lock import SyntaxMiniMaxH3AudioLock


class StubAudioVAE:
    audio_sample_rate = 32000

    def encode(self, x):  # x: [1, L, C] (movedim'd waveform)
        t = int(round(x.shape[1] / 32000 * 40))
        g = torch.Generator().manual_seed(0)
        return torch.randn(1, 32, 2, t, generator=g)


def _av_latent(audio_t=80):
    video = torch.zeros(1, 24, 7, 28, 48)
    audio = torch.zeros(1, 32, 2, audio_t)
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}


def test_lock_full():
    node = SyntaxMiniMaxH3AudioLock()
    audio = {"waveform": torch.randn(1, 2, 3 * 44100), "sample_rate": 44100}  # 3s stereo
    out_latent, fitted = node.lock(_av_latent(80), audio, StubAudioVAE(), lock_strength=1.0)

    video, z = out_latent["samples"].unbind()
    assert video.shape == (1, 24, 7, 28, 48) and video.abs().sum() == 0  # video untouched
    assert z.shape == (1, 32, 2, 80)                                     # audio replaced, fitted

    mask = out_latent["noise_mask"]
    assert getattr(mask, "is_nested", False)
    vm, am = mask.unbind()
    assert vm.shape == video.shape and torch.all(vm == 1.0)   # video: denoise
    assert am.shape == z.shape and torch.all(am == 0.0)       # audio: frozen

    # fitted audio: 80/40 = 2.0s at 32k
    assert fitted["sample_rate"] == 32000
    assert fitted["waveform"].shape[-1] == 64000


def test_partial_lock_and_errors():
    node = SyntaxMiniMaxH3AudioLock()
    audio = {"waveform": torch.randn(1, 2, 64000), "sample_rate": 32000}
    out_latent, _ = node.lock(_av_latent(80), audio, StubAudioVAE(), lock_strength=0.7)
    _, am = out_latent["noise_mask"].unbind()
    assert torch.allclose(am, torch.full_like(am, 0.3), atol=1e-6)

    # plain (non-nested) latent -> clear error
    try:
        node.lock({"samples": torch.zeros(1, 24, 7, 28, 48)}, audio, StubAudioVAE())
        raise AssertionError("expected ValueError for non-nested latent")
    except ValueError as e:
        assert "AV latent" in str(e)

    # mismatched duration in error mode
    short = {"waveform": torch.randn(1, 2, 16000), "sample_rate": 32000}  # 0.5s vs 2.0s
    try:
        node.lock(_av_latent(80), short, StubAudioVAE(), fit="error_on_mismatch")
        raise AssertionError("expected ValueError for duration mismatch")
    except ValueError:
        pass


if __name__ == "__main__":
    test_lock_full()
    test_partial_lock_and_errors()
    print("test_audio_lock: ALL PASS")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `& "G:\comfyui build\venv\Scripts\python.exe" "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes\tests\test_audio_lock.py"`
Expected: FAIL with `ModuleNotFoundError: No module named 'minimax_h3_audio_lock'`

- [ ] **Step 3: Write the implementation**

Create `minimax_h3_audio_lock.py`:

```python
"""Lock reference audio into a MiniMax H3 AV latent.

Replaces the audio member of the nested AV latent with the VAE-encoded
reference and attaches a nested noise_mask (video=1, audio=1-lock_strength).
comfy/samplers.py:1295-1312 unbinds nested denoise masks natively, so any
stock sampler re-imposes the reference audio every step: the audio passes
through sampling bit-exact while the video denoises in temporal sync with it
(target audio/video rows share the packed layout's cursor origin).

For multi-pass workflows, re-apply this node after each latent upscale —
the mask is rebuilt to the new video shape and the reference re-imposed.
"""
import torch

import comfy.nested_tensor

try:
    from .minimax_h3_shared import AUDIO_LATENT_FPS, DEFAULT_AUDIO_SR, fit_waveform, fit_audio_latent
except ImportError:  # direct import in unit tests
    from minimax_h3_shared import AUDIO_LATENT_FPS, DEFAULT_AUDIO_SR, fit_waveform, fit_audio_latent


class SyntaxMiniMaxH3AudioLock:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "audio": ("AUDIO",),
                "audio_vae": ("VAE",),
            },
            "optional": {
                "lock_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                            "tooltip": "1.0 = audio frozen (pure pass-through); lower lets the model partially regenerate it"}),
                "fit": (["trim_pad", "error_on_mismatch"], {"default": "trim_pad"}),
            },
        }

    RETURN_TYPES = ("LATENT", "AUDIO")
    RETURN_NAMES = ("latent", "fitted_audio")
    FUNCTION = "lock"
    CATEGORY = "SyntaxNodes/MiniMaxH3"
    DESCRIPTION = ("Splice reference audio into an H3 AV latent and freeze it through "
                   "sampling via a nested noise mask. fitted_audio is the trimmed/padded "
                   "original waveform, handy for the final mux.")

    def lock(self, latent, audio, audio_vae, lock_strength=1.0, fit="trim_pad"):
        samples = latent["samples"]
        if not getattr(samples, "is_nested", False):
            raise ValueError("SyntaxMiniMaxH3AudioLock expects a MiniMax H3 AV latent "
                             "(nested video+audio); got a plain tensor")
        members = samples.unbind()
        video, audio_lat = members[0], members[1]
        audio_t = audio_lat.shape[-1]

        vae_sr = getattr(audio_vae, "audio_sample_rate", DEFAULT_AUDIO_SR)
        target_samples = int(round(audio_t / AUDIO_LATENT_FPS * vae_sr))
        waveform = fit_waveform(audio["waveform"], audio["sample_rate"], vae_sr,
                                target_samples, fit=fit)

        z = audio_vae.encode(waveform[:1].movedim(1, -1))  # [1, 32, 2, T]
        z = fit_audio_latent(z, audio_t).to(device=audio_lat.device, dtype=audio_lat.dtype)
        if z.shape[-1] != audio_t:
            raise ValueError(f"audio latent is {z.shape[-1]} frames, expected {audio_t}")

        out = dict(latent)  # shallow copy keeps unrelated keys (batch_index, ...)
        out["samples"] = comfy.nested_tensor.NestedTensor((video, z))
        out["noise_mask"] = comfy.nested_tensor.NestedTensor((
            torch.ones_like(video, dtype=torch.float32),
            torch.full_like(audio_lat, 1.0 - lock_strength, dtype=torch.float32),
        ))
        return (out, {"waveform": waveform, "sample_rate": vae_sr})
```

- [ ] **Step 4: Register the node**

In `__init__.py`, insert into `_NODE_SPECS` directly after the `idv2v_prep_nodes` entry (currently ends line 62):

```python
    ("minimax_h3_audio_lock", [("SyntaxMiniMaxH3AudioLock", "SyntaxMiniMaxH3AudioLock", "MiniMax H3 Audio Lock (Syntax)")]),
```

- [ ] **Step 5: Run test to verify it passes**

Run: `& "G:\comfyui build\venv\Scripts\python.exe" "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes\tests\test_audio_lock.py"`
Expected: `test_audio_lock: ALL PASS`

- [ ] **Step 6: Commit (local only)**

```powershell
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" add minimax_h3_audio_lock.py tests/test_audio_lock.py __init__.py
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" commit -m "feat: SyntaxMiniMaxH3AudioLock - nested noise_mask audio pass-through"
```

Note: `__init__.py` had pre-existing uncommitted edits; this commit intentionally includes them alongside the new entry only if the user confirms — otherwise use `git add -p __init__.py` and stage only the new `_NODE_SPECS` line's hunk.

---

## Task 3: T1 — API roundtrip test (audio survives 2 sampling steps bit-exact)

**Files:**
- Create: `tests\api\t1_audio_roundtrip.py`

Requires the local ComfyUI to be running (it is normally open on this machine) and **restarted after Task 2** so the new node registers.

- [ ] **Step 1: Verify server + node registration**

Run:
```powershell
& "G:\comfyui build\venv\Scripts\python.exe" -c "import json,urllib.request; d=json.load(urllib.request.urlopen('http://127.0.0.1:8188/object_info/SyntaxMiniMaxH3AudioLock', timeout=10)); print(list(d.keys()))"
```
Expected: `['SyntaxMiniMaxH3AudioLock']`. If HTTP 404 → ask the user to restart ComfyUI (new node not loaded yet). If connection refused → ask the user to start ComfyUI.

- [ ] **Step 2: Write the test script**

Create `tests\api\t1_audio_roundtrip.py`:

```python
"""T1: lock reference audio, sample 2 steps, decode - output must equal the
pure VAE encode/decode roundtrip of the same audio. Run with ComfyUI up:
& "G:\comfyui build\venv\Scripts\python.exe" tests\api\t1_audio_roundtrip.py
"""
import glob
import json
import os
import time
import urllib.request
import uuid

import torch
import torchaudio

SERVER = "http://127.0.0.1:8188"
INPUT_DIR = r"G:\comfyui build\ComfyUI\input"
OUTPUT_DIR = r"G:\comfyui build\ComfyUI\output"
SRC_AUDIO = r"G:\cloudcomf\mv_work\test2s.mp3"
REF_NAME = "syntax_t1_ref.wav"

# length 39 frames (17*2+5) at 24fps = 1.625s -> audio_t = 65 -> 52000 samples @32k
DUR_S = 39 / 24.0

def prep_ref():
    w, sr = torchaudio.load(SRC_AUDIO)
    if w.shape[0] == 1:
        w = w.repeat(2, 1)
    w = torchaudio.functional.resample(w, sr, 32000)[:, : int(round(DUR_S * 32000))]
    torchaudio.save(os.path.join(INPUT_DIR, REF_NAME), w, 32000)

WF = {
    "u": {"class_type": "UNETLoader", "inputs": {
        "unet_name": "minimax_h3_fl2va_pruned_fp8_scaled.safetensors", "weight_dtype": "default"}},
    "c": {"class_type": "CLIPLoader", "inputs": {
        "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
    "vv": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
    "va": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
    "aud": {"class_type": "LoadAudio", "inputs": {"audio": REF_NAME}},
    "i2v": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
        "clip": ["c", 0], "vae": ["vv", 0], "prompt": "a person talks in a kitchen",
        "width": 768, "height": 448, "length": 39}},
    "lock": {"class_type": "SyntaxMiniMaxH3AudioLock", "inputs": {
        "latent": ["i2v", 1], "audio": ["aud", 0], "audio_vae": ["va", 0],
        "lock_strength": 1.0, "fit": "trim_pad"}},
    "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 7}},
    "guider": {"class_type": "BasicGuider", "inputs": {"model": ["u", 0], "conditioning": ["i2v", 0]}},
    "samp": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
    "sched": {"class_type": "BasicScheduler", "inputs": {
        "model": ["u", 0], "scheduler": "simple", "steps": 2, "denoise": 1.0}},
    "run": {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["samp", 0],
        "sigmas": ["sched", 0], "latent_image": ["lock", 0]}},
    "dec_locked": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["run", 0], "vae": ["va", 0]}},
    "save_locked": {"class_type": "SaveAudio", "inputs": {
        "audio": ["dec_locked", 0], "filename_prefix": "syntax_tests/t1_locked"}},
    # reference branch: pure encode->decode roundtrip, no sampling
    "enc_rt": {"class_type": "VAEEncodeAudio", "inputs": {"audio": ["aud", 0], "vae": ["va", 0]}},
    "dec_rt": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["enc_rt", 0], "vae": ["va", 0]}},
    "save_rt": {"class_type": "SaveAudio", "inputs": {
        "audio": ["dec_rt", 0], "filename_prefix": "syntax_tests/t1_roundtrip"}},
}

def submit_and_wait(wf, timeout=600):
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(SERVER + "/prompt", data=body,
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=30))
    pid = r["prompt_id"]
    print("prompt_id:", pid)
    t0 = time.time()
    while time.time() - t0 < timeout:
        hist = json.load(urllib.request.urlopen(f"{SERVER}/history/{pid}", timeout=30))
        if pid in hist:
            status = hist[pid].get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(json.dumps(status, indent=1)[:4000])
            if status.get("completed"):
                return hist[pid]
        time.sleep(2)
    raise TimeoutError("workflow did not finish")

def newest(prefix):
    files = glob.glob(os.path.join(OUTPUT_DIR, "syntax_tests", prefix + "*.flac"))
    assert files, f"no output files for {prefix}"
    return max(files, key=os.path.getmtime)

if __name__ == "__main__":
    prep_ref()
    submit_and_wait(WF)
    a, _ = torchaudio.load(newest("t1_locked"))
    b, _ = torchaudio.load(newest("t1_roundtrip"))
    n = min(a.shape[-1], b.shape[-1])
    diff = (a[..., :n] - b[..., :n]).abs().max().item()
    print(f"locked vs roundtrip: {a.shape[-1]} vs {b.shape[-1]} samples, max|diff|={diff:.2e}")
    assert diff < 1e-6, "locked audio does not match VAE roundtrip - mask not holding"
    print("T1 PASS: reference audio passed through sampling bit-exact")
```

- [ ] **Step 3: Run T1**

Run: `& "G:\comfyui build\venv\Scripts\python.exe" "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes\tests\api\t1_audio_roundtrip.py"`
Expected: `T1 PASS: reference audio passed through sampling bit-exact`

Debugging notes if it fails:
- Error mentioning shapes in `reshape_mask` → the mask members must exactly match latent member shapes (they do by construction; check the latent actually reached the node nested).
- `max|diff|` large (~audio is generated) → the mask was dropped: confirm `noise_mask` key survives into `SamplerCustomAdvanced` (it reads it from the latent dict).
- `VAEEncodeAudio` erroring on sample rate → the prep resamples to 32 kHz already; check the audio VAE loaded is the fp32 audio VAE.

- [ ] **Step 4: Commit (local only)**

```powershell
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" add tests/api/t1_audio_roundtrip.py
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" commit -m "test: T1 audio-lock roundtrip via headless API"
```

---

## Task 4: T2 — audio survives the full 3-pass pipeline

**Files:**
- Create: `tests\api\t2_three_pass.py`

- [ ] **Step 1: Write the test script**

Create `tests\api\t2_three_pass.py`. Reuses T1's helpers via import; the graph mirrors `minimax_3pass.json` (pass 1: SamplerCustomAdvanced 25 steps; pass 2: upscale 1.5× + KSamplerAdvanced from step 5; pass 3: upscale 1.5× + KSamplerAdvanced from step 15), with the lock re-applied after each upscale:

```python
"""T2: full 3-pass with re-applied audio lock. ~ several minutes on the 4090.
& "G:\comfyui build\venv\Scripts\python.exe" tests\api\t2_three_pass.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torchaudio

from t1_audio_roundtrip import (SERVER, prep_ref, submit_and_wait, newest,
                                REF_NAME, WF as T1)

PROMPT = "a person talks in a kitchen, warm morning light"

WF = {k: dict(v) for k, v in T1.items() if k in ("u", "c", "vv", "va", "aud")}
WF.update({
    "i2v1": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
        "clip": ["c", 0], "vae": ["vv", 0], "prompt": PROMPT,
        "width": 768, "height": 448, "length": 39}},
    "neg1": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["i2v1", 0]}},
    "lock1": {"class_type": "SyntaxMiniMaxH3AudioLock", "inputs": {
        "latent": ["i2v1", 1], "audio": ["aud", 0], "audio_vae": ["va", 0],
        "lock_strength": 1.0, "fit": "trim_pad"}},
    "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 7}},
    "guider": {"class_type": "BasicGuider", "inputs": {"model": ["u", 0], "conditioning": ["i2v1", 0]}},
    "samp": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
    "sched": {"class_type": "BasicScheduler", "inputs": {
        "model": ["u", 0], "scheduler": "simple", "steps": 25, "denoise": 1.0}},
    "p1": {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["samp", 0],
        "sigmas": ["sched", 0], "latent_image": ["lock1", 0]}},
    # pass 2
    "up1": {"class_type": "MiniMaxH3VideoLatentUpscale", "inputs": {
        "samples": ["p1", 0], "positive": ["i2v1", 0], "negative": ["neg1", 0],
        "scale_by": 1.5, "upscale_method": "bislerp"}},
    "i2v2": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
        "clip": ["c", 0], "vae": ["vv", 0], "prompt": PROMPT,
        "width": ["up1", 3], "height": ["up1", 4], "length": 39}},
    "neg2": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["i2v2", 0]}},
    "lock2": {"class_type": "SyntaxMiniMaxH3AudioLock", "inputs": {
        "latent": ["up1", 0], "audio": ["aud", 0], "audio_vae": ["va", 0],
        "lock_strength": 1.0, "fit": "trim_pad"}},
    "p2": {"class_type": "KSamplerAdvanced", "inputs": {
        "model": ["u", 0], "add_noise": "enable", "noise_seed": 7, "steps": 25, "cfg": 1.0,
        "sampler_name": "res_multistep", "scheduler": "simple",
        "positive": ["i2v2", 0], "negative": ["neg2", 0], "latent_image": ["lock2", 0],
        "start_at_step": 5, "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
    # pass 3
    "up2": {"class_type": "MiniMaxH3VideoLatentUpscale", "inputs": {
        "samples": ["p2", 0], "positive": ["i2v2", 0], "negative": ["neg2", 0],
        "scale_by": 1.5, "upscale_method": "bislerp"}},
    "i2v3": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
        "clip": ["c", 0], "vae": ["vv", 0], "prompt": PROMPT,
        "width": ["up2", 3], "height": ["up2", 4], "length": 39}},
    "neg3": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["i2v3", 0]}},
    "lock3": {"class_type": "SyntaxMiniMaxH3AudioLock", "inputs": {
        "latent": ["up2", 0], "audio": ["aud", 0], "audio_vae": ["va", 0],
        "lock_strength": 1.0, "fit": "trim_pad"}},
    "p3": {"class_type": "KSamplerAdvanced", "inputs": {
        "model": ["u", 0], "add_noise": "enable", "noise_seed": 7, "steps": 25, "cfg": 1.0,
        "sampler_name": "res_multistep", "scheduler": "simple",
        "positive": ["i2v3", 0], "negative": ["neg3", 0], "latent_image": ["lock3", 0],
        "start_at_step": 15, "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
    # outputs
    "dec_a": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["p3", 0], "vae": ["va", 0]}},
    "save_a": {"class_type": "SaveAudio", "inputs": {
        "audio": ["dec_a", 0], "filename_prefix": "syntax_tests/t2_locked"}},
    "dec_v": {"class_type": "VAEDecode", "inputs": {"samples": ["p3", 0], "vae": ["vv", 0]}},
    "vid": {"class_type": "CreateVideo", "inputs": {"images": ["dec_v", 0], "audio": ["dec_a", 0], "fps": 24.0}},
    "save_v": {"class_type": "SaveVideo", "inputs": {
        "video": ["vid", 0], "filename_prefix": "syntax_tests/t2_video", "format": "mp4", "codec": "h264"}},
    # roundtrip reference branch (identical to T1's)
    "enc_rt": {"class_type": "VAEEncodeAudio", "inputs": {"audio": ["aud", 0], "vae": ["va", 0]}},
    "dec_rt": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["enc_rt", 0], "vae": ["va", 0]}},
    "save_rt": {"class_type": "SaveAudio", "inputs": {
        "audio": ["dec_rt", 0], "filename_prefix": "syntax_tests/t2_roundtrip"}},
})

if __name__ == "__main__":
    prep_ref()
    submit_and_wait(WF, timeout=3600)
    a, _ = torchaudio.load(newest("t2_locked"))
    b, _ = torchaudio.load(newest("t2_roundtrip"))
    n = min(a.shape[-1], b.shape[-1])
    diff = (a[..., :n] - b[..., :n]).abs().max().item()
    print(f"3-pass locked vs roundtrip: max|diff|={diff:.2e}")
    assert diff < 1e-6, "audio drifted across passes - a lock/mask is being dropped"
    print("T2 PASS: audio survived all three passes; check syntax_tests/t2_video mp4 visually")
```

- [ ] **Step 2: Run T2**

Run: `& "G:\comfyui build\venv\Scripts\python.exe" "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes\tests\api\t2_three_pass.py"`
Expected: `T2 PASS: audio survived all three passes` (several minutes of GPU time). Then open `G:\comfyui build\ComfyUI\output\syntax_tests\t2_video*.mp4` — video should be coherent (not noise, not frozen).

- [ ] **Step 3: Commit (local only)**

```powershell
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" add tests/api/t2_three_pass.py
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" commit -m "test: T2 audio lock survives full 3-pass pipeline"
```

---

## Task 5: T3 — sync-quality experiment (user judges)

**Files:**
- Create: `tests\api\t3_sync_variants.py`

- [ ] **Step 1: Write the variant runner**

Create `tests\api\t3_sync_variants.py` — three full runs of the T2 graph on a real lyric segment, varying the audio-timestep labeling:

```python
"""T3: sync-quality variants on a real lyric segment. Produces three mp4s for
side-by-side judging; sync quality is a human call, not an assert.
& "G:\comfyui build\venv\Scripts\python.exe" tests\api\t3_sync_variants.py <lyric_audio.wav>

Variants:
  baseline  - model defaults (no SigmaShift node)
  shift3    - MiniMaxH3SigmaShift video=12 audio=3 (explicit defaults, control)
  shift12   - MiniMaxH3SigmaShift video=12 audio=12: the inpaint blend injects
              reference audio noised on the VIDEO sigma schedule, so matching
              shifts makes the DiT's assumed audio noise level agree with what
              the mask blend actually injected (label-consistent variant).
"""
import copy
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t1_audio_roundtrip import INPUT_DIR, submit_and_wait
from t2_three_pass import WF as T2

LYRIC = sys.argv[1] if len(sys.argv) > 1 else r"G:\cloudcomf\mv_work\test2s.mp3"
PROMPT = ("A woman sings directly to camera in a warm kitchen, close-up, "
          "her lips follow the vocal line, natural handheld motion.")

def variant(name, shift_audio=None):
    wf = copy.deepcopy(T2)
    shutil.copy(LYRIC, os.path.join(INPUT_DIR, "syntax_t3_ref" + os.path.splitext(LYRIC)[1]))
    wf["aud"]["inputs"]["audio"] = "syntax_t3_ref" + os.path.splitext(LYRIC)[1]
    for k in ("i2v1", "i2v2", "i2v3"):
        wf[k]["inputs"]["prompt"] = PROMPT
    if shift_audio is not None:
        wf["shift"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {
            "model": ["u", 0], "shift_video": 12.0, "shift_audio": float(shift_audio)}}
        for k in ("guider", "p2", "p3", "sched"):
            wf[k]["inputs"]["model"] = ["shift", 0]
    wf["save_v"]["inputs"]["filename_prefix"] = f"syntax_tests/t3_{name}"
    for drop in ("save_a", "enc_rt", "dec_rt", "save_rt"):
        wf.pop(drop, None)
    print(f"--- running variant {name}")
    submit_and_wait(wf, timeout=3600)

if __name__ == "__main__":
    variant("baseline")
    variant("shift3", shift_audio=3)
    variant("shift12", shift_audio=12)
    print("T3 done: compare syntax_tests/t3_baseline / t3_shift3 / t3_shift12 mp4s")
```

- [ ] **Step 2: Run with a real lyric segment and have the user judge**

Run: `& "G:\comfyui build\venv\Scripts\python.exe" "...\tests\api\t3_sync_variants.py" "G:\cloudcomf\mv_work\<lyric segment>.wav"`
Expected: three mp4s under `output\syntax_tests\`. **Stop and ask the user** which variant syncs best; record the winner in the spec's §5 table as the recommended default.

- [ ] **Step 3: Commit (local only)**

```powershell
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" add tests/api/t3_sync_variants.py
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" commit -m "test: T3 audio-lock sync variants (baseline/shift3/shift12)"
```

**Phase 1 complete** — AudioLock is usable in production workflows from here.

---

## Task 6: Carrier-trick layout unit test (no GPU)

Validates the spec's core claim directly against core's `PackedLayout` before writing the context node.

**Files:**
- Create: `tests\test_carrier_layout.py`

- [ ] **Step 1: Write the test**

Create `tests\test_carrier_layout.py`:

```python
"""Prove the carrier trick against core's PackedLayout (no GPU, no server).
Run: & "G:\comfyui build\venv\Scripts\python.exe" tests\test_carrier_layout.py
"""
import os
import sys

_PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PACK)
sys.path.insert(0, r"G:\comfyui build\ComfyUI")

import torch
from comfy.ldm.minimax.model import PackedLayout

from minimax_h3_shared import build_carrier_blocks


def segments_kinds(layout):
    return [k for _, _, k in layout.segments]


def test_carriers_are_invisible_to_layout():
    kfs = [{"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 28, 48)}]
    carriers = build_carrier_blocks(kfs, latent_h=28, latent_w=48)
    ctx = {"kind": "video", "latent_t": 7, "latent_h": 28, "latent_w": 48,
           "ref_audio_t": 0, "latent": None, "audio_latent": None}

    base = PackedLayout(10, 7, 28, 48, 65, keyframes=kfs, frame_count=124)
    combo = PackedLayout(10, 7, 28, 48, 65, keyframes=kfs,
                         refs=carriers + [ctx], frame_count=124)
    # carriers add nothing; the context ref adds exactly one ref_img segment
    assert segments_kinds(base) == ["text", "cond", "audio", "video"]
    assert segments_kinds(combo) == ["text", "cond", "ref_img", "audio", "video"]

    # row accounting: keyframe cond rows sized from the target grid,
    # context rows = latent_t * its own frame grid
    segs = {k: (b - a) for a, b, k in combo.segments}
    frame_rows = (28 // 2) * (48 // 2)
    assert segs["cond"] == frame_rows
    assert segs["ref_img"] == 7 * frame_rows
    assert segs["audio"] == 65 * 2

    # consumption-order contract with model_base.py:2090-2098:
    # cond_video_latents := [r["latent"] for r in refs] == [kf latent, ctx latent]
    harvested = [r["latent"] for r in (carriers + [ctx]) if r.get("latent") is not None]
    assert harvested[0] is kfs[0]["latent"], "keyframe latent must be first (cond rows fill first)"


def test_carrier_with_audio_refs():
    kfs = [{"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 28, 48)}]
    carriers = build_carrier_blocks(kfs, 28, 48)
    va = {"kind": "video_audio", "latent_t": 7, "latent_h": 28, "latent_w": 48,
          "ref_audio_t": 37, "latent": None, "audio_latent": None}
    ra = {"kind": "audio", "ref_audio_t": 65, "audio_latent": None}
    layout = PackedLayout(10, 7, 28, 48, 65, keyframes=kfs,
                          refs=carriers + [va, ra], frame_count=124)
    kinds = segments_kinds(layout)
    assert kinds == ["text", "cond", "ref_audio", "ref_img", "ref_audio", "audio", "video"]
    segs = [(b - a, k) for a, b, k in layout.segments]
    assert (37 * 2, "ref_audio") in segs and (65 * 2, "ref_audio") in segs


if __name__ == "__main__":
    test_carriers_are_invisible_to_layout()
    test_carrier_with_audio_refs()
    print("test_carrier_layout: ALL PASS")
```

- [ ] **Step 2: Run it**

Run: `& "G:\comfyui build\venv\Scripts\python.exe" "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes\tests\test_carrier_layout.py"`
Expected: `test_carrier_layout: ALL PASS`. If `comfy.ldm.minimax.model` import drags in something that needs the app, report back — the fallback is asserting on a vendored copy of the segment logic, but try the direct import first.

- [ ] **Step 3: Commit (local only)**

```powershell
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" add tests/test_carrier_layout.py
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" commit -m "test: prove carrier blocks are invisible to core PackedLayout"
```

---

## Task 7: `SyntaxMiniMaxH3ContextToVideo` node

**Files:**
- Create: `minimax_h3_context.py`
- Modify: `__init__.py` (one more `_NODE_SPECS` entry)

- [ ] **Step 1: Write the implementation**

Create `minimax_h3_context.py`:

```python
"""Combined fl2va + ref2va conditioning for MiniMax H3.

Gives the multi-cut system shot-to-shot memory: first/last-frame keyframe
anchors PLUS previous-shot context frames (last 22 frames — 22 % 17 == 5, so
they pass the H3 ref-video grid untrimmed) and optional audio references, in
one conditioning. Core cannot combine minimax_keyframes with minimax_refs
(model_base.py:2098 overwrites cond_video_latents); carrier ref blocks
restore the keyframe latents in consumption order. With no context/ref
inputs this degrades to core fl2va exactly.

Prompting: reference the context as <Video 1>, its soundtrack / standalone
audio as <Audio j>, keyframes appear as <Picture i> — same contract as core
MiniMaxH3ReferenceToVideo.
"""
import math

try:
    from .minimax_h3_shared import FPS, front_trim_to_grid, build_carrier_blocks
except ImportError:
    from minimax_h3_shared import FPS, front_trim_to_grid, build_carrier_blocks


class SyntaxMiniMaxH3ContextToVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "audio_vae": ("VAE",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "width": ("INT", {"default": 1344, "min": 32, "max": 8192, "step": 32}),
                "height": ("INT", {"default": 768, "min": 32, "max": 8192, "step": 32}),
                "length": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 17}),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "context_frames": ("IMAGE", {"tooltip": "Previous shot's tail; kept from the END, trimmed to the 17k+5 grid (22 frames pass untouched)"}),
                "context_audio": ("AUDIO", {"tooltip": "Soundtrack aligned with context_frames"}),
                "ref_audio": ("AUDIO",),
                "context_size": (["match", "max"], {"default": "match",
                    "tooltip": "'match' downscales context toward the generation's pixel area (cheaper); 'max' keeps the 768-short-edge ref canvas"}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "latent")
    FUNCTION = "build"
    CATEGORY = "SyntaxNodes/MiniMaxH3"

    def build(self, clip, vae, audio_vae, prompt, width, height, length,
              first_frame=None, last_frame=None, context_frames=None,
              context_audio=None, ref_audio=None, context_size="match"):
        # Lazy: inside ComfyUI these are already loaded; importing at module
        # top would boot the whole app during unit test collection.
        import comfy_extras.nodes_minimax_h3 as h3
        import node_helpers

        if context_audio is not None and context_frames is None:
            raise ValueError("context_audio requires context_frames (it is the previous shot's soundtrack)")

        latent, frame_count = h3._empty_av_latent(width, height, length)
        encode_ref_audio = h3.MiniMaxH3ReferenceToVideo._encode_ref_audio

        # keyframes: mirrors core fl2va exactly (nodes_minimax_h3.py:128-146)
        keyframes, kf_images = [], []
        if first_frame is not None:
            img = h3._resize(first_frame[:1], width, height, "disabled")
            kf_images.append(img)
            keyframes.append({"resolved_frame_index": 0, "image": img})
        if last_frame is not None:
            img = h3._resize(last_frame[:1], width, height, "center")
            kf_images.append(img)
            keyframes.append({"resolved_frame_index": frame_count - 1, "image": img})

        ref_items, ref_blocks = [], []

        if context_frames is not None:
            vh, vw = context_frames.shape[1], context_frames.shape[2]
            cw, ch = h3.adapt_canvas(vw, vh)
            if vw * vh < cw * ch:  # downscale-only, like core ref videos
                cw = max(h3.CANVAS_MULTIPLE, round(vw / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
                ch = max(h3.CANVAS_MULTIPLE, round(vh / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
            if context_size == "match":
                scale = min(1.0, math.sqrt((width * height) / (cw * ch)))
                cw = max(h3.CANVAS_MULTIPLE, round(cw * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
                ch = max(h3.CANVAS_MULTIPLE, round(ch * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
            keep = front_trim_to_grid(context_frames.shape[0], max_frames=frame_count)
            if keep == 0:
                raise ValueError("MiniMax H3 context needs at least 5 frames (~0.2s at 24 fps)")
            if keep < context_frames.shape[0]:
                print(f"[SyntaxMiniMaxH3ContextToVideo] keeping last {keep} of "
                      f"{context_frames.shape[0]} context frames (17k+5 grid)")
            frames = h3._resize(context_frames[-keep:], cw, ch, "disabled")
            z = vae.encode(frames)
            audio_latent, ref_audio_t = (None, 0)
            if context_audio is not None:
                audio_latent, ref_audio_t = encode_ref_audio(audio_vae, context_audio)
                ref_items.append({"type": "audio"})  # <Audio j> label precedes its <Video k>
            sample_idx = list(range(0, frames.shape[0], FPS // 2))
            ref_items.append({"type": "video", "data": frames[sample_idx],
                              "timestamps": [i / 2.0 for i in range(len(sample_idx))]})
            ref_blocks.append({"kind": "video_audio" if ref_audio_t else "video",
                               "latent_t": z.shape[2], "latent_h": ch // 16, "latent_w": cw // 16,
                               "ref_audio_t": ref_audio_t, "latent": z, "audio_latent": audio_latent})

        if ref_audio is not None:
            audio_latent, ref_audio_t = encode_ref_audio(audio_vae, ref_audio)
            ref_items.append({"type": "audio"})
            ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t,
                               "audio_latent": audio_latent})

        # No refs -> exact core fl2va tokenization. With refs, keyframes are
        # presented as <Picture i> ref items - token-identical to the images=
        # path (comfy/text_encoders/minimax.py:153-179).
        if ref_blocks:
            items = [{"type": "image", "data": img} for img in kf_images] + ref_items
            tokens = clip.tokenize(prompt, minimax_ref_items=items)
        else:
            tokens = clip.tokenize(prompt, images=kf_images)
        cond = clip.encode_from_tokens_scheduled(tokens)

        values = {}
        if keyframes:
            for kf in keyframes:
                kf["latent"] = vae.encode(kf.pop("image"))
            values["minimax_keyframes"] = keyframes
            values["minimax_frame_count"] = frame_count
        if ref_blocks:
            carriers = build_carrier_blocks(keyframes, height // 16, width // 16) if keyframes else []
            values["minimax_refs"] = carriers + ref_blocks
        if values:
            cond = node_helpers.conditioning_set_values(cond, values)
        return (cond, latent)
```

- [ ] **Step 2: Register the node**

In `__init__.py`, add below the `minimax_h3_audio_lock` entry:

```python
    ("minimax_h3_context", [("SyntaxMiniMaxH3ContextToVideo", "SyntaxMiniMaxH3ContextToVideo", "MiniMax H3 Context to Video (Syntax)")]),
```

- [ ] **Step 3: Smoke-check the module parses and registers**

Run: `& "G:\comfyui build\venv\Scripts\python.exe" -c "import ast; ast.parse(open(r'G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes\minimax_h3_context.py', encoding='utf-8').read()); print('parse OK')"`
Expected: `parse OK` (full import happens inside ComfyUI; T4 covers runtime).

- [ ] **Step 4: Commit (local only)**

```powershell
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" add minimax_h3_context.py __init__.py
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" commit -m "feat: SyntaxMiniMaxH3ContextToVideo - fl2va + prev-shot refs via carriers"
```

---

## Task 8: T4 — two-shot context API test (2 steps, shapes only)

**Files:**
- Create: `tests\api\t4_context_smoke.py`

Restart ComfyUI first so the new node registers (verify via `/object_info/SyntaxMiniMaxH3ContextToVideo` as in Task 3 Step 1).

- [ ] **Step 1: Write the test script**

Create `tests\api\t4_context_smoke.py`:

```python
"""T4: shot A (t2va) -> take its last 22 decoded frames + last frame ->
shot B conditioned with first_frame anchor + 22-frame context + ref audio.
2 sampling steps each: validates the carrier trick end-to-end in the real
model forward (shape/row-count errors would throw here).
& "G:\comfyui build\venv\Scripts\python.exe" tests\api\t4_context_smoke.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t1_audio_roundtrip import REF_NAME, prep_ref, submit_and_wait

WF = {
    "u": {"class_type": "UNETLoader", "inputs": {
        "unet_name": "minimax_h3_fl2va_pruned_fp8_scaled.safetensors", "weight_dtype": "default"}},
    "c": {"class_type": "CLIPLoader", "inputs": {
        "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
    "vv": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
    "va": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
    "aud": {"class_type": "LoadAudio", "inputs": {"audio": REF_NAME}},
    # shot A: quick t2va
    "a_cond": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
        "clip": ["c", 0], "vae": ["vv", 0], "prompt": "a woman cooks in a kitchen",
        "width": 768, "height": 448, "length": 39}},
    "a_noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 11}},
    "a_guide": {"class_type": "BasicGuider", "inputs": {"model": ["u", 0], "conditioning": ["a_cond", 0]}},
    "samp": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
    "sched": {"class_type": "BasicScheduler", "inputs": {
        "model": ["u", 0], "scheduler": "simple", "steps": 2, "denoise": 1.0}},
    "a_run": {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["a_noise", 0], "guider": ["a_guide", 0], "sampler": ["samp", 0],
        "sigmas": ["sched", 0], "latent_image": ["a_cond", 1]}},
    "a_dec": {"class_type": "VAEDecode", "inputs": {"samples": ["a_run", 0], "vae": ["vv", 0]}},
    # context = last 22 frames of shot A (39 total -> index 17..38); anchor = last frame
    "ctx": {"class_type": "ImageFromBatch", "inputs": {"image": ["a_dec", 0], "batch_index": 17, "length": 22}},
    "anchor": {"class_type": "ImageFromBatch", "inputs": {"image": ["a_dec", 0], "batch_index": 38, "length": 1}},
    # shot B: the node under test (keyframe + context video + ref audio together)
    "b_cond": {"class_type": "SyntaxMiniMaxH3ContextToVideo", "inputs": {
        "clip": ["c", 0], "vae": ["vv", 0], "audio_vae": ["va", 0],
        "prompt": "Continuing from <Video 1>, the same woman turns to the window and sings <Audio 1>.",
        "width": 768, "height": 448, "length": 39,
        "first_frame": ["anchor", 0], "context_frames": ["ctx", 0],
        "ref_audio": ["aud", 0], "context_size": "match"}},
    "b_noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 12}},
    "b_guide": {"class_type": "BasicGuider", "inputs": {"model": ["u", 0], "conditioning": ["b_cond", 0]}},
    "b_run": {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["b_noise", 0], "guider": ["b_guide", 0], "sampler": ["samp", 0],
        "sigmas": ["sched", 0], "latent_image": ["b_cond", 1]}},
    "b_dec": {"class_type": "VAEDecode", "inputs": {"samples": ["b_run", 0], "vae": ["vv", 0]}},
    "b_vid": {"class_type": "CreateVideo", "inputs": {"images": ["b_dec", 0], "fps": 24.0}},
    "b_save": {"class_type": "SaveVideo", "inputs": {
        "video": ["b_vid", 0], "filename_prefix": "syntax_tests/t4_shotB", "format": "mp4", "codec": "h264"}},
}

if __name__ == "__main__":
    prep_ref()
    submit_and_wait(WF, timeout=1800)
    print("T4 PASS: keyframe + 22-frame context + ref audio sampled without shape errors")
```

- [ ] **Step 2: Run T4**

Run: `& "G:\comfyui build\venv\Scripts\python.exe" "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes\tests\api\t4_context_smoke.py"`
Expected: `T4 PASS`. Failure modes:
- Row-count/shape mismatch inside `_forward` → carrier ordering is wrong; re-check `minimax_refs` list order (carriers first) against Task 6's consumption-order assert.
- Tokenizer error on `minimax_ref_items` → the video item needs ≥2 sampled frames (22 frames at 12-frame stride gives exactly 2 — do not shrink context below 22 in this test).

- [ ] **Step 3: Commit (local only)**

```powershell
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" add tests/api/t4_context_smoke.py
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" commit -m "test: T4 two-shot context conditioning smoke via headless API"
```

---

## Task 9: T5 — continuity A/B (full quality, user judges)

**Files:**
- Create: `tests\api\t5_continuity_ab.py`

- [ ] **Step 1: Write the A/B runner**

Create `tests\api\t5_continuity_ab.py` — same two-shot graph as T4 but 25 steps, run twice: shot B **with** context (`context_frames` wired) and **without** (input removed, `<Video 1>` reference stripped from the prompt), same seeds:

```python
"""T5: continuity A/B - shot B with vs without 22-frame context, 25 steps.
& "G:\comfyui build\venv\Scripts\python.exe" tests\api\t5_continuity_ab.py
"""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t1_audio_roundtrip import prep_ref, submit_and_wait
from t4_context_smoke import WF as T4

def run(name, with_context):
    wf = copy.deepcopy(T4)
    wf["sched"]["inputs"]["steps"] = 25
    if not with_context:
        del wf["b_cond"]["inputs"]["context_frames"]
        wf["b_cond"]["inputs"]["prompt"] = "The same woman turns to the window and sings <Audio 1>."
    wf["b_save"]["inputs"]["filename_prefix"] = f"syntax_tests/t5_{name}"
    print(f"--- running {name}")
    submit_and_wait(wf, timeout=3600)

if __name__ == "__main__":
    prep_ref()
    run("with_context", True)
    run("no_context", False)
    print("T5 done: compare syntax_tests/t5_with_context vs t5_no_context")
```

- [ ] **Step 2: Run and have the user judge**

Run it; **stop and ask the user** to compare the two mp4s for wardrobe/lighting/motion continuity against shot A. Record the verdict.

- [ ] **Step 3: Commit (local only)**

```powershell
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" add tests/api/t5_continuity_ab.py
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" commit -m "test: T5 shot-continuity A/B with vs without 22-frame context"
```

---

## Task 10: T6 — Spectrum wrapper compatibility

**Files:**
- Create: `tests\api\t6_spectrum_compat.py`

- [ ] **Step 1: Write the test script**

Create `tests\api\t6_spectrum_compat.py` — the T4 graph with shot B's guider fed by the Spectrum-wrapped model (mirrors workflow nodes 143/144 settings), 4 steps:

```python
"""T6: carrier blocks + SolAttn/Spectrum wrapper coexistence, 4 steps.
& "G:\comfyui build\venv\Scripts\python.exe" tests\api\t6_spectrum_compat.py
"""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t1_audio_roundtrip import prep_ref, submit_and_wait
from t4_context_smoke import WF as T4

WF = copy.deepcopy(T4)
WF["sched"]["inputs"]["steps"] = 4
WF["sol"] = {"class_type": "SolAttnPatch", "inputs": {
    "model": ["u", 0], "scale": 1.3, "floor": 0.2, "ceil": 0.9, "max_rows": 4096,
    "enabled": True, "mode": "exact_kv_and_rows", "debug": False,
    "layout": "2d_frame", "per_head": False, "log_stats": False, "notes": ""}}
WF["spec"] = {"class_type": "SpectrumApplyMiniMaxH3", "inputs": {
    "model": ["sol", 0], "enabled": True, "threshold": 0.5, "interval": 4,
    "tolerance": 0.1, "min_actual": 2, "blend": 0.75, "warmup": 5,
    "cooldown": 1, "history": 8, "verbose": False, "offload": "system_ram"}}
WF["b_guide"]["inputs"]["model"] = ["spec", 0]
WF["b_save"]["inputs"]["filename_prefix"] = "syntax_tests/t6_spectrum"

if __name__ == "__main__":
    prep_ref()
    submit_and_wait(WF, timeout=1800)
    print("T6 PASS: Spectrum wrapper + carrier blocks coexist")
```

**Note:** the SolAttnPatch/SpectrumApplyMiniMaxH3 input NAMES above are inferred from widget order in `minimax_3pass.json` — before running, fetch the real names with:
```powershell
& "G:\comfyui build\venv\Scripts\python.exe" -c "import json,urllib.request; d=json.load(urllib.request.urlopen('http://127.0.0.1:8188/object_info/SpectrumApplyMiniMaxH3')); print(json.dumps(d['SpectrumApplyMiniMaxH3']['input'], indent=1))"
```
(and the same for `SolAttnPatch`) and correct the input dicts to match.

- [ ] **Step 2: Run T6**

Expected: `T6 PASS`. If the Spectrum pack's `topology_signature` chokes on the carrier kind, the fix belongs in OUR carrier fields (add whatever dim key it reads — it must not require core or Spectrum edits; Spectrum is also a local Syntax-authored pack, so a defensive `.get()` there is acceptable as a fallback, noted to the user first).

- [ ] **Step 3: Commit (local only)**

```powershell
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" add tests/api/t6_spectrum_compat.py
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" commit -m "test: T6 Spectrum wrapper compatibility with carrier blocks"
```

---

## Task 11: Wire into the production 3-pass workflow + docs

- [ ] **Step 1: Save an audio-locked 3-pass workflow variant**

Copy `G:\comfyui build\ComfyUI\user\default\workflows\minimax_3pass.json` to `minimax_3pass_audiolock.json` in the same folder. In the copy (JSON edit, UI-format): insert a `LoadAudio` node and three `SyntaxMiniMaxH3AudioLock` nodes — one between node 133's latent output and node 127's `latent_image` input, and one after each `MiniMaxH3VideoLatentUpscale` (168 → 139, 189 → 190), re-linking through the lock. Optionally swap nodes 133/184/191 to `SyntaxMiniMaxH3ContextToVideo` for context-aware shots. (This step is mechanical link editing; alternatively the user does it in the UI in ~2 minutes — ask which they prefer before scripting JSON surgery.)

- [ ] **Step 2: Update the spec's test table with T1–T6 outcomes**

Edit `docs/specs/2026-08-10-minimax-audio-lock-context-design.md` §5: record pass/fail and the T3 winning variant + T5 verdict.

- [ ] **Step 3: Final commit (local only)**

```powershell
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" add docs/specs/2026-08-10-minimax-audio-lock-context-design.md
git -C "G:\comfyui build\ComfyUI\custom_nodes\ComfyUI-SyntaxNodes" commit -m "docs: record T1-T6 outcomes in the audio-lock/context spec"
```

---

## Verification sweep (after all tasks)

1. `& "G:\comfyui build\venv\Scripts\python.exe" tests\test_shared.py` → ALL PASS
2. `... tests\test_audio_lock.py` → ALL PASS
3. `... tests\test_carrier_layout.py` → ALL PASS
4. T1/T2/T4/T6 scripts → PASS lines printed
5. `git -C <pack> log --oneline origin/main..HEAD` → only local commits, **nothing pushed** (`git status -sb` must NOT show ahead-pushed state; never run `git push`)
6. ComfyUI console on restart shows `[Syntax Nodes] Loaded N nodes` with N increased by 2 and no import-failure tracebacks for the two new modules
