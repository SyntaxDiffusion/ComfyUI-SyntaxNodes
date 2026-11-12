"""MiniMax H3-Image prompt travel smoke: Feedback Sampler and Prompt Travel
KSampler each run a short two-prompt travel and save the frames. Passes if both
sample and decode; reports peak VRAM. Frame quality is a human call.
& "G:\comfyui build\venv\Scripts\python.exe" tests\api\t_h3_image_travel.py [feedback|travel] [size]
"""
import json
import sys
import time
import urllib.request
import uuid

SERVER = "http://127.0.0.1:8188"
WHICH = sys.argv[1] if len(sys.argv) > 1 else "feedback"
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 1024

LOADERS = {
    "u": {"class_type": "UNETLoader", "inputs": {
        "unet_name": "minimax_h3_image_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
    "c": {"class_type": "CLIPLoader", "inputs": {
        "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
    "v": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_image_vae_fp16.safetensors"}},
}

FEEDBACK = {
    **LOADERS,
    "empty": {"class_type": "EmptyLatentImage", "inputs": {
        "width": SIZE, "height": SIZE, "batch_size": 1}},
    "run": {"class_type": "SyntaxFeedbackSampler", "inputs": {
        "model": ["u", 0], "clip": ["c", 0], "vae": ["v", 0], "latent_image": ["empty", 0],
        # steps 4 at denoise 0.66 re-noises each frame to sigma 0.8875 on the model's distilled
        # grid; lower starts (steps 6 / denoise 0.5) pile up clutter over a long loop
        "seed": 42, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
        "denoise": 1.0, "zoom_value": 0.01, "iterations": 8, "feedback_denoise": 0.66,
        "seed_variation": "increment", "angle": 0.0, "translation_x": 0.0, "translation_y": 0.0,
        "translation_z": 0.0, "rotation_3d_x": 0.0, "rotation_3d_y": 0.0, "rotation_3d_z": 0.0,
        "color_coherence": "None", "noise_amount": 0.0, "noise_type": "perlin",
        "sharpen_amount": 0.0, "contrast_boost": 1.0, "lumina_mode": False,
        "temporal_smoothing": 0.0, "cond_blend_strength": 0.0, "color_coherence_strength": 1.0,
        "prompt_schedule": '"0" :"a fennec fox girl with long wavy blonde hair in a sunlit meadow, anime illustration", '
                           '"7" :"a fennec fox girl with long wavy blonde hair in a neon city at night, anime illustration"',
    }},
    "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["run", 1], "vae": ["v", 0]}},
    "save": {"class_type": "SaveImage", "inputs": {
        "images": ["dec", 0], "filename_prefix": "syntax_tests/h3img_feedback"}},
}

TRAVEL = {
    **LOADERS,
    "run": {"class_type": "SyntaxPromptTravelKSampler", "inputs": {
        "model": ["u", 0], "clip": ["c", 0], "vae": ["v", 0],
        "prompts": "a fennec fox girl with long wavy blonde hair in a sunlit meadow, anime illustration | "
                   "a fennec fox girl with long wavy blonde hair in a neon city at night, anime illustration",
        "negative_prompt": "", "width": SIZE, "height": SIZE, "seed": 42, "steps": 6, "cfg": 1.0,
        "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
        "frames_per_transition": 6, "interpolation_mode": "slerp",
    }},
    "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["run", 0], "vae": ["v", 0]}},
    "save": {"class_type": "SaveImage", "inputs": {
        "images": ["dec", 0], "filename_prefix": "syntax_tests/h3img_travel"}},
}


def get(path):
    return json.load(urllib.request.urlopen(SERVER + path, timeout=30))


def submit_and_wait(wf, timeout=3600):
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(SERVER + "/prompt", data=body,
                                 headers={"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req, timeout=30))["prompt_id"]
    print("prompt_id:", pid)
    peak = 0
    t0 = time.time()
    while time.time() - t0 < timeout:
        dev = get("/system_stats")["devices"][0]
        peak = max(peak, dev["vram_total"] - dev["vram_free"])
        hist = get(f"/history/{pid}")
        if pid in hist:
            status = hist[pid].get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(json.dumps(status, indent=1)[:6000])
            if status.get("completed"):
                return peak, time.time() - t0
        time.sleep(1)
    raise TimeoutError("workflow did not finish")


if __name__ == "__main__":
    wf = FEEDBACK if WHICH == "feedback" else TRAVEL
    # extra args override sampler inputs: steps=3 feedback_denoise=0.5 tag=name
    for arg in sys.argv[3:]:
        key, value = arg.split("=", 1)
        if key == "tag":
            wf["save"]["inputs"]["filename_prefix"] += "_" + value
        else:
            wf["run"]["inputs"][key] = type(wf["run"]["inputs"][key])(value)
    peak, seconds = submit_and_wait(wf)
    print(f"t_h3_image_travel PASS ({WHICH}, {SIZE}px): {seconds:.0f}s, "
          f"peak VRAM {peak / 1024**3:.1f} GB")
