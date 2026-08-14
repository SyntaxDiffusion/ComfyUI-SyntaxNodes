"""Morph smoke: build the graph, sample 2 steps, decode. Passes if it runs
without shape errors and writes a video. Visual mix quality is a human call.
& "G:\comfyui build\venv\Scripts\python.exe" tests\api\t_image_morph.py [imgA.png imgB.png]
"""
import json
import sys
import time
import urllib.request
import uuid

SERVER = "http://127.0.0.1:8188"
A = sys.argv[1] if len(sys.argv) > 1 else "example.png"
B = sys.argv[2] if len(sys.argv) > 2 else "example.png"

WF = {
    "u": {"class_type": "UNETLoader", "inputs": {
        "unet_name": "minimax_h3_fl2va_pruned_fp8_scaled.safetensors", "weight_dtype": "default"}},
    "lora": {"class_type": "LoraLoaderModelOnly", "inputs": {
        "model": ["u", 0],
        "lora_name": "minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy_resized_avg_rank_21_bf16.safetensors",
        "strength_model": 1.0}},
    "c": {"class_type": "CLIPLoader", "inputs": {
        "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
    "vv": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
    "ia": {"class_type": "LoadImage", "inputs": {"image": A}},
    "ib": {"class_type": "LoadImage", "inputs": {"image": B}},
    "morph": {"class_type": "SyntaxMiniMaxH3ImageMorph", "inputs": {
        "clip": ["c", 0], "vae": ["vv", 0], "image_a": ["ia", 0], "image_b": ["ib", 0],
        "width": 768, "height": 448, "length": 22, "waypoints": 3, "blend_curve": "ease",
        "prompt_a": "a single red flower, close up", "prompt_b": "a woman standing, close up"}},
    "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 777}},
    "guide": {"class_type": "BasicGuider", "inputs": {"model": ["lora", 0], "conditioning": ["morph", 0]}},
    "samp": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
    "sched": {"class_type": "BasicScheduler", "inputs": {
        "model": ["lora", 0], "scheduler": "beta", "steps": 2, "denoise": 1.0}},
    "run": {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["noise", 0], "guider": ["guide", 0], "sampler": ["samp", 0],
        "sigmas": ["sched", 0], "latent_image": ["morph", 1]}},
    "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["run", 0], "vae": ["vv", 0]}},
    "vid": {"class_type": "CreateVideo", "inputs": {"images": ["dec", 0], "fps": 24.0}},
    "save": {"class_type": "SaveVideo", "inputs": {
        "video": ["vid", 0], "filename_prefix": "syntax_tests/morph_smoke", "format": "mp4", "codec": "h264"}},
}


def submit_and_wait(wf, timeout=1800):
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(SERVER + "/prompt", data=body,
                                 headers={"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req, timeout=30))["prompt_id"]
    print("prompt_id:", pid)
    t0 = time.time()
    while time.time() - t0 < timeout:
        hist = json.load(urllib.request.urlopen(f"{SERVER}/history/{pid}", timeout=30))
        if pid in hist:
            status = hist[pid].get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(json.dumps(status, indent=1)[:4000])
            if status.get("completed"):
                return
        time.sleep(2)
    raise TimeoutError("workflow did not finish")


if __name__ == "__main__":
    submit_and_wait(WF)
    print("t_image_morph PASS: morph sampled + decoded without shape errors "
          "(check output/syntax_tests/morph_smoke*.mp4 for the mix)")
