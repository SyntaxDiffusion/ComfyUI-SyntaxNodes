# SyntaxNodes - Image Processing Effects for ComfyUI

![SyntaxNodes Overview](examples/overview.png) <!-- Replace with path to your overview image -->

A collection of custom nodes for ComfyUI designed to apply various image processing effects, stylizations, and analyses.

## Featured: Feedback Sampler (Prompt Scheduled)

A Deforum-style feedback sampler with built-in batch prompt scheduling and **full 4D and 5D latent support** — it works with classic image models (SD1.5, SDXL, Flux — `[B,C,H,W]` latents) *and* temporal/video-style models like Qwen and Wan (`[B,C,T,H,W]` latents). Zoom, rotation, and translation transforms preserve the channel/time axis order on 5D latents, so video-model feedback loops don't scramble frames. Built on [Adam Pizurny's FeedbackSampler](https://github.com/pizurny/Comfyui-FeedbackSampler). [Full documentation below.](#feedback-sampler-prompt-scheduled)

![Feedback Sampler (Prompt Scheduled) example](examples/feedback_sampler_prompt_scheduled.gif)

## Features

This pack includes the following nodes:

**Stylization & Effects:**

*   [Voxel Block Effect](#voxel-block-effect)
*   [RGB Streak Effect](#rgb-streak-effect)
*   [Cyberpunk Window Effect](#cyberpunk-window-effect)
*   [Cyberpunk Magnify Effect](#cyberpunk-magnify-effect)
*   [Variable Line Width Effect](#variable-line-width-effect)
*   [Jigsaw Puzzle Effect](#jigsaw-puzzle-effect)
*   [Low Poly Image Processor](#low-poly-image-processor)
*   [Pointillism Effect](#pointillism-effect)
*   [Paper Craft Effect](#paper-craft-effect)
*   [Ghosting/Afterimage Effect](#ghostingafterimage-effect)
*   [Luminance-Based Lines](#luminance-based-lines)
*   Pixel Scatter Effect

**Analysis & Visualization:**

*   [Edge Tracing Animation](#edge-tracing-animation)
*   [Edge Measurement Overlay](#edge-measurement-overlay)
*   [Luminance Particle Effect](#luminance-particle-effect)
*   [Depth to LIDAR Effect](#depth-to-lidar-effect)
*   [Region Boundary Node](#region-boundary-node)

**3D Gaussian Splatting:**

*   [SHARP 3D Gaussian Splat](#sharp-3d-gaussian-splat)
*   [Preview 3D Gaussian Splat](#preview-3d-gaussian-splat)
*   [Preview Gaussian Splat Video](#preview-gaussian-splat-video)
*   [Load Gaussian Splat](#load-gaussian-splat)
*   [Save Gaussian Splat](#save-gaussian-splat)

**Sampling & Animation:**

*   [Feedback Sampler (Prompt Scheduled)](#feedback-sampler-prompt-scheduled) — prompt-scheduled feedback animation with 4D & 5D latent support
*   [Prompt Travel KSampler](#prompt-travel-ksampler)
*   [Style Travel Sampler (Syntax)](#style-travel-sampler-syntax) — fixed-seed per-frame video style transfer with multi-style travel
*   Conditioning Lerp (Syntax)
*   SD-CN Feedback Animation / SD-CN Feedback Animation (Audio Reactive)

**Utility & Synchronization:**

*   [Beat Sync](#beat-sync)
*   Beat Sync (Advanced)
*   Audio-Reactive Template
  

## Installation

1.  Navigate to your ComfyUI `custom_nodes` directory:
    *   `cd ComfyUI/custom_nodes/`
2.  Clone this repository:
    *   `git clone https://github.com/SyntaxDiffusion/ComfyUI-SyntaxNodes.git`
3.  Install the Python dependencies:
    *   `pip install -r ComfyUI-SyntaxNodes/requirements.txt`
4.  Restart ComfyUI.

*(to-do: Add instructions for installation via ComfyUI Manager.)*

## Nodes Reference

Below are details and examples for each node:

---

### Voxel Block Effect

Applies a 3D pixelated (voxel) effect to the image.

**Parameters:**
*   `image`: Input image.
*   `mask` (optional): Mask to limit the effect area.
*   `block_size`: Size of the voxel blocks.
*   `block_depth`: Depth simulation for the blocks.
*   `shading`: Amount of shading applied to simulate depth.

**Example:**
![Voxel Block Effect Example](examples/voxel_block_effect.png) <!-- Replace with path to your example image -->

---

### RGB Streak Effect

Creates horizontal glitch-like streaks based on pixel brightness in RGB channels.

**Parameters:**
*   `image`: Input image.
*   `streak_length`: Maximum length of the streaks.
*   `red_intensity`, `green_intensity`, `blue_intensity`: Multiplier for streak length based on channel brightness.
*   `threshold`: Luminance threshold below which pixels won't generate streaks.
*   `decay`: How quickly streaks fade with distance.

**Example:**
![RGB Streak Effect Example](examples/rgb_streak_effect.png) <!-- Replace with path to your example image -->

---

### Cyberpunk Window Effect

Overlays futuristic UI window elements onto detected edges or regions of interest.

**Parameters:**
*   `image`: Input image.
*   `custom_text`: Text to display within the windows.
*   `edge_threshold1`, `edge_threshold2`: Canny edge detection thresholds.
*   `min_window_size`: Minimum size for a detected window area.
*   `max_windows`: Maximum number of windows to draw.
*   `line_thickness`: Thickness of the window borders.
*   `glow_intensity`: Intensity of the outer glow effect (if any).
*   `text_size`: Size of the displayed text.
*   `preserve_background`: Whether to keep the original image visible (1) or use a black background (0).

**Example:**
![Cyberpunk Window Effect Example](examples/cyberpunk_window_effect.png) <!-- Replace with path to your example image -->

---

### Cyberpunk Magnify Effect

Creates magnified inset views ("detail windows") focusing on specific parts of the image, often highlighted by lines pointing to the original location.

**Parameters:**
*   `image`: Input image.
*   `edge_threshold1`, `edge_threshold2`: Canny edge detection thresholds (likely used to find points of interest).
*   `magnification`: Zoom factor for the detail windows.
*   `detail_size`: Size of the square detail windows.
*   `num_details`: Number of detail windows to generate.
*   `line_thickness`: Thickness of connecting lines and window borders.
*   `line_color`: Color of the connecting lines.

**Example:**
![Cyberpunk Magnify Effect Example](examples/cyberpunk_magnify_effect.png) <!-- Replace with path to your example image -->

---

### Variable Line Width Effect

Draws horizontal lines across the image, displacing them vertically based on image content and varying color along the line.

**Parameters:**
*   `images`: Input image(s).
*   `mask` (optional): Mask to limit effect area.
*   `line_spacing`: Vertical distance between lines.
*   `displacement_strength`: How much image content affects vertical line position.
*   `line_thickness`: Thickness of the lines.
*   `invert`: Invert the displacement effect.
*   `color_intensity`: How strongly image color influences line color.
*   `start_color_r/g/b`: Starting color components for the gradient.
*   `end_color_r/g/b`: Ending color components for the gradient.

**Example:**
![Variable Line Width Effect Example](examples/variable_line_width_effect.png) <!-- Replace with path to your example image -->

---

### Jigsaw Puzzle Effect

Transforms the image into a jigsaw puzzle grid, with options to remove pieces.

**Parameters:**
*   `image`: Input image.
*   `background` (optional): Image to use as background where pieces are removed.
*   `pieces`: Number of pieces along one dimension (total pieces = `pieces` * `pieces`).
*   `piece_size`: Size of each puzzle piece (may override `pieces` or work with it).
*   `num_remove`: Number of random pieces to remove.

**Example:**
![Jigsaw Puzzle Effect Example](examples/jigsaw_puzzle_effect.png) <!-- Replace with path to your example image -->

---

### Low Poly Image Processor

Converts the image into a stylized low-polygon representation using Delaunay triangulation.

**Parameters:**
*   `image`: Input image.
*   `num_points`: Number of initial points for triangulation.
*   `num_points_step`: Step related to point density or refinement.
*   `edge_points`: Number of points placed along detected edges.
*   `edge_points_step`: Step related to edge point density.

**Example:**
![Low Poly Image Processor Example](examples/low_poly_image_processor.png) <!-- Replace with path to your example image -->

---

### Pointillism Effect

Recreates the image using small dots of color, mimicking the Pointillist art style.

**Parameters:**
*   `image`: Input image.
*   `dot_radius`: Radius of the individual dots.
*   `dot_density`: Number of dots to generate (higher means denser).

**Example:**
![Pointillism Effect Example](examples/pointillism_effect.png) <!-- Replace with path to your example image -->

---

### Paper Craft Effect

Applies a filter that makes the image look like it's constructed from folded geometric triangles.

**Parameters:**
*   `image`: Input image.
*   `mask` (optional): Mask to limit the effect area.
*   `triangle_size`: Size of the triangular facets.
*   `fold_depth`: Intensity of the simulated folds/shading between triangles.
*   `shadow_strength`: Strength of the drop shadow effect.

**Example:**
![Paper Craft Effect Example](examples/paper_craft_effect.png) <!-- Replace with path to your example image -->

---

### Ghosting/Afterimage Effect

Creates trailing or faded copies of the image, simulating motion blur or afterimages.

**Parameters:**
*   `image`: Input image.
*   `mask` (optional): Mask to limit effect area.
*   `decay_rate`: How quickly the ghost images fade.
*   `offset`: Displacement of the ghost images.
*   `buffer_size`: Number of previous frames/states to use for ghosting.

**Example:**
![Ghosting Effect Example](examples/ghosting_effect.png) <!-- Replace with path to your example image -->



---

### Edge Tracing Animation

Visualizes image edges using animated particles that move along detected contours. *(Note: Example shows a static frame, animation occurs over time/frames)*.

**Parameters:**
*   `input_image`: Input image.
*   `low_threshold`, `high_threshold`: Canny edge detection thresholds.
*   `num_particles`: Total number of particles to simulate.
*   `speed`: Speed at which particles move along edges.
*   `edge_opacity`: Opacity of the underlying detected edges (if drawn).
*   `particle_size`: Size of the individual particles.
*   `particle_opacity`: Opacity of the particles.
*   `particle_lifespan`: How long each particle exists (relevant for animation).

**Example:**
![Edge Tracing Animation Example](examples/edge_tracing_animation.png) <!-- Replace with path to your example image -->

---

### Edge Measurement Overlay

Detects contours using Canny edge detection and draws bounding boxes around them.

**Parameters:**
*   `image`: Input image.
*   `canny_threshold1`, `canny_threshold2`: Canny edge detection thresholds.
*   `min_area`: Minimum area for a contour to be considered.
*   `bounding_box_opacity`: Opacity of the drawn bounding boxes.

**Example:**
![Edge Measurement Overlay Example](examples/edge_measurement_overlay.png) <!-- Replace with path to your example image -->

---

### Luminance Particle Effect

Generates particles whose distribution and possibly appearance are based on the luminance (brightness) of the input image/depth map.

**Parameters:**
*   `depth_map`: Input image (interpreted as brightness/depth).
*   `num_layers`: Number of depth layers for particle generation.
*   `smoothing_factor`: Smoothing applied to the input map.
*   `particle_size`: Size of the particles.
*   `particle_speed`: Speed factor (when used for a batch of image).
*   `num_particles`: Total number of particles.
*   `particle_opacity`: Opacity of the particles.
*   `edge_opacity`: Opacity for edge enhancement.
*   `particle_lifespan`: Duration particles exist (for animation).

**Example:**
![Luminance Particle Effect Example](examples/luminance_particle_effect.png) <!-- Replace with path to your example image -->

---

### Depth to LIDAR Effect

Quite literally a delay effect for edge detection. This is a WIP node that may change course over time, but in its current state simply takes a batch of images and provides a delay effect for its edge detection.

**Parameters:**
*   `depth_map`: Input depth map image batch (or batch of images).
*   `smoothing_factor`: Smoothing applied to the delay rate.
*   `line_thickness`: Thickness of the scan lines.

**Example:**
![Depth to LIDAR Effect Example](examples/depth_to_lidar_effect.png) <!-- Replace with path to your example image -->

---

### Region Boundary Node

Segments the image into superpixels (regions of similar color/texture) using an algorithm like SLIC and draws the boundaries between them.

**Parameters:**
*   `image`: Input image.
*   `segments`: Target number of superpixel segments.
*   `compactness`: Balances color proximity vs. space proximity (higher means more square-like segments).
*   `line_color`: Color of the boundary lines (represented as an integer, likely BGR or RGB).

**Example:**
![Region Boundary Node Example](examples/region_boundary_node.png) <!-- Replace with path to your example image -->

---

### Beat Sync

Input a folder of same resolution videos and an input audio, the script will auto process and return a automated, edited video based on your audio input.
Turn effect intensity to max for a stronger effect within the edit. 

**Parameters:**
*   **if you want to edit a few hundred frames within comfyui select "Frames for Editing", If youd like the entire song to process the selected video folder select "Direct Video Output", this will output the entire video into your Comfyui output folder with a  "BeatSync(timestamp).mp4 file extension.  *Note* VHS combine still needs to be plugged in for "Direct Video Output"
*   (This can be helpful to process 400 frames with other nodes within Comfyui vs processing a few thousand frames for a multi minute song)

**Example:**
![Beat Sync Example](examples/beat_sync_effect.png) <!-- Replace with path to your example image -->






---

## Usage

1.  Load an image using a `Load Image` node or use an image output from another node.
2.  Add one of the `SyntaxNodes` (found under the "SyntaxNodes" category or by searching after right-clicking) to the canvas.
3.  Connect the `IMAGE` output from your source node to the `image` (or equivalent) input of the SyntaxNode.
4.  Adjust the parameters as needed. Check the node's tooltips in ComfyUI for specific parameter details.
5.  Connect the `IMAGE` output of the SyntaxNode to a `Preview Image` node or another processing node.

---

### SHARP 3D Gaussian Splat

Generates a 3D Gaussian Splat from a single image using Apple's SHARP model. Creates an interactive 3D scene that can be viewed and rendered as a flythrough video.

**Requirements:**
- [ml-sharp](https://github.com/apple/ml-sharp) - Apple's SHARP model (install with `pip install -e .` from the repo)
- [gsplat](https://github.com/nerfstudio-project/gsplat) - For video rendering (CUDA required)

**Important:** gsplat requires pre-built CUDA wheels for Windows. Install from:
```bash
pip install gsplat -f https://docs.gsplat.studio/whl/gsplat/
```
See all available wheels at: https://docs.gsplat.studio/whl/gsplat/

**Parameters:**
*   `image`: Input image to convert to 3D.
*   `focal_length_mm`: Focal length in mm (35mm equivalent). Default 30mm if unknown.
*   `output_filename`: Base filename for the output PLY file.
*   `render_video`: Whether to render a flythrough video (requires CUDA).
*   `video_frames`: Number of frames for the flythrough video.
*   `camera_path`: Camera trajectory type:
    - `rotate_forward` - Orbit around subject while pushing in (default)
    - `rotate` - Simple orbit around the subject
    - `swipe` - Side-to-side camera movement
    - `shake` - Small, subtle camera motion
*   `camera_distance`: Distance from subject (0 = auto based on scene).
*   `max_disparity`: Maximum parallax/3D effect strength.
*   `max_zoom`: Maximum zoom amount for rotate_forward path.
*   `loop_count`: Number of times to repeat the camera path.

**Outputs:**
*   `ply_path`: Path to the generated PLY file.
*   `video_path`: Path to the rendered flythrough video.
*   `preview_image`: Original input image for preview.

---

### Preview 3D Gaussian Splat

Interactive WebGL viewer for 3D Gaussian Splat PLY files. Displays the splat in a resizable 3D viewer embedded in the node.

**Controls:**
*   Drag to rotate
*   Scroll to zoom
*   Shift+drag to pan

**Parameters:**
*   `ply_path`: Path to the .ply Gaussian Splat file.

---

### Preview Gaussian Splat Video

Video player for Gaussian Splat flythrough videos. Displays the rendered MP4 video with playback controls.

**Parameters:**
*   `video_path`: Path to the rendered video file (.mp4).

---

### Load Gaussian Splat

Load a Gaussian Splat PLY file from the input/3d or output directory.

**Parameters:**
*   `ply_file`: Select from available PLY files.

**Outputs:**
*   `ply_path`: Full path to the selected PLY file.

---

### Save Gaussian Splat

Save/copy a Gaussian Splat PLY file with a custom name to the output directory.

**Parameters:**
*   `ply_path`: Path to the source PLY file.
*   `output_name`: Output filename (without extension).

**Outputs:**
*   `saved_path`: Path to the saved PLY file.

---

### Feedback Sampler (Prompt Scheduled)

A Deforum-style animation sampler that feeds each finished latent back into itself, with built-in FizzNodes-style batch prompt scheduling — no external BatchPromptSchedule node needed. Found under **SyntaxNodes/Sampling**. Built on [Adam Pizurny's Comfyui-FeedbackSampler](https://github.com/pizurny/Comfyui-FeedbackSampler).

**4D and 5D latent support:** all latent operations — zoom, 2D/3D rotation, translation, noise injection — handle both standard 4D image latents (`[batch, channels, height, width]`: SD1.5, SDXL, Flux, Krea) and 5D temporal latents (`[batch, channels, time, height, width]`: Qwen, Wan, and other video models). On 5D latents the temporal axis is explicitly moved alongside the batch axis before spatial transforms and restored afterwards, so channel and time data are never reinterpreted in the wrong order — feedback animation works on video-model latents the same way it does on image-model latents.

Each frame the previous output is transformed (zoom, rotation, translation) and re-sampled at a low denoise. Optional color matching, sharpening, and noise controls are available but default off so repeated frames stay in latent space without accumulating VAE or enhancement artifacts. Prompts can travel across frames via a schedule.

Works with variable-length text encoders (Qwen, Flux Krea, etc.) — conditioning is automatically padded to matching lengths, which stock FizzNodes scheduling does not handle.

Wan and other temporal VAEs are supported. Their decoded `T,H,W,C` frame layout is preserved during the enhancement round trip instead of being mistaken for a normal image batch.

**Prompt scheduling:** connect a `CLIP` and fill `prompt_schedule` using the FizzNodes format:

```
"0" :"a serene forest, morning light",
"60" :"a burning forest at dusk --neg smoke haze",
"120" :"a snowy forest at night"
```

Negative prompts can be embedded per-keyframe with `--neg`, or supplied as a separate `negative_prompt_schedule`. Alternatively, connect pre-built conditioning to `positive`/`negative` (static) or `positive_batch`/`negative_batch` (e.g. from FizzNodes) — the schedule inputs simply take priority when set.

Built-in schedules use normal linear conditioning interpolation for existing image-model modes. Krea2 is detected automatically and uses a short smoothstep transition near each keyframe instead of averaging its stacked Qwen hidden states across the full interval. Mixed conditioning is limited to the first 25% of active structural sampling; the remaining 75% snaps back to the nearest pure prompt for texture and detail. Outside transition frames no averaged conditioning is carried. Pre-built batch conditioning is always respected as supplied.

**Key Parameters:**
*   `model`, `seed`, `steps`, `cfg`, `sampler_name`, `scheduler`, `latent_image`, `denoise`: Standard KSampler parameters (frame 0 uses `denoise`, subsequent frames use `feedback_denoise`).
*   `iterations`: Number of frames to generate.
*   `feedback_denoise`: Denoise strength for diffused feedback frames — lower preserves more of the previous frame. Zoom-in and zoom-out both re-diffuse the full transformed frame at this value.
*   `frame_cadence`: Deforum-style diffusion cadence. `1` diffuses every frame (the existing behavior); `2+` diffuses interval keyframes while motion-transforming intermediate frames without a sampler pass.
*   `seed_variation`: `fixed`, `increment`, or `random` seed per frame.
*   `zoom_value`, `angle`, `translation_x/y/z`, `rotation_3d_x/y/z`: Static per-frame motion. Each has a matching `*_schedule` string input (`"0:(0.0), 60:(0.1)"`) that overrides the static value with keyframed motion.
*   `color_coherence` / `color_coherence_strength`: Histogram matching (`LAB`/`RGB`/`HSV`) against the first frame to stop color bleeding. Requires a `vae`.
*   `noise_amount` / `noise_type`, `sharpen_amount`, `contrast_boost`: Detail-retention enhancements applied in pixel space each frame.
*   `lumina_mode`, `temporal_smoothing`, `cond_blend_strength`: Smoothing presets/controls for reduced flicker (tuned for Lumina/zImage-style models).
*   `mask`: Optional user-controlled mask (single or batch) restricting which areas get re-diffused each frame. Zoom-out does not create an automatic outpaint mask.

**Outputs:**
*   `final_latent`: The last generated frame.
*   `all_latents`: All frames as a latent batch, ready for VAE decode and video combine.

*Batch mode:* feeding a latent batch (batch > 1) processes each input latent once through the feedback chain instead of looping on a single latent.

During execution, the node uses one sequence-wide progress bar, keeps ComfyUI's live latent preview active during every diffusion pass, pushes a preview after each completed frame, and displays a rolling ETA after the first frame completes. These updates are display-only and do not alter sampler inputs or results.

The defaults are set for Ideogram 4.6. For SD-style models pick a scheduler such as `simple`, raise `steps` and `cfg` to what the model needs, and start from `zoom_value=0.005`, `feedback_denoise=0.3`, `seed_variation=fixed`, `color_coherence=None`, `noise_amount=0`, `sharpen_amount=0`, and `contrast_boost=1.0`. Enable pixel-space enhancements only when they solve a visible problem, since every VAE round trip can accumulate softness or noise over a long sequence.

---

### Prompt Travel KSampler

An all-in-one prompt travel sampler under **SyntaxNodes/Sampling**. Enter any number of prompts separated by `|` and it handles CLIP encoding, SLERP noise interpolation between keyframes, and LERP conditioning interpolation internally, outputting a latent batch ready for VAE decode → video.

```
a beautiful sunrise over mountains | a bright noon sky | a golden sunset | a starry night
```

**Key Parameters:**
*   `model`, `clip`, `vae`, `seed`, `steps`, `cfg`, `sampler_name`, `scheduler`, `denoise`: Standard sampling parameters.
*   `prompts`: Prompts separated by `|` — as many as you want.
*   `negative_prompt`: Applied to all frames.
*   `width` / `height`: Output resolution. Latent channel count and downscale ratio are derived from the model/VAE, so 16-channel models (Flux, Krea, SD3) work out of the box.
*   `frames_per_transition`: Frames generated between each pair of prompts.
*   `interpolation_mode`: `slerp` (spherical, smoother) or `lerp` (linear).
*   `loop`: Loop back to the first prompt at the end for seamless cycles.

**Output:** `latent_batch` — one latent per frame across all transitions.

---

### Ideogram 4 and 4.6

The Feedback Sampler, Prompt Travel KSampler and both SD-CN Feedback Animation nodes run Ideogram 4 / 4.6 through ComfyUI's native support.

*   Load the model with **Load Diffusion Model**, the Qwen3-VL-8B text encoder with **Load CLIP** (type `ideogram4`), and `flux2-vae` with **Load VAE**.
*   The node defaults are set for Ideogram 4.6: `scheduler` `ideogram4`, `sampler_name` `euler`, `cfg` 1.0 and `steps` 7. `feedback_denoise` and `processing_strength` are 0.58, which morphs clearly while holding the layout.
*   The Feedback Sampler's `seed_variation` is `increment`. A fixed seed burns in within a few frames.
*   The `ideogram4` scheduler only accepts Ideogram models. For any other model pick another one, such as `simple`. Saved workflows keep their own settings.
*   The generic schedulers also run on Ideogram, but give flat, muddy pictures.
*   Prompts can be plain text or Ideogram's JSON captions. Escape the quotes of a JSON caption inside a keyed prompt schedule.

---

## ID-V2V (Identity-Preserving Video-to-Video)

A native ComfyUI port of **ID-V2V** by Eyeline Labs / Netflix (SIGGRAPH Asia 2026): identity-preserving video **restylization** and **relighting**. You stylize (or relight) a single frame with any image model you like, and ID-V2V propagates that exact look across the whole video while keeping the subject's identity and motion locked to the source. Under the hood it is a fused Wan2.1 **I2V-14B + VACE-14B** fine-tune: the stylized first frame drives the I2V branch (with SVI anti-drift reference padding), while a foreground-on-gray condition video drives the VACE branch.

All ID-V2V nodes live under **SyntaxNodes/IDV2V**. An example workflow ships in `example_workflows/idv2v_restylization.json`.

### Model download and conversion

1. Download the research checkpoint (~72 GB):

   ```
   hf download Eyeline-Labs/ID-V2V idv2v.pth
   ```

2. Convert it once into a ComfyUI-loadable safetensors file (run from this pack's folder, i.e. `custom_nodes/ComfyUI-SyntaxNodes`):

   ```
   python -m idv2v.convert --input idv2v.pth --output-dir <ComfyUI>/models/diffusion_models --dtype bf16
   ```

   Add `--fp8` to also cast the transformer block linears to float8_e4m3fn for a much smaller file (see VRAM notes below). The output is `models/diffusion_models/idv2v_fused.safetensors`; conversion prints an `in_dim` sanity check and needs roughly as much free RAM as the output file size (~28 GB for bf16).

3. Load it with the **native "Load Diffusion Model" (UNETLoader) node** — no custom loader needed. Importing this pack registers the ID-V2V model config into ComfyUI's model-detection list, so the fused file is recognized automatically (stock Wan/VACE checkpoints are unaffected).

### Required auxiliary models (standard Wan2.1 files)

If you already run Wan2.1 in ComfyUI you have all of these:

| Model | Folder | Typical file |
| --- | --- | --- |
| umt5-xxl text encoder | `models/text_encoders/` | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` (CLIPLoader, type `wan`) |
| Wan2.1 VAE | `models/vae/` | `wan_2.1_vae.safetensors` |
| CLIP vision (open-clip-xlm-roberta) | `models/clip_vision/` | `clip_vision_h.safetensors` |

### Restylization workflow

1. Pick the first frame of your video and stylize it with any image workflow (Flux, SDXL img2img, Qwen edit — anything).
2. Get a per-frame person mask from your favorite segmentation pack (SAM2/SAM3, Segment Anything, etc.). A single mask broadcasts to all frames if the subject barely moves.
3. Source frames + mask → **IDV2V Foreground on Gray** — replicates the paper's preprocessing exactly: foreground pixels kept, background flat gray 127, hard binary mask. Optional `fill_holes` / `close_kernel=10` / `bridge_kernel=15` replicate the paper's mask cleanup for raw/noisy masks.
4. Wire **IDV2V To Video (Wan I2V+VACE)**: positive + negative conditioning, Wan VAE, `stylized_first_frame`, the gray-background frames as `control_video`, and (recommended) the CLIP Vision encode of the stylized frame into `clip_vision_output`.
5. Its `positive` / `negative` / `latent` outputs go straight into a **KSampler**, then **VAE Decode** and your video-save node of choice (VHS Video Combine or Save Animated WEBP).

### Relighting workflow

Same graph, but skip the masking: feed the **raw source video** directly as `control_video` (no `IDV2V Foreground on Gray`), and use a relit first frame as `stylized_first_frame`. The model transfers the new lighting while the full-frame control video pins the content.

### Keyframe pinning

To pin the look at specific points mid-video, connect `keyframe_images` (an IMAGE batch of stylized frames) and set `keyframe_indices` to matching comma-separated frame indices, e.g. `20,40,60` (each index must be >= 1 — frame 0 is already anchored by the I2V branch). Each keyframe replaces the control-video frame at its index and its VACE mask is forced black (= keep verbatim).

### Long videos (more than 81 frames)

ID-V2V generates 81-frame clips with a 1-frame overlap stride (last clip anchored to the video end; e.g. 222 frames → clips (0,81), (80,161), (141,222)). The chain:

1. **IDV2V Clip Schedule** (`total_frames`, `frames_per_clip=81`) → `schedule_json` + `num_clips`.
2. Per clip *i*: **IDV2V Clip Slice** (`schedule_json`, `clip_index=i`) cuts the condition frames (and masks) for that window.
3. Sample the clip with **IDV2V To Video** + KSampler as above. For clip *i* > 0:
   * `stylized_first_frame` = **IDV2V Splice Frame (I2V Anchor)** applied to the *previous generated clip* with `next_clip_index=i` (the frame where the next window starts);
   * `svi_ref_frame` = the **original** stylized first frame (keeps the SVI anti-drift reference constant across clips).
4. Chain **IDV2V Stitch Clips** to reassemble, feeding each Clip Slice's `overlap_with_prev` as `overlap` (the later clip's frames win in the overlap).

### Recommended settings (paper defaults)

* **ModelSamplingSD3** shift **5.0** (also the registered default for the fused model, so the node is optional).
* KSampler: **cfg 5.0**, **30 steps**, `euler` / `simple`.
* `length` **81** (must be 4k+1), 832x480 or other Wan2.1 resolutions.
* `ref_pad_mode` **svi_full** (SVI anti-drift padding on).
* Negative prompt: the standard Wan2.1 Chinese quality prompt:

  ```
  色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走
  ```

### VRAM notes

This is a 14B model with VACE blocks on top — the bf16 conversion is ~28 GB of weights. Options, roughly in order of preference:

* Convert with `--fp8`: transformer block linears stored as float8_e4m3fn (~half the size); load with UNETLoader `weight_dtype` left on `default`.
* ComfyUI's native offloading handles the rest automatically; add `--lowvram` / `--novram` launch flags if you still run out.
* 24 GB cards are workable with fp8 + offloading at 832x480x81; smaller cards should reduce resolution/length.

### Caveats

* This is a **research port**. Running VACE conditioning on an I2V-mode Wan model is a custom runtime extension that stock ComfyUI does not do — the model class and forward pass are extended by this pack at load time.
* The conditioning math (I2V mask packing, SVI padding, VACE 96-channel context, clip scheduling) is validated by unit tests against the paper repo's math, but outputs are **not guaranteed bit-exact** with the reference DiffSynth implementation.
* The fp8 conversion stores raw float8 weights without per-tensor scales (same convention as other community Wan fp8 files); expect a small quality delta versus bf16.
* End-to-end behavior against the full 72 GB checkpoint depends on your conversion run — the converter prints sanity checks; please open an issue with the log if detection or loading misbehaves.

---

## Style Travel Sampler (Syntax)

`SyntaxStyleTravelSampler` — a ComfyUI port of the flux2-klein video style-transfer loop: it samples **every latent in a batch as its own frame with the SAME fixed seed** (temporal consistency for video), while the positive conditioning "travels" through up to 5 styles. Styles hold between user-set transition frames; over a `transition_width` window centered on each transition, the conditioning tensor and `pooled_output` are linearly interpolated (LERP) between the two styles (if the two `pooled_output` shapes differ — mixed encoder types — the pooled tensor switches from A to B at the window midpoint instead of blending). Other conditioning dict entries (`reference_latents`, `guidance`, masks, ...) are carried unchanged from the nearer endpoint, so edit-model conditioning never breaks mid-blend.

### Inputs

| Input | Type | Notes |
|---|---|---|
| `model` | MODEL | Any diffusion model (flux2/klein, Flux, SDXL, ...) |
| `positive` | CONDITIONING | Style A — held until the first transition |
| `negative` | CONDITIONING | Skipped automatically at cfg 1.0 (distilled models) |
| `latent_frames` | LATENT | Batch of per-frame latents; batch size = frame count |
| `seed` | INT | Used for EVERY frame — fixed-noise temporal consistency |
| `steps` | INT | Default 4 (klein is 4-step distilled) |
| `cfg` | FLOAT | Default 1.0 |
| `sampler_name` / `scheduler` | combo | `euler` + your preferred scheduler |
| `denoise` | FLOAT | < 1.0 for img2img-style transfer over encoded frames |
| `transitions` | STRING | e.g. `140,213,309,382` — frame indices where transitions are centered; needs one fewer than the number of connected styles |
| `transition_width` | INT | Frames each transition lerps over (default 12) |
| `positive_2` .. `positive_5` | CONDITIONING (optional) | Additional styles for the travel |

With only `positive` connected the node is a plain per-frame batch sampler (transitions ignored). Output is one LATENT batch with the same frame count.

### Wiring flux2/klein image editing

Klein consumes reference images via `reference_latents` **inside the conditioning** (core `ReferenceLatent` / "Set Reference Latent" node). This node passes those through untouched — but note that conditioning-embedded reference latents are per-*style*, not per-*frame*: whatever reference you attach applies to **all** frames sampled with that conditioning (fine for a single style-reference image acting as a palette anchor, exactly like the `--style-image` mode of the original script).

For true per-frame video-to-video transfer, the simpler, model-agnostic route is:

1. Load video frames → `VAEEncode` (batch) → `latent_frames`.
2. Set `denoise` below 1.0 (e.g. 0.5–0.75) so each frame is an img2img pass over the source frame.
3. Style prompts go into `positive` .. `positive_5` (klein: encode with the klein text encoder; optionally attach one shared style-reference image to every style conditioning with `ReferenceLatent`).
4. Typical klein-distilled settings: `steps=4`, `cfg=1.0`, `euler`.
5. Output latent batch → `VAEDecode` → video combine at source fps.

### Example

5 styles connected (`positive` .. `positive_5`), `transitions = "140,213,309,382"`, `transition_width = 12`: frames 0–133 render style A; frames 134–145 blend A→B; style B holds until frame 206; and so on, ending on style E. Same seed everywhere keeps flicker down.

### Conditioning Lerp (Syntax)

`SyntaxConditioningLerp` — the same tensor/pooled LERP as a standalone utility: `conditioning_a`, `conditioning_b`, `alpha` (0–1) → CONDITIONING. Useful for previewing an in-between style as a still image before committing to a full travel render.

---

## MiniMax H3 nodes

MiniMax H3 Motion Context, MiniMax H3 Image Morph, and MiniMax H3 Context to Video with pinned frames or a previous clip patch ComfyUI's H3 layout, which changed in current ComfyUI versions (0.45 and later). There they stop with an error instead of rendering.

---

## Tracking HUD (Syntax)

`SyntaxTrackingHUD` films your footage on a virtual LED screen while a computer-vision style tracker locks onto text typed over it: tilted perspective, rack focus on the tracked word, LED grid, bloom, chromatic aberration, hatched tracker boxes, real `x: y:` pixel labels, and a red lock with a scanline tear when each line lands.

* **Text**: one line per shot, `shot_seconds` long, looping to fill the video.
* **Audio** (lyric mode): words type on screen as they are sung or spoken (faster-whisper, model downloaded to `models/whisper` on first use). Paste the lyrics into `text` to show them exactly while the audio sets the timing. The `transcript` output lists every shot with its timing.
* **Nothing connected**: the filmed-screen look with camera cuts only.
* `color_mode`: `video color` keeps the footage's colours; `palette` remaps through the original screen palettes (`auto` cycles them per shot).

---

## Credits

*   **[FizzNodes](https://github.com/FizzleDorf/ComfyUI_FizzNodes)** by FizzleDorf — the batch prompt scheduling in this pack (schedule parsing, prompt interpolation, and batch conditioning in `syntax_schedule/`) is ported from FizzNodes' BatchPromptSchedule, with added support for variable-length text encoders. These nodes in turn build on the [Deforum](https://github.com/deforum-art/sd-webui-deforum) A1111 extension.
*   **[Comfyui-FeedbackSampler](https://github.com/pizurny/Comfyui-FeedbackSampler)** by Adam Pizurny — the original standalone FeedbackSampler that the Feedback Sampler (Prompt Scheduled) node is built from.
*   **[ff-tracking](https://github.com/mrsarac/ff-tracking)** by Mustafa Saraç (MIT) — the Tracking HUD's lens shader, tracker, camera and screen pass are ported from it (`tracking_hud/LICENSE-ff-tracking`). Font: JetBrains Mono (SIL OFL 1.1).

---

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs, feature requests, or improvements.
