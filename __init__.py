"""ComfyUI registration for Syntax Nodes.

Each node module is imported independently so a single module failing
(missing optional dependency, import-time error) only disables that
module's nodes instead of unloading the entire pack.
"""

import importlib
import traceback

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

# (module_name, [(class_name, mapping_key, display_name), ...])
_NODE_SPECS = [
    ("jigsaw_puzzle_node", [("JigsawPuzzleNode", "JigsawPuzzleNode", "Jigsaw Puzzle Effect")]),
    ("low_poly_node", [("LowPolyNode", "LowPolyNode", "Low Poly Image Processor")]),
    ("region_boundary_node", [("RegionBoundaryNode", "RegionBoundaryNode", "Region Boundary Node")]),
    ("pointillism", [("PointillismNode", "PointillismNode", "Pointillism Effect")]),
    ("frequency_beat_sync", [("FrequencyBeatSyncNode", "FrequencyBeatSyncNode", "Beat Sync")]),
    ("ghosting_afterimage_node", [("GhostingNode", "GhostingNode", "Ghosting/Afterimage Effect")]),
    ("depth_to_lidar_effect_node", [("DepthToLidarEffectNode", "DepthToLidarEffectNode", "Depth to LIDAR Effect")]),
    ("LuminanceParticleNode", [("LuminanceParticleNode", "LuminanceParticleNode", "Luminance Particle Effect")]),
    ("edge_measurement_overlay_node", [("EdgeMeasurementOverlayNode", "EdgeMeasurementOverlayNode", "Edge Measurement Overlay")]),
    ("edge_tracing_node", [("EdgeTracingNode", "EdgeTracingNode", "Edge Tracing Animation")]),
    ("variable_line_width_effect_node", [("VariableLineWidthEffectNode", "VariableLineWidthEffectNode", "Variable Line Width Effect")]),
    ("cyberpunk_window_node", [("CyberpunkWindowNode", "CyberpunkWindowNode", "Cyberpunk Window Effect")]),
    ("cyberpunk_magnify_node", [("CyberpunkMagnifyNode", "CyberpunkMagnifyNode", "Cyberpunk Magnify Effect")]),
    ("rgb_streak_node", [("RGBStreakNode", "RGBStreakNode", "RGB Streak Effect")]),
    ("tracking_hud_node", [("SyntaxTrackingHUD", "SyntaxTrackingHUD", "Tracking HUD (Syntax)")]),
    ("voxel_node", [("VoxelNode", "VoxelNode", "Voxel Block Effect")]),
    ("papercraftnode", [("PaperCraftNode", "PaperCraftNode", "Paper Craft Effect")]),
    ("frequency_beat_sync_advanced", [("FrequencyBeatSyncNode", "FrequencyBeatSyncNodeAdvanced", "Beat Sync (Advanced)")]),
    ("pixel_scatter_node", [("PixelScatterNode", "PixelScatterNode", "Pixel Scatter Effect")]),
    ("audio_reactive_template", [("AudioReactiveTemplateNode", "AudioReactiveTemplateNode", "Audio-Reactive Template")]),
    ("ml_sharp_node", [
        ("MLSharpNode", "MLSharpNode", "SHARP 3D Gaussian Splat"),
        ("MLSharpBatchNode", "MLSharpBatchNode", "SHARP 3D Gaussian Splat (Batch)"),
    ]),
    ("preview_3d_gs_node", [
        ("Preview3DGaussianSplat", "Preview3DGaussianSplat", "Preview 3D Gaussian Splat"),
        ("PreviewGaussianSplatVideo", "PreviewGaussianSplatVideo", "Preview Gaussian Splat Video"),
        ("LoadGaussianSplat", "LoadGaussianSplat", "Load Gaussian Splat"),
        ("SaveGaussianSplat", "SaveGaussianSplat", "Save Gaussian Splat"),
    ]),
    ("prompt_travel_sampler_node", [("SyntaxPromptTravelKSampler", "SyntaxPromptTravelKSampler", "Prompt Travel KSampler")]),
    ("style_travel", [
        ("SyntaxStyleTravelSampler", "SyntaxStyleTravelSampler", "Style Travel Sampler (Syntax)"),
        ("SyntaxConditioningLerp", "SyntaxConditioningLerp", "Conditioning Lerp (Syntax)"),
    ]),
    ("sdcn_feedback_animation", [("SDCNFeedbackAnimation", "SDCNFeedbackAnimation", "SD-CN Feedback Animation")]),
    ("sdcn_feedback_animation_audio", [("SDCNFeedbackAnimationAudio", "SDCNFeedbackAnimationAudio", "SD-CN Feedback Animation (Audio Reactive)")]),
    ("syntax_feedback_sampler", [("SyntaxFeedbackSampler", "SyntaxFeedbackSampler", "Feedback Sampler (Prompt Scheduled)")]),
    ("direct_ascent_synthesis_node", [("DirectAscentSynthesisNode", "DirectAscentSynthesisNode", "Direct Ascent Synthesis (SD1.5)")]),
    ("das_animation_node", [("DASAnimationNode", "DASAnimationNode", "DAS 3D Animation")]),
    ("idv2v_nodes", [("IDV2VToVideo", "IDV2VToVideo", "IDV2V To Video (Wan I2V+VACE)")]),
    ("idv2v_prep_nodes", [
        ("IDV2VForegroundOnGray", "IDV2VForegroundOnGray", "IDV2V Foreground on Gray"),
        ("IDV2VClipSchedule", "IDV2VClipSchedule", "IDV2V Clip Schedule"),
        ("IDV2VClipSlice", "IDV2VClipSlice", "IDV2V Clip Slice"),
        ("IDV2VStitchClips", "IDV2VStitchClips", "IDV2V Stitch Clips"),
        ("IDV2VSpliceFrame", "IDV2VSpliceFrame", "IDV2V Splice Frame (I2V Anchor)"),
    ]),
    ("minimax_h3_audio_lock", [("SyntaxMiniMaxH3AudioLock", "SyntaxMiniMaxH3AudioLock", "MiniMax H3 Audio Lock (Syntax)")]),
    ("minimax_h3_context", [("SyntaxMiniMaxH3ContextToVideo", "SyntaxMiniMaxH3ContextToVideo", "MiniMax H3 Context to Video (Syntax)")]),
    ("minimax_h3_motion_context", [
        ("SyntaxMiniMaxH3MotionContext", "SyntaxMiniMaxH3MotionContext", "MiniMax H3 Motion Context (Syntax)"),
        ("SyntaxMiniMaxH3MotionTrim", "SyntaxMiniMaxH3MotionTrim", "MiniMax H3 Motion Trim (Syntax)"),
        ("SyntaxMiniMaxH3SaveAVLatent", "SyntaxMiniMaxH3SaveAVLatent", "MiniMax H3 Save AV Latent (Syntax)"),
        ("SyntaxMiniMaxH3LoadAVLatent", "SyntaxMiniMaxH3LoadAVLatent", "MiniMax H3 Load AV Latent (Syntax)"),
    ]),
    ("minimax_h3_image_morph", [("SyntaxMiniMaxH3ImageMorph", "SyntaxMiniMaxH3ImageMorph", "MiniMax H3 Image Morph (Syntax)")]),
    ("minimax_h3_beat_timeline", [
        ("SyntaxBeatAnalyzer", "SyntaxBeatAnalyzer", "Beat Analyzer (Syntax)"),
        ("SyntaxShotList", "SyntaxShotList", "Shot List (Syntax)"),
        ("SyntaxGetShot", "SyntaxGetShot", "Get Shot (Syntax)"),
        ("SyntaxSaveShot", "SyntaxSaveShot", "Save Shot (Syntax)"),
        ("SyntaxLoadPrevShot", "SyntaxLoadPrevShot", "Load Previous Shot (Syntax)"),
        ("SyntaxTailFrames", "SyntaxTailFrames", "Tail Frames (Syntax)"),
        ("SyntaxAssembleTimeline", "SyntaxAssembleTimeline", "Assemble Timeline (Syntax)"),
    ]),
]

for _module_name, _classes in _NODE_SPECS:
    try:
        _module = importlib.import_module(f".{_module_name}", __name__)
    except Exception:
        print(f"[Syntax Nodes] Failed to import '{_module_name}' — its nodes are disabled:")
        traceback.print_exc()
        continue
    for _class_name, _key, _display in _classes:
        _cls = getattr(_module, _class_name, None)
        if _cls is None:
            print(f"[Syntax Nodes] '{_module_name}' loaded but has no class '{_class_name}' — skipping")
            continue
        NODE_CLASS_MAPPINGS[_key] = _cls
        NODE_DISPLAY_NAME_MAPPINGS[_key] = _display

WEB_DIRECTORY = "web/js"

# Optional local/private extensions: if a (gitignored) `_private` package is
# present, merge its node mappings. No-ops cleanly when the folder is absent.
try:
    _private = importlib.import_module("._private", __name__)
    NODE_CLASS_MAPPINGS.update(getattr(_private, "NODE_CLASS_MAPPINGS", {}))
    NODE_DISPLAY_NAME_MAPPINGS.update(getattr(_private, "NODE_DISPLAY_NAME_MAPPINGS", {}))
except ModuleNotFoundError:
    pass
except Exception:
    print("[Syntax Nodes] Failed to import optional '_private' extensions — skipping:")
    traceback.print_exc()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

print(f"[Syntax Nodes] Loaded {len(NODE_CLASS_MAPPINGS)} nodes")
