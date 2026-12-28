"""Use the real ComfyUI when the pack is installed in it; otherwise each test file brings its own stand-ins."""

import sys
from pathlib import Path

COMFY_ROOT = Path(__file__).resolve().parents[3]

if (COMFY_ROOT / "comfy" / "samplers.py").exists():
    sys.path.insert(0, str(COMFY_ROOT))
    import comfy.samplers  # noqa: F401  (loaded before any stand-in can take its place)
    import comfy.utils  # noqa: F401
