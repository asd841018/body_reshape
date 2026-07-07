"""Default configuration for the body-reshape / face-swap tool.

Every value here is a default; the CLI (``python -m app``) overrides
them. The InSwapper ONNX model is *referenced in place* from the streaming
project (277 MB, not copied) — point ``INSWAPPER_PATH`` elsewhere via
``--inswapper`` or the ``INSWAPPER_PATH`` env var if it moves.
"""
from __future__ import annotations

import os

# --- Face swap ---------------------------------------------------------------
# InSwapper ONNX weights. Defaults back to the source streaming project.
INSWAPPER_PATH = os.environ.get(
    "INSWAPPER_PATH",
    "/home/asd841018/face_swap_streaming/.assets/models/inswapper_128_fp16.onnx",
)
# InsightFace model pack; auto-downloads to ~/.insightface/models/ (shared cache).
FACE_ANALYSIS_NAME = "buffalo_l"
DET_SIZE = (640, 640)
# onnxruntime execution providers, in preference order.
PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
# Paste-back engine: "gpu" (torch CUDA) or "cpu" (OpenCV).
PASTE_ENGINE = "gpu"
# Swap every detected face, or only the largest one.
SWAP_ALL = False

# --- Body reshape ------------------------------------------------------------
RESHAPE_ENABLED = True
WAIST = 0.30              # waist slim strength (0 = off)
ARM = 0.28               # arm slim strength (0 = off)
POSE_MODEL = "full"      # pose model variant: "lite" | "full"
RESHAPE_ENGINE = "gl"    # warp engine: "gl" (GPU shader) | "numpy" (CPU)
RESHAPE_DEBUG = False    # draw keypoints + applied radius circles
