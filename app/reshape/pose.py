"""MediaPipe Pose wrapper — the perception layer (Tasks API).

Vendored from the standalone ``body_reshape`` project for the streaming worker
(sync: copy pose/warp/warp_gl.py over, keep ``_MODELS_DIR`` pointing at the
in-package ``./models``).

This mediapipe build (0.10.35) ships *only* the Tasks API — there is no
``mp.solutions`` — so we use ``vision.PoseLandmarker``. VIDEO running mode gives
tracked, smoothed landmarks across frames (important for a jitter-free filter),
and the same task can emit a body segmentation mask (Phase 3 background guard).
The model is a ``.task`` file under ./models.

33 BlazePose landmarks; the ones we slim around:
    11/12 shoulders, 13/14 elbows, 15/16 wrists, 23/24 hips.
MediaPipe "left/right" is the *subject's* side.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

# --- BlazePose landmark indices (subject's left / right) ---
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24

_MODELS_DIR = Path(__file__).resolve().parent / "models"


def model_path(variant: str = "full") -> str:
    p = _MODELS_DIR / f"pose_landmarker_{variant}.task"
    if not p.exists():
        raise FileNotFoundError(
            f"missing model {p}\n  download with:\n"
            f"  curl -sSL -o {p} https://storage.googleapis.com/mediapipe-models/"
            f"pose_landmarker/pose_landmarker_{variant}/float16/latest/"
            f"pose_landmarker_{variant}.task"
        )
    return str(p)


@dataclass
class PoseResult:
    landmarks_px: np.ndarray | None  # (33, 4) -> [x_px, y_px, z, visibility]
    width: int
    height: int
    mask: np.ndarray | None = None  # (H, W) float32 in [0, 1], or None

    @property
    def found(self) -> bool:
        return self.landmarks_px is not None


class PoseEstimator:
    """Stateful per-stream estimator. Reuse one instance for a whole video so
    the tracker stays warm. ``process`` needs a monotonically increasing
    ``timestamp_ms`` (VIDEO mode requirement)."""

    def __init__(
        self,
        variant: str = "full",  # "lite" | "full" | "heavy"
        num_poses: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        segmentation: bool = False,
        delegate: str = "gpu",  # "gpu" | "cpu"; gpu falls back to cpu if unavailable
    ):
        def _make(delegate_enum):
            options = vision.PoseLandmarkerOptions(
                base_options=mpp.BaseOptions(
                    model_asset_path=model_path(variant), delegate=delegate_enum
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=num_poses,
                min_pose_detection_confidence=min_detection_confidence,
                min_pose_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
                output_segmentation_masks=segmentation,
            )
            return vision.PoseLandmarker.create_from_options(options)

        Delegate = mpp.BaseOptions.Delegate
        if str(delegate).lower() == "gpu":
            try:
                self._lm = _make(Delegate.GPU)
                self.delegate = "gpu"
            except Exception as exc:  # GPU delegate not usable here -> fall back
                warnings.warn(f"GPU delegate unavailable ({exc}); using CPU")
                self._lm = _make(Delegate.CPU)
                self.delegate = "cpu"
        else:
            self._lm = _make(Delegate.CPU)
            self.delegate = "cpu"
        self._segmentation = segmentation

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> PoseResult:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._lm.detect_for_video(image, int(timestamp_ms))

        lm_px = None
        if res.pose_landmarks:
            p = res.pose_landmarks[0]  # first (only) person
            lm_px = np.array(
                [[q.x * w, q.y * h, q.z * w, q.visibility] for q in p],
                dtype=np.float32,
            )

        mask = None
        if self._segmentation and res.segmentation_masks:
            m = res.segmentation_masks[0].numpy_view()
            if m.ndim == 3:  # GPU delegate emits (H, W, C); CPU emits (H, W)
                m = m[..., 0]
            mask = np.ascontiguousarray(m, dtype=np.float32)

        return PoseResult(landmarks_px=lm_px, width=w, height=h, mask=mask)

    def close(self) -> None:
        try:
            self._lm.close()
        except Exception:
            pass

    def __enter__(self) -> "PoseEstimator":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
