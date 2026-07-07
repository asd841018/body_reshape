"""Overlay helpers — skeleton + the regions the slimming pass will target.

This build has no ``mp.solutions``, so we draw the skeleton ourselves from the
pixel-space landmarks, with the standard BlazePose connections hardcoded.
Drawing the waist band and arm axes now (Phase 1) lets us *see* where Phase 2
will push pixels inward and confirm the geometry tracks the body.
"""

from __future__ import annotations

import cv2
import numpy as np

from .pose import (
    PoseResult,
    LEFT_SHOULDER as L_SH,
    RIGHT_SHOULDER as R_SH,
    LEFT_HIP as L_HIP,
    RIGHT_HIP as R_HIP,
    LEFT_ELBOW as L_EL,
    RIGHT_ELBOW as R_EL,
    LEFT_WRIST as L_WR,
    RIGHT_WRIST as R_WR,
)

# Standard BlazePose 33-point skeleton edges.
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]


def _P(p) -> tuple[int, int]:
    return (int(round(float(p[0]))), int(round(float(p[1]))))


def draw_skeleton(frame_bgr: np.ndarray, res: PoseResult, min_vis: float = 0.5) -> np.ndarray:
    out = frame_bgr.copy()
    if not res.found:
        return out
    lm = res.landmarks_px
    for a, b in POSE_CONNECTIONS:
        if lm[a, 3] < min_vis or lm[b, 3] < min_vis:
            continue
        cv2.line(out, _P(lm[a]), _P(lm[b]), (245, 117, 66), 2)
    for i in range(lm.shape[0]):
        if lm[i, 3] >= min_vis:
            cv2.circle(out, _P(lm[i]), 3, (245, 66, 230), -1)
    return out


def draw_targets(
    frame_bgr: np.ndarray, res: PoseResult, waist_ratio: float = 0.6
) -> np.ndarray:
    """Overlay the torso quad, the waist band, and both arm axes.

    ``waist_ratio`` interpolates each side independently from shoulder->hip, so
    the band follows a tilted torso instead of staying horizontal.
    """
    out = frame_bgr.copy()
    if not res.found:
        return out
    lm = res.landmarks_px

    # torso quad: shoulders -> hips
    torso = np.array(
        [_P(lm[L_SH]), _P(lm[R_SH]), _P(lm[R_HIP]), _P(lm[L_HIP])], np.int32
    )
    cv2.polylines(out, [torso], isClosed=True, color=(0, 200, 255), thickness=2)

    # waist band + midline point
    mid_sh = (lm[L_SH, :2] + lm[R_SH, :2]) / 2
    mid_hip = (lm[L_HIP, :2] + lm[R_HIP, :2]) / 2
    waist_c = mid_sh + (mid_hip - mid_sh) * waist_ratio
    left_w = lm[L_SH, :2] + (lm[L_HIP, :2] - lm[L_SH, :2]) * waist_ratio
    right_w = lm[R_SH, :2] + (lm[R_HIP, :2] - lm[R_SH, :2]) * waist_ratio
    cv2.line(out, _P(left_w), _P(right_w), (0, 0, 255), 3)
    cv2.circle(out, _P(waist_c), 4, (0, 0, 255), -1)

    # arm axes: shoulder -> elbow -> wrist, both sides
    for sh, el, wr in [(L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR)]:
        cv2.line(out, _P(lm[sh]), _P(lm[el]), (0, 255, 0), 2)
        cv2.line(out, _P(lm[el]), _P(lm[wr]), (0, 255, 0), 2)
        for j in (sh, el, wr):
            cv2.circle(out, _P(lm[j]), 4, (0, 255, 0), -1)

    return out


def draw_debug(
    frame_bgr: np.ndarray, res: PoseResult, segs: list, min_vis: float = 0.5
) -> np.ndarray:
    """Keypoints + the *applied* squeeze radius of each segment as a circle
    (centred on the segment's active window; waist orange, arms green). The
    radii are the ones really used — mask-measured when segmentation is on."""
    out = frame_bgr.copy()
    if res.found:
        lm = res.landmarks_px
        for i in range(lm.shape[0]):
            if lm[i, 3] >= min_vis:
                cv2.circle(out, _P(lm[i]), 3, (245, 66, 230), -1)
    for A, B, radius, strength, lo, hi, mode in segs:
        A = np.asarray(A, np.float32)
        B = np.asarray(B, np.float32)
        c = A + (B - A) * ((lo + hi) * 0.5)  # centre of the active window
        color = (0, 160, 255) if mode == 0 else (0, 255, 0)
        r = int(round(float(radius)))
        cv2.circle(out, _P(c), r, color, 2, cv2.LINE_AA)
        cv2.circle(out, _P(c), 3, color, -1)
        cv2.putText(out, f"r={r}", (_P(c)[0] + 6, _P(c)[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, f"r={r}", (_P(c)[0] + 6, _P(c)[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out
