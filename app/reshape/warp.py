"""Phase 2 — landmark-driven slimming via a "squeeze toward segment" warp.

Both targets reduce to one primitive: push pixels toward a body axis within a
falloff envelope, realised as a *backward-map* displacement for ``cv2.remap``.

    waist : squeeze toward the torso axis (mid-shoulder -> mid-hip), windowed
            around waist height so the chest and hips are left alone.
    arm   : squeeze toward each shoulder->elbow and elbow->wrist segment.

The displacement points *outward* from the axis, so each destination pixel
samples from farther out — that compresses the body toward the axis (slimmer).
Magnitude scales with the pixel's perpendicular distance, so the axis itself
stays put and the effect fades to zero at ``radius``.

Phase 3 uses the PoseLandmarker segmentation mask (``PoseResult.mask``) twice:

    radii : each squeeze radius comes from the *measured* silhouette
            half-width (scan the mask perpendicular to the axis), so loose
            clothing — wider than the skeleton suggests — still gets its
            visible edge inside the falloff. Falls back to the landmark
            estimate when the mask is missing or the scan fails.
    gate  : the displacement field is multiplied by a dilated + feathered body
            mask, so background near the body no longer bends.

The field can be computed on a coarse grid (``downscale``) and upsampled — the
basis for the real-time budget.
"""

from __future__ import annotations

from dataclasses import dataclass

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


@dataclass
class ReshapeParams:
    waist: float = 0.40          # squeeze strength toward torso axis (0 = off)
    arm: float = 0.35            # squeeze strength toward arm axis (0 = off)
    waist_radius_scale: float = 1.6   # × half the landmark waist width
    arm_radius_scale: float = 0.18    # × shoulder width
    waist_lo: float = 0.30       # window along shoulder->hip (0=shoulder,1=hip)
    waist_hi: float = 0.92
    downscale: int = 2           # compute field at 1/downscale then upsample
    # --- Phase 3: segmentation mask (all ignored when PoseResult.mask is None) ---
    use_mask: bool = True        # derive radii from the measured silhouette
    mask_radius_scale: float = 2.0   # × measured half-width (edge sits mid-falloff)
    mask_gate: bool = True       # multiply the field by the body mask (bg guard)
    mask_gate_band: float = 0.5  # gate feather width, × the largest radius
    width_ema: float = 0.6       # weight of previous width (needs a state dict)


def _long_window(t: np.ndarray, lo: float, hi: float, mode: int) -> np.ndarray:
    """Longitudinal envelope along the segment parameter ``t``.

    mode 0 -> cosine bump (1 at the window centre, 0 at the ends): waist.
    mode 1 -> trapezoid with cosine feathered ends: arms.
    """
    if mode == 0:
        c = (lo + hi) * 0.5
        half = (hi - lo) * 0.5 + 1e-6
        w = 0.5 + 0.5 * np.cos(np.pi * np.clip((t - c) / half, -1, 1))
    else:  # "flat"
        f = (hi - lo) * 0.25 + 1e-6
        tri = np.minimum(np.clip((t - lo) / f, 0, 1), np.clip((hi - t) / f, 0, 1))
        w = 0.5 - 0.5 * np.cos(np.pi * np.clip(tri, 0, 1))
    return np.where((t >= lo) & (t <= hi), w, 0.0).astype(np.float32)


def _add_squeeze(disp, xs, ys, A, B, radius, strength, lo, hi, mode) -> None:
    """Accumulate an outward backward-displacement that squeezes toward A->B."""
    # 肩中點
    A = np.asarray(A, np.float32)
    # 腰中點
    B = np.asarray(B, np.float32)
    AB = B - A
    L2 = float(AB @ AB) + 1e-6
    # 映射點在 A->B 線段上的投影參數 t (0 at A, 1 at B, <0 before A, >1 after B)
    t = ((xs - A[0]) * AB[0] + (ys - A[1]) * AB[1]) / L2  # projection param
    # 映射點的位置
    fx = A[0] + t * AB[0]
    fy = A[1] + t * AB[1]
    # 映射點到 A->B 線段的垂直向量
    perp_x = xs - fx
    perp_y = ys - fy
    # 垂直距離越遠，位移越大；在 radius 处达到最大位移 strength；轴线上（dist=0）无位移；平滑过渡（smoothstep）
    dist = np.sqrt(perp_x * perp_x + perp_y * perp_y)
    w = np.clip(dist / (radius + 1e-6), 0, 1)
    w_perp = 1.0 - (w * w * (3 - 2 * w))  # 1 at axis -> 0 at radius (smoothstep)
    s = (strength * w_perp * _long_window(t, lo, hi, mode)).astype(np.float32)
    disp[..., 0] += perp_x * s
    disp[..., 1] += perp_y * s


def _scan_half_widths(mask, center, direction, max_dist, step=2.0):
    """Distance from ``center`` to the silhouette edge (mask < 0.5) along
    ``+direction`` and ``-direction``, in pixels. Returns ``None`` when the
    centre itself is outside the mask (measurement unusable)."""
    h, w = mask.shape[:2]
    ts = np.arange(0.0, max_dist + step, step, dtype=np.float32)
    out = []
    for sgn in (1.0, -1.0):
        xi = np.clip(np.rint(center[0] + sgn * direction[0] * ts), 0, w - 1)
        yi = np.clip(np.rint(center[1] + sgn * direction[1] * ts), 0, h - 1)
        vals = mask[yi.astype(np.int32), xi.astype(np.int32)]
        if vals[0] < 0.5:
            return None
        beyond = vals < 0.5
        out.append(float(ts[np.argmax(beyond)]) if beyond.any() else float(max_dist))
    return out[0], out[1]


def _ema(state, key, value, alpha):
    """Smooth mask-measured widths over time; mask edges jitter frame to frame."""
    if state is None or alpha <= 0:
        return value
    prev = state.get(key)
    if prev is not None:
        value = alpha * prev + (1.0 - alpha) * value
    state[key] = value
    return value


def _perp_unit(A, B):
    d = np.asarray(B, np.float32) - np.asarray(A, np.float32)
    n = float(np.linalg.norm(d)) + 1e-6
    return np.array([-d[1] / n, d[0] / n], np.float32)


def build_segments(
    res: PoseResult, params: ReshapeParams, state: dict | None = None
) -> list:
    """Geometry shared by the numpy and OpenGL warps: a list of squeeze
    segments ``(A, B, radius, strength, lo, hi, mode)`` with mode 0 = waist
    ('peak' window), 1 = arm ('flat' window). Empty when no pose.

    With a segmentation mask, each radius comes from the measured silhouette
    half-width (clothes included) instead of the skeleton-only estimate, so the
    falloff covers loose garments. ``state`` (any dict, reused across frames)
    enables EMA smoothing of the measured widths."""
    if not res.found:
        return []
    lm = res.landmarks_px
    mask = res.mask if params.use_mask else None
    segs = []

    if params.waist > 0:
        mid_sh = (lm[L_SH, :2] + lm[R_SH, :2]) / 2
        mid_hip = (lm[L_HIP, :2] + lm[R_HIP, :2]) / 2
        left_w = lm[L_SH, :2] + (lm[L_HIP, :2] - lm[L_SH, :2]) * 0.6
        right_w = lm[R_SH, :2] + (lm[R_HIP, :2] - lm[R_SH, :2]) * 0.6
        waist_w = float(np.linalg.norm(left_w - right_w))
        lm_half = waist_w * 0.5
        radius = max(lm_half * params.waist_radius_scale, 1.0)
        if mask is not None:
            center = mid_sh + (mid_hip - mid_sh) * 0.6  # waist height on the axis
            halves = _scan_half_widths(
                mask, center, _perp_unit(mid_sh, mid_hip), lm_half * 3.0
            )
            if halves is not None:
                # max of the two sides: cover the wider side of the garment
                half = _ema(state, "waist_half", max(halves), params.width_ema)
                radius = max(half * params.mask_radius_scale, 1.0)
        segs.append((mid_sh, mid_hip, radius, params.waist,
                     params.waist_lo, params.waist_hi, 0))

    if params.arm > 0:
        shoulder_w = float(np.linalg.norm(lm[L_SH, :2] - lm[R_SH, :2]))
        lm_radius = max(shoulder_w * params.arm_radius_scale, 1.0)
        for side, (sh, el, wr) in enumerate([(L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR)]):
            for j, (a, b, lo, hi) in enumerate(
                [(sh, el, 0.15, 1.0), (el, wr, 0.00, 0.85)]
            ):
                A, B = lm[a, :2], lm[b, :2]
                radius = lm_radius
                if mask is not None:
                    halves = _scan_half_widths(
                        mask, (A + B) / 2, _perp_unit(A, B), shoulder_w * 0.5
                    )
                    if halves is not None:
                        # min of the two sides: when the arm hangs by the
                        # torso, the inward scan crosses into the body and
                        # overshoots — the outward side is the true sleeve edge
                        half = _ema(state, f"arm{side}{j}_half",
                                    min(halves), params.width_ema)
                        radius = max(half * params.mask_radius_scale, lm_radius)
                segs.append((A, B, radius, params.arm, lo, hi, 1))

    return segs


def make_gate(mask: np.ndarray, size_wh: tuple, band_px: float) -> np.ndarray:
    """Body-mask gate for the displacement field: ~1 over the body AND a
    ``band_px``-wide margin outside it (the contour must keep moving there),
    feathering to 0 farther out so the displacement *rate* stays continuous —
    a hard cut would tear the background at the silhouette.

    The gate is smooth by construction, so the dilate+blur runs at a reduced
    working resolution (band capped at ~8px) and is upsampled — cost stays
    flat regardless of frame size."""
    w, h = size_wh
    shrink = max(band_px / 8.0, 1.0)
    sw, sh = max(int(w / shrink), 1), max(int(h / shrink), 1)
    g = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_LINEAR)
    b = int(round(band_px / shrink))
    if b >= 1:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * b + 1, 2 * b + 1))
        g = cv2.dilate(g, k)
        g = cv2.GaussianBlur(g, (0, 0), b * 0.7 + 0.5)
    if (sw, sh) != (w, h):
        g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(g, 0.0, 1.0).astype(np.float32)


def slim(
    frame_bgr: np.ndarray,
    res: PoseResult,
    params: ReshapeParams | None = None,
    state: dict | None = None,
    segs: list | None = None,
) -> np.ndarray:
    """Return a slimmed copy of the frame (CPU/numpy path; GLWarper is the GPU one).

    Pass precomputed ``segs`` (from ``build_segments``) to skip recomputing —
    e.g. when the caller also draws them; recomputing would double-apply EMA."""
    params = params or ReshapeParams()
    if segs is None:
        segs = build_segments(res, params, state)
    if not segs:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    ds = max(1, int(params.downscale))
    hh, ww = h // ds, w // ds

    # sample grid in full-res coordinates (coarse spacing when ds > 1)
    ys, xs = np.mgrid[0:hh, 0:ww].astype(np.float32)
    # 組成 2 * 2 pixel 的 block
    xs *= ds
    ys *= ds
    disp = np.zeros((hh, ww, 2), np.float32)
    # A, B = segment endpoints; radius = max effective distance; strength = max displacement scale;
    for A, B, radius, strength, lo, hi, mode in segs:
        _add_squeeze(disp, xs, ys, A, B, radius, strength, lo, hi, mode)

    if params.mask_gate and params.use_mask and res.mask is not None:
        max_r = max(s[2] for s in segs)
        gate = make_gate(res.mask, (ww, hh), max_r * params.mask_gate_band / ds)
        disp *= gate[..., None]

    if ds > 1:
        disp = cv2.resize(disp, (w, h), interpolation=cv2.INTER_LINEAR)

    map_x = np.tile(np.arange(w, dtype=np.float32), (h, 1)) + disp[..., 0]
    map_y = np.tile(np.arange(h, dtype=np.float32).reshape(-1, 1), (1, w)) + disp[..., 1]
    return cv2.remap(
        frame_bgr, map_x, map_y,
        interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )
