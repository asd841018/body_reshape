"""High-level body-reshape processor used by the streaming worker.

One ``BodyReshaper`` per worker process: it owns the stateful pose tracker and
the GL warp context, and turns each already-face-swapped BGR frame into a
slimmed one. ``process`` is a single call the worker can drop into its loop.
"""

from __future__ import annotations

import time

import numpy as np

from .drawing import draw_debug
from .pose import PoseEstimator
from .warp import ReshapeParams, build_segments, slim


class BodyReshaper:
    def __init__(
        self,
        params: ReshapeParams | None = None,
        model_variant: str = "full",
        delegate: str = "gpu",
        engine: str = "gl",
        segmentation: bool = False,  # mask-measured radii + background gate (~+3ms on GPU)
        debug_overlay: bool = False,  # draw keypoints + applied radius circles
    ):
        self.debug_overlay = debug_overlay
        self.params = params or ReshapeParams()
        self.pose = PoseEstimator(
            variant=model_variant, delegate=delegate, segmentation=segmentation
        )
        self.warper = None
        if engine == "gl":
            from .warp_gl import GLWarper  # lazy: numpy mode needs no GL stack
            self.warper = GLWarper()
        self.engine = "gl" if self.warper is not None else "numpy"
        self._last_ts = -1
        self._smooth_state: dict = {}  # EMA of mask-measured widths across frames

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> np.ndarray:
        """Slim waist/arms in ``frame_bgr`` (BGR uint8). Returns the original
        frame unchanged when no person is detected."""
        if timestamp_ms is None:
            timestamp_ms = int(time.monotonic() * 1000)
        if timestamp_ms <= self._last_ts:  # VIDEO mode needs strictly increasing ts
            timestamp_ms = self._last_ts + 1
        self._last_ts = timestamp_ms

        res = self.pose.process(frame_bgr, timestamp_ms)
        if not res.found:
            return frame_bgr
        # build segs once and hand them to the warp: recomputing inside slim()
        # would apply the width-EMA twice per frame
        segs = build_segments(res, self.params, self._smooth_state)
        if self.warper is not None:
            out = self.warper.slim(frame_bgr, res, self.params, segs=segs)
        else:
            out = slim(frame_bgr, res, self.params, segs=segs)
        if self.debug_overlay:
            out = draw_debug(out, res, segs)
        return out

    def close(self) -> None:
        try:
            self.pose.close()
        finally:
            if self.warper is not None:
                self.warper.close()
