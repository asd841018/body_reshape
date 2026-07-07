"""Offline video pipeline: body reshape, then optional face swap.

    read frame -> BodyReshaper (waist/arm slim) -> FaceSwapper (if a face image
    was given) -> write frame

Body reshape runs first so the face is swapped onto the already-slimmed body.
The reshape warp is a GPU OpenGL shader; the face swap runs on onnxruntime-CUDA
with a torch-CUDA paste-back. Either stage is optional.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from . import config
from .reshape import BodyReshaper, ReshapeParams

logger = logging.getLogger(__name__)


def _stitch_frames(original: np.ndarray, processed: np.ndarray) -> np.ndarray:
    """Stack *original* (top) over *processed* (bottom) into one frame, labelled,
    so the before/after difference is visible side by side (vertically)."""
    combined = np.vstack([original, processed])
    h = original.shape[0]
    for text, y in (("original", 34), ("processed", h + 34)):
        cv2.putText(combined, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(combined, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return combined


def _open_writer(output_path: str, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps if fps > 0 else 30.0, size)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for: {output_path}")
    return writer


def run(
    input_path: str,
    output_path: str,
    face_path: str | None = None,
    *,
    reshape_enabled: bool = config.RESHAPE_ENABLED,
    waist: float = config.WAIST,
    arm: float = config.ARM,
    pose_model: str = config.POSE_MODEL,
    reshape_engine: str = config.RESHAPE_ENGINE,
    reshape_debug: bool = config.RESHAPE_DEBUG,
    inswapper_path: str = config.INSWAPPER_PATH,
    face_analysis_name: str = config.FACE_ANALYSIS_NAME,
    providers: list | None = None,
    paste_engine: str = config.PASTE_ENGINE,
    swap_all: bool = config.SWAP_ALL,
    stitch: bool = False,
) -> str:
    """Process *input_path*, writing the result to *output_path*.

    When *face_path* is given, the largest face in it is swapped onto every
    processed frame (after body reshape). With *stitch*, the output stacks the
    original frame over the processed one (vertically) for comparison. Returns
    *output_path*.
    """
    providers = providers or list(config.PROVIDERS)

    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # --- build the reshape stage (optional) ---
    reshaper = None
    if reshape_enabled and (waist > 0 or arm > 0):
        reshaper = BodyReshaper(
            params=ReshapeParams(waist=waist, arm=arm),
            model_variant=pose_model,
            engine=reshape_engine,
            debug_overlay=reshape_debug,
        )
        logger.info(
            "[Pipeline] Body reshape ON (engine=%s, pose=%s, waist=%s, arm=%s).",
            reshaper.engine, reshaper.pose.delegate, waist, arm,
        )
    else:
        logger.info("[Pipeline] Body reshape OFF.")

    # --- build the face-swap stage (optional) ---
    swapper = None
    source_face = None
    if face_path:
        from .faceswap import FaceSwapper  # lazy: reshape-only runs never import insightface

        fp = Path(face_path)
        if not fp.exists():
            raise FileNotFoundError(f"Face image not found: {face_path}")
        swapper = FaceSwapper(
            providers=providers,
            face_analysis_name=face_analysis_name,
            inswapper_path=inswapper_path,
            det_size=config.DET_SIZE,
            paste_engine=paste_engine,
        )
        face_img = cv2.imread(str(fp))
        if face_img is None:
            raise RuntimeError(f"Failed to load face image: {face_path}")
        source_face = swapper.get_source_face(face_img)
        logger.info("[Pipeline] Face swap ON (source=%s, paste=%s).", face_path, paste_engine)
    else:
        logger.info("[Pipeline] Face swap OFF (no face image).")

    if reshaper is None and swapper is None:
        raise ValueError("Nothing to do: body reshape is off and no face image was given.")

    # --- video I/O loop ---
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(
        "[Pipeline] Input: %dx%d @ %.3ffps, %d frames.%s",
        width, height, fps, total_frames,
        " (stitch: original over processed)" if stitch else "",
    )

    out_size = (width, height * 2) if stitch else (width, height)
    writer = _open_writer(output_path, fps, out_size)

    frame_idx = 0
    t0 = time.time()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            out = frame
            if reshaper is not None:
                # fps-based timestamp keeps the pose VIDEO tracker smooth;
                # fall back to the processor's monotonic clock if fps is bogus.
                ts = int(frame_idx * 1000 / fps) if fps > 0 else None
                out = reshaper.process(out, timestamp_ms=ts)
            if swapper is not None:
                out = swapper.swap_into(out, source_face, swap_all=swap_all)

            writer.write(_stitch_frames(frame, out) if stitch else out)
            frame_idx += 1
            if frame_idx % 100 == 0:
                elapsed = time.time() - t0
                logger.info(
                    "[Pipeline] %d/%s frames (%.1f fps).",
                    frame_idx, total_frames or "?", frame_idx / elapsed if elapsed else 0.0,
                )
    finally:
        cap.release()
        writer.release()
        if reshaper is not None:
            reshaper.close()

    logger.info(
        "[Pipeline] Done: %d frames -> %s (%.1fs).",
        frame_idx, output_path, time.time() - t0,
    )
    return output_path
