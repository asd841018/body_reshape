"""Command-line entry point.

    python -m app --input in.mp4 --output out.mp4 [--face face.jpg]

Body reshape (waist/arm slimming) runs by default; pass ``--face`` to also swap
the face from an image onto every frame (applied after reshape).
"""
from __future__ import annotations

import argparse
import logging
import sys

from . import config
from .pipeline import run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="app",
        description="Body reshape (waist/arm slimming) + optional face swap for a video.",
    )
    p.add_argument("-i", "--input", required=True, help="input video (mp4/mov/...)")
    p.add_argument("-o", "--output", required=True, help="output video path (.mp4)")
    p.add_argument("-f", "--face", default=None,
                   help="optional source face image; enables face swap after reshape")

    g = p.add_argument_group("body reshape")
    g.add_argument("--no-reshape", action="store_true", help="disable body reshape")
    g.add_argument("--waist", type=float, default=config.WAIST,
                   help=f"waist slim strength, 0=off (default {config.WAIST})")
    g.add_argument("--arm", type=float, default=config.ARM,
                   help=f"arm slim strength, 0=off (default {config.ARM})")
    g.add_argument("--pose-model", choices=["lite", "full"], default=config.POSE_MODEL,
                   help=f"pose model variant (default {config.POSE_MODEL})")
    g.add_argument("--reshape-engine", choices=["gl", "numpy"], default=config.RESHAPE_ENGINE,
                   help=f"warp engine (default {config.RESHAPE_ENGINE})")
    g.add_argument("--reshape-debug", action="store_true",
                   help="overlay keypoints + applied radii")

    s = p.add_argument_group("face swap")
    s.add_argument("--inswapper", default=config.INSWAPPER_PATH,
                   help="path to inswapper_128 ONNX (default: source project)")
    s.add_argument("--paste-engine", choices=["gpu", "cpu"], default=config.PASTE_ENGINE,
                   help=f"paste-back engine (default {config.PASTE_ENGINE})")
    s.add_argument("--swap-all", action="store_true",
                   help="swap every detected face (default: largest only)")

    p.add_argument("--stitch", action="store_true",
                   help="stack the original over the processed frame (vertically) for comparison")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        run(
            input_path=args.input,
            output_path=args.output,
            face_path=args.face,
            reshape_enabled=not args.no_reshape,
            waist=args.waist,
            arm=args.arm,
            pose_model=args.pose_model,
            reshape_engine=args.reshape_engine,
            reshape_debug=args.reshape_debug,
            inswapper_path=args.inswapper,
            paste_engine=args.paste_engine,
            swap_all=args.swap_all,
            stitch=args.stitch,
        )
    except Exception as e:
        logging.getLogger("app").error("Failed: %s", e, exc_info=args.verbose)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
