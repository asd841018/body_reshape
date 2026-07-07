# body_reshape

Offline tool: take a video (mp4/mov/…), **slim the waist/arms** with MediaPipe
pose + an OpenGL warp, and — if you also pass a face image — **swap that face**
onto every frame afterward (InsightFace + InSwapper, GPU).

```
read frame → BodyReshaper (waist/arm slim, GPU OpenGL shader)
           → FaceSwapper (optional, onnxruntime-CUDA + torch-CUDA paste-back)
           → write frame
```

## Usage

```bash
# body reshape only
python -m app --input in.mp4 --output out.mp4

# body reshape + face swap
python -m app --input in.mp4 --output out.mp4 --face me.jpg
```

Common options (`python -m app -h` for all):

| flag | default | meaning |
|------|---------|---------|
| `--waist` | `0.30` | waist slim strength (0 = off) |
| `--arm` | `0.28` | arm slim strength (0 = off) |
| `--no-reshape` | | disable body reshape (face-swap only) |
| `--pose-model` | `full` | `lite` (faster) / `full` |
| `--reshape-engine` | `gl` | `gl` (GPU shader) / `numpy` (CPU) |
| `--paste-engine` | `gpu` | face-swap paste-back: `gpu` (torch CUDA) / `cpu` |
| `--swap-all` | | swap every face (default: largest only) |
| `--stitch` | | stack original (top) over processed (bottom) to compare — output is 2× tall |
| `--inswapper` | source project path | path to `inswapper_128_fp16.onnx` |
| `--reshape-debug` | | overlay keypoints + applied radii |

> Output is **video-only** (audio is dropped by the OpenCV writer). Mux the
> original audio back with ffmpeg if needed:
> `ffmpeg -i out.mp4 -i in.mp4 -map 0:v -map 1:a -c copy final.mp4`

## Models

- **InSwapper** (`inswapper_128_fp16.onnx`, 277 MB) is referenced in place from
  the streaming project by default. Override with `--inswapper /path/...` or the
  `INSWAPPER_PATH` env var.
- **InsightFace** (`buffalo_l`) auto-downloads to `~/.insightface/models/`.
- **Pose** (`pose_landmarker_{full,lite}.task`) is vendored under
  `app/reshape/models/`.

## Install (into the project `.venv` via pip)

MediaPipe declares `opencv-contrib-python` (non-headless, needs `libGL`) as a
dependency, which breaks headless / Docker deploys. Install it **without deps**
so it reuses the headless `cv2`:

```bash
.venv/bin/pip install numpy opencv-python-headless moderngl \
    insightface onnxruntime-gpu
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install --no-deps mediapipe==0.10.35
.venv/bin/pip install absl-py flatbuffers protobuf sounddevice
```

## GPU / Docker note

The GL warp and the pose GPU delegate need EGL/GL from the NVIDIA driver
(`libEGL`, `libGLESv2`, `libGL`). In Docker expose graphics:

```
NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
```

Set `--reshape-engine numpy` (and `--paste-engine cpu`) to avoid GL/torch-CUDA
entirely, at a few ms/frame cost.
