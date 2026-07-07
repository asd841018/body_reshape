"""Phase 2 (GPU) — the slimming warp as an OpenGL fragment shader.

Same "squeeze toward segment" math as ``warp.slim``, but the per-pixel
displacement AND the resampling run in one fragment-shader pass on the GPU
(headless EGL via moderngl). Field-build + remap collapse into a single draw,
so it runs at full resolution in ~1-2ms — the production-filter approach.

Reuse one ``GLWarper`` for a whole stream: it keeps the GL context, program,
fullscreen quad, input texture and FBO warm across frames. Feed it the segments
from ``warp.build_segments`` (or call ``GLWarper.slim``).
"""

from __future__ import annotations

import numpy as np
import moderngl

from .pose import PoseResult
from .warp import ReshapeParams, build_segments, make_gate

MAXSEG = 8

_VERT = """
#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_FRAG = """
#version 330
#define MAXSEG 8
#define PI 3.141592653589793
uniform sampler2D tex;
uniform sampler2D mask_tex;   // feathered body gate (Phase 3), unit 1
uniform int use_mask;
uniform vec2 res;
uniform int n_seg;
uniform vec2 segA[MAXSEG];
uniform vec2 segB[MAXSEG];
uniform float radius[MAXSEG];
uniform float strength[MAXSEG];
uniform float lo[MAXSEG];
uniform float hi[MAXSEG];
uniform int mode[MAXSEG];
in vec2 v_uv;
out vec4 frag;

float long_window(float t, float l, float h, int m) {
    if (t < l || t > h) return 0.0;
    if (m == 0) {                                  // waist: cosine bump
        float c = (l + h) * 0.5;
        float hw = (h - l) * 0.5 + 1e-6;
        return 0.5 + 0.5 * cos(PI * clamp((t - c) / hw, -1.0, 1.0));
    }
    float f = (h - l) * 0.25 + 1e-6;               // arm: feathered trapezoid
    float tri = min(clamp((t - l) / f, 0.0, 1.0), clamp((h - t) / f, 0.0, 1.0));
    return 0.5 - 0.5 * cos(PI * clamp(tri, 0.0, 1.0));
}

void main() {
    vec2 P = v_uv * res;                           // this pixel, in image coords
    vec2 disp = vec2(0.0);
    for (int i = 0; i < n_seg; i++) {
        vec2 AB = segB[i] - segA[i];
        float L2 = dot(AB, AB) + 1e-6;
        float t = dot(P - segA[i], AB) / L2;       // projection along the axis
        vec2 perp = P - (segA[i] + t * AB);        // perpendicular offset (outward)
        float wn = clamp(length(perp) / (radius[i] + 1e-6), 0.0, 1.0);
        float w_perp = 1.0 - (wn * wn * (3.0 - 2.0 * wn));   // smoothstep falloff
        float s = strength[i] * w_perp * long_window(t, lo[i], hi[i], mode[i]);
        disp += perp * s;                          // outward -> samples farther -> slimmer
    }
    float g = 1.0;                                 // body gate: bg stays rigid
    if (use_mask == 1) g = texture(mask_tex, v_uv).r;
    frag = texture(tex, clamp((P + disp * g) / res, 0.0, 1.0));
}
"""


class GLWarper:
    """GPU fragment-shader implementation of ``warp.slim``."""

    def __init__(self):
        self.ctx = self._make_context()
        self.prog = self.ctx.program(vertex_shader=_VERT, fragment_shader=_FRAG)
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4")
        self._vbo = self.ctx.buffer(quad.tobytes())
        self._vao = self.ctx.simple_vertex_array(self.prog, self._vbo, "in_pos")
        self._size = None
        self._tex = self._color = self._fbo = None
        self._gate_tex = None
        self._gate_size = None
        self.prog["mask_tex"].value = 1
        self.prog["use_mask"].value = 0

    @staticmethod
    def _make_context():
        try:
            return moderngl.create_context(standalone=True, backend="egl", require=330)
        except Exception:
            return moderngl.create_standalone_context(require=330)

    def _ensure_size(self, w: int, h: int) -> None:
        if self._size == (w, h):
            return
        for obj in (self._tex, self._color, self._fbo):
            if obj is not None:
                obj.release()
        self._tex = self.ctx.texture((w, h), 3)
        self._tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._tex.repeat_x = self._tex.repeat_y = False  # clamp-to-edge
        self._color = self.ctx.texture((w, h), 3)
        self._fbo = self.ctx.framebuffer(color_attachments=[self._color])
        self.prog["res"].value = (float(w), float(h))
        self._size = (w, h)

    def _set_segments(self, segs: list) -> None:
        n = min(len(segs), MAXSEG)
        A = np.zeros((MAXSEG, 2), "f4")
        B = np.zeros((MAXSEG, 2), "f4")
        R = np.ones((MAXSEG,), "f4")
        S = np.zeros((MAXSEG,), "f4")
        LO = np.zeros((MAXSEG,), "f4")
        HI = np.ones((MAXSEG,), "f4")
        MODE = np.zeros((MAXSEG,), "i4")
        for i, (a, b, radius, strength, lo, hi, mode) in enumerate(segs[:n]):
            A[i] = a
            B[i] = b
            R[i], S[i], LO[i], HI[i], MODE[i] = radius, strength, lo, hi, mode
        self.prog["n_seg"].value = n
        self.prog["segA"].write(A.tobytes())
        self.prog["segB"].write(B.tobytes())
        self.prog["radius"].write(R.tobytes())
        self.prog["strength"].write(S.tobytes())
        self.prog["lo"].write(LO.tobytes())
        self.prog["hi"].write(HI.tobytes())
        self.prog["mode"].write(MODE.tobytes())

    def _set_gate(self, gate: np.ndarray | None) -> None:
        if gate is None:
            self.prog["use_mask"].value = 0
            return
        gh, gw = gate.shape[:2]
        if self._gate_size != (gw, gh):
            if self._gate_tex is not None:
                self._gate_tex.release()
            self._gate_tex = self.ctx.texture((gw, gh), 1, dtype="f4")
            self._gate_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._gate_tex.repeat_x = self._gate_tex.repeat_y = False
            self._gate_size = (gw, gh)
        self._gate_tex.write(np.ascontiguousarray(gate).tobytes())
        self._gate_tex.use(1)
        self.prog["use_mask"].value = 1

    def warp(self, frame_bgr: np.ndarray, segs: list,
             gate: np.ndarray | None = None) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        self._ensure_size(w, h)
        if not segs:
            return frame_bgr
        self._tex.write(np.ascontiguousarray(frame_bgr).tobytes())
        self._tex.use(0)
        self.prog["tex"].value = 0
        self._set_segments(segs)
        self._set_gate(gate)
        self._fbo.use()
        self.ctx.clear(0.0, 0.0, 0.0)
        self._vao.render(moderngl.TRIANGLE_STRIP)
        out = np.frombuffer(self._fbo.read(components=3), np.uint8).reshape(h, w, 3)
        return out.copy()

    def slim(self, frame_bgr, res: PoseResult,
             params: ReshapeParams | None = None, state: dict | None = None,
             segs: list | None = None):
        params = params or ReshapeParams()
        if segs is None:
            segs = build_segments(res, params, state)
        gate = None
        if segs and params.mask_gate and params.use_mask and res.mask is not None:
            h, w = frame_bgr.shape[:2]
            gds = 4  # gate is smooth — build it at 1/4 res, GPU upsamples
            max_r = max(s[2] for s in segs)
            gate = make_gate(res.mask, (max(w // gds, 1), max(h // gds, 1)),
                             max_r * params.mask_gate_band / gds)
        return self.warp(frame_bgr, segs, gate)

    def close(self) -> None:
        self.ctx.release()

    def __enter__(self) -> "GLWarper":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
