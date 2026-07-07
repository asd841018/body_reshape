"""Face swapping (InsightFace detection + InSwapper ONNX + ROI paste-back).

Ported from the streaming project's ``RealTimeSwapper``, stripped down to the
swap hot path only — the beauty/vintage filter + face-deform pipeline is not
part of this offline tool. Detection and the InSwapper 128 inference run on
onnxruntime (CUDA); the paste-back runs on torch CUDA (GPU) or OpenCV (CPU).

Unlike the streaming version, this runs in a single process (no forked stream
workers), so the GPU paste-back is allowed in the main process — the
fork-safety guard that forced CPU in ``MainProcess`` upstream is removed.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
from insightface.utils import face_align

logger = logging.getLogger(__name__)


class FaceSwapper:
    """Face swapper: detection, embedding, swap, and ROI paste-back."""

    def __init__(self, providers: list, face_analysis_name: str, inswapper_path: str,
                 det_size: tuple = (640, 640), ctx_id: int = 0,
                 paste_engine: str = "gpu"):
        self._providers = providers
        self._face_analysis_name = face_analysis_name
        self._det_size = det_size
        self._ctx_id = ctx_id
        # app: detection + recognition (source-face embedding).
        # app2: detection only (per-frame target faces) — the swap hot path.
        self.app = FaceAnalysis(name=face_analysis_name,
                                allowed_modules=["detection", "recognition"],
                                providers=providers)
        self.app2 = FaceAnalysis(name=face_analysis_name,
                                 allowed_modules=["detection"],
                                 providers=providers)
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)
        self.app2.prepare(ctx_id=ctx_id, det_size=det_size)
        self.swapper = insightface.model_zoo.get_model(inswapper_path, providers=providers)

        # Paste-back engine. torch CUDA is initialized lazily on first use.
        # _gpu_ready: None = not yet tried, True/False = resolved; _gpu holds
        # torch handles.
        self._paste_engine = (paste_engine or "cpu").lower()
        self._gpu_ready = None
        self._gpu = {}

    def get_source_face(self, img: np.ndarray):
        """Extract the largest face embedding from *img*."""
        faces = self.app.get(img)
        if not faces:
            raise RuntimeError("No face detected in source image.")
        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        return faces[0]

    def swap_into(self, frame_bgr: np.ndarray, src_face, swap_all: bool = False) -> np.ndarray:
        """Swap faces in *frame_bgr* with *src_face*."""
        faces = self.app2.get(frame_bgr)
        if not faces:
            return frame_bgr
        if not swap_all:
            faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
            faces = [faces[0]]
        out = frame_bgr
        for f in faces:
            try:
                out = self._swap_face(out, f, src_face)
            except Exception:
                continue
        return out

    def _swap_face(self, img: np.ndarray, target_face, src_face) -> np.ndarray:
        """ROI-optimized equivalent of ``INSwapper.get(..., paste_back=True)``.

        Produces the same blend as upstream's ``img_white`` mask path, but runs
        the paste-back warp / morphology / blur only inside the face ROI instead
        of the whole frame, so cost scales with face size, not frame resolution.
        The crop + ONNX inference are shared; the paste-back then runs on GPU
        (torch) or CPU (OpenCV) per ``paste_engine``.
        """
        sw = self.swapper
        input_size = sw.input_size  # (w, h), e.g. (128, 128)

        aimg, M = face_align.norm_crop2(img, target_face.kps, input_size[0])
        blob = cv2.dnn.blobFromImage(
            aimg, 1.0 / sw.input_std, input_size,
            (sw.input_mean, sw.input_mean, sw.input_mean), swapRB=True)
        latent = src_face.normed_embedding.reshape((1, -1))
        latent = np.dot(latent, sw.emap)
        latent /= np.linalg.norm(latent)
        pred = sw.session.run(
            sw.output_names,
            {sw.input_names[0]: blob, sw.input_names[1]: latent})[0]
        img_fake = pred.transpose((0, 2, 3, 1))[0]
        bgr_fake = np.clip(255 * img_fake, 0, 255).astype(np.uint8)[:, :, ::-1]

        H, W = img.shape[:2]
        box, IM, A, mask_size = self._roi_affine(M, W, H)
        if box[2] - box[0] <= 0 or box[3] - box[1] <= 0:
            return img

        if self._ensure_gpu_paste():
            try:
                return self._paste_gpu(img, np.ascontiguousarray(bgr_fake), A, mask_size, box)
            except Exception as e:
                logger.warning(f"[Swapper] GPU paste failed ({e}); CPU fallback this frame.")
        return self._paste_cpu(img, bgr_fake, IM, box)

    def _roi_affine(self, M: np.ndarray, W: int, H: int):
        """Compute the padded face ROI box, the inverse affine ``IM`` (crop->frame,
        for the CPU warp), the forward ROI-local affine ``A`` (ROI->crop, for GPU
        grid_sample), and ``mask_size`` from the warped-crop corner span."""
        crop_w, crop_h = self.swapper.input_size
        corners = np.array(
            [[0, 0], [crop_w - 1, 0], [crop_w - 1, crop_h - 1], [0, crop_h - 1]],
            dtype=np.float32).reshape(-1, 1, 2)
        IM = cv2.invertAffineTransform(M)
        pts = cv2.transform(corners, IM).reshape(-1, 2)
        x0f, y0f = pts.min(axis=0)
        x1f, y1f = pts.max(axis=0)
        # Pad generously so erode + Gaussian-blur support stay inside the ROI;
        # blur radius is ~mask_size/20 (~5% of face), 0.6x face span is ample.
        margin = int(0.6 * max(x1f - x0f, y1f - y0f)) + 8
        x0 = max(int(np.floor(x0f)) - margin, 0)
        y0 = max(int(np.floor(y0f)) - margin, 0)
        x1 = min(int(np.ceil(x1f)) + margin, W)
        y1 = min(int(np.ceil(y1f)) + margin, H)
        # Forward map ROI(x,y) -> frame(x+x0,y+y0) -> crop via M.
        A = M.astype(np.float32).copy()
        A[0, 2] = M[0, 0] * x0 + M[0, 1] * y0 + M[0, 2]
        A[1, 2] = M[1, 0] * x0 + M[1, 1] * y0 + M[1, 2]
        mask_size = int(np.sqrt(max(x1f - x0f, 1.0) * max(y1f - y0f, 1.0)))
        return (x0, y0, x1, y1), IM, A, mask_size

    def _paste_cpu(self, img: np.ndarray, bgr_fake: np.ndarray, IM: np.ndarray, box) -> np.ndarray:
        """OpenCV paste-back inside the ROI (the validated reference path)."""
        x0, y0, x1, y1 = box
        roi_w, roi_h = x1 - x0, y1 - y0
        crop_w, crop_h = self.swapper.input_size
        IM_roi = IM.copy()
        IM_roi[0, 2] -= x0
        IM_roi[1, 2] -= y0
        bgr_fake_roi = cv2.warpAffine(bgr_fake, IM_roi, (roi_w, roi_h), borderValue=0.0)
        img_mask = cv2.warpAffine(
            np.full((crop_h, crop_w), 255, dtype=np.float32),
            IM_roi, (roi_w, roi_h), borderValue=0.0)
        img_mask[img_mask > 20] = 255

        mask_h_inds, mask_w_inds = np.where(img_mask == 255)
        if len(mask_h_inds) == 0:
            return img
        mask_h = mask_h_inds.max() - mask_h_inds.min()
        mask_w = mask_w_inds.max() - mask_w_inds.min()
        mask_size = int(np.sqrt(mask_h * mask_w))

        k = max(mask_size // 10, 10)
        img_mask = cv2.erode(img_mask, np.ones((k, k), np.uint8), iterations=1)
        k = max(mask_size // 20, 5)
        img_mask = cv2.GaussianBlur(img_mask, (2 * k + 1, 2 * k + 1), 0)
        img_mask /= 255.0
        img_mask = img_mask[:, :, None]

        roi = img[y0:y1, x0:x1].astype(np.float32)
        merged = (img_mask * bgr_fake_roi + (1 - img_mask) * roi).astype(np.uint8)
        out = img.copy()
        out[y0:y1, x0:x1] = merged
        return out

    def _ensure_gpu_paste(self) -> bool:
        """Lazily bring up the torch CUDA paste-back on first frame; falls back to
        CPU permanently if torch/CUDA is unavailable.

        The streaming version refused GPU in ``MainProcess`` to avoid poisoning
        the CUDA context of subsequently-forked stream workers. This offline
        tool never forks, so that guard is dropped and the main process uses the
        GPU paste directly."""
        if self._gpu_ready is not None:
            return self._gpu_ready
        if self._paste_engine != "gpu":
            self._gpu_ready = False
            return False
        try:
            import torch
            import torch.nn.functional as F
            if not torch.cuda.is_available():
                raise RuntimeError("torch.cuda not available")
            dev = torch.device("cuda")
            crop_w, crop_h = self.swapper.input_size
            self._gpu = {
                "torch": torch, "F": F, "dev": dev,
                "white": torch.full((1, 1, crop_h, crop_w), 255.0, device=dev),
                "gauss": {},
            }
            self._gpu_ready = True
            logger.info("[Swapper] Paste-back engine: GPU (torch CUDA).")
        except Exception as e:
            logger.warning(f"[Swapper] GPU paste-back unavailable ({e}); using CPU.")
            self._gpu_ready = False
        return self._gpu_ready

    def _gauss1d(self, ksize: int):
        g = self._gpu["gauss"].get(ksize)
        if g is None:
            torch = self._gpu["torch"]
            sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8  # OpenCV's sigma=0 formula
            c = torch.arange(ksize, device=self._gpu["dev"], dtype=torch.float32) - (ksize - 1) / 2
            g = torch.exp(-(c ** 2) / (2 * sigma ** 2))
            g = g / g.sum()
            self._gpu["gauss"][ksize] = g
        return g

    def _blur_gpu(self, mask, k: int):
        """Separable, reflect-padded Gaussian blur matching cv2.GaussianBlur."""
        F = self._gpu["F"]
        ksize = 2 * k + 1
        g = self._gauss1d(ksize)
        mh = F.conv2d(F.pad(mask, (k, k, 0, 0), mode="reflect"), g.view(1, 1, 1, ksize))
        return F.conv2d(F.pad(mh, (0, 0, k, k), mode="reflect"), g.view(1, 1, ksize, 1))

    def _paste_gpu(self, img: np.ndarray, bgr_fake: np.ndarray, A: np.ndarray,
                   mask_size: int, box) -> np.ndarray:
        """torch CUDA paste-back: warpAffine->grid_sample, erode->-max_pool2d(-x),
        GaussianBlur->separable conv, blend->elementwise. Only the ROI moves
        across the PCIe bus (upload target ROI, download blended ROI)."""
        torch = self._gpu["torch"]
        F = self._gpu["F"]
        dev = self._gpu["dev"]
        x0, y0, x1, y1 = box
        roi_w, roi_h = x1 - x0, y1 - y0
        crop_w, crop_h = self.swapper.input_size

        fake_t = torch.from_numpy(bgr_fake).to(dev).permute(2, 0, 1).unsqueeze(0).float()
        roi_t = torch.from_numpy(np.ascontiguousarray(img[y0:y1, x0:x1])).to(dev) \
            .permute(2, 0, 1).unsqueeze(0).float()

        ys, xs = torch.meshgrid(
            torch.arange(roi_h, device=dev, dtype=torch.float32),
            torch.arange(roi_w, device=dev, dtype=torch.float32), indexing="ij")
        sx = A[0, 0] * xs + A[0, 1] * ys + A[0, 2]
        sy = A[1, 0] * xs + A[1, 1] * ys + A[1, 2]
        grid = torch.stack([2 * sx / (crop_w - 1) - 1, 2 * sy / (crop_h - 1) - 1], dim=-1).unsqueeze(0)

        fake_roi = F.grid_sample(fake_t, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        mask = F.grid_sample(self._gpu["white"], grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        mask = torch.where(mask > 20, torch.full_like(mask, 255.0), mask)

        ke = max(mask_size // 10, 10) | 1  # odd kernel -> symmetric stride-1 pooling
        mask = -F.max_pool2d(-mask, ke, stride=1, padding=ke // 2)
        mask = self._blur_gpu(mask, max(mask_size // 20, 5)) / 255.0

        blended = (mask * fake_roi + (1 - mask) * roi_t).clamp(0, 255).to(torch.uint8)
        merged = blended.squeeze(0).permute(1, 2, 0).contiguous().cpu().numpy()
        out = img.copy()
        out[y0:y1, x0:x1] = merged
        return out
