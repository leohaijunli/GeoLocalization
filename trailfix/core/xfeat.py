"""Lightweight XFeat MatcherBackend & vectorized mutual-NN cosine matcher.

Eliminates per-pair LightGlue Transformer overhead by pairing compact L2-normalized
descriptors (XFeat 64-D or ALIKED 128-D) with BLAS mutual-nearest-neighbor cosine
matching (< 1 ms per tile pair on CPU).

Supports two real XFeat execution modes:
- ONNX Runtime (`backend="onnx"`): loads `xfeat.onnx` (e.g. from `verlab/accelerated_features`
  export script) with SHA256 verification and configurable execution provider.
- PyTorch (`backend="torch"`): loads `verlab/accelerated_features` via `torch.hub`.
"""

from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path

import cv2
import numpy as np

from .matcher import source_pixels
from .types import Features


def _file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_normalize(desc: np.ndarray) -> np.ndarray:
    arr = np.asarray(desc, dtype=np.float32)
    if arr.ndim == 0 or arr.size == 0:
        width = arr.shape[-1] if arr.ndim >= 2 else 0
        return np.empty((0, width), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim > 2:
        # ONNX extractors such as RaCo-ALIKED return (1, N, D); keep point-major rows.
        arr = arr.reshape(-1, arr.shape[-1])
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


def mutual_nn_cosine_matches(
    q_desc: np.ndarray,
    r_desc: np.ndarray,
    *,
    min_cos: float = 0.82,
    max_ratio: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized mutual-nearest-neighbor cosine matching with optional Lowe ratio test.

    Returns integer index arrays `(q_idx, r_idx, cos_sim)` sorted by descending cosine similarity.
    """
    q = l2_normalize(q_desc)
    r = l2_normalize(r_desc)
    if len(q) == 0 or len(r) == 0:
        empty_i = np.empty((0,), dtype=np.int64)
        return empty_i, empty_i, np.empty((0,), dtype=np.float32)

    sim = q @ r.T  # (Nq, Nr) float32 BLAS SGEMM
    best_r_for_q = np.argmax(sim, axis=1)
    best_cos_q = sim[np.arange(len(q)), best_r_for_q]
    best_q_for_r = np.argmax(sim, axis=0)

    q_idx = np.arange(len(q), dtype=np.int64)
    mutual = best_q_for_r[best_r_for_q] == q_idx
    keep = mutual & (best_cos_q >= float(min_cos))

    if max_ratio is not None and len(r) >= 2 and np.any(keep):
        # Ratio test in chord distance d = sqrt(max(0, 2 - 2 * cos)).
        top2 = np.partition(sim, -2, axis=1)[:, -2:]
        c1 = np.maximum(top2[:, 1], top2[:, 0])
        c2 = np.minimum(top2[:, 1], top2[:, 0])
        d1 = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * c1))
        d2 = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * c2))
        ratio_ok = (d2 > 1e-6) & (d1 < float(max_ratio) * d2)
        keep &= ratio_ok

    sel_q = q_idx[keep]
    sel_r = best_r_for_q[keep].astype(np.int64)
    sel_cos = best_cos_q[keep].astype(np.float32)
    order = np.argsort(-sel_cos, kind="stable")
    return sel_q[order], sel_r[order], sel_cos[order]


def resolve_xfeat_onnx_outputs(output_names: list[str]) -> tuple[str, str, str | None]:
    """Map XFeat ONNX output tensor names to `(keypoints, descriptors, scores_or_heatmaps)`."""
    lower = {name.lower(): name for name in output_names}
    kp_key = next((lower[k] for k in ("keypoints", "mkpts", "kpts") if k in lower), None)
    desc_key = next((lower[k] for k in ("feats", "descriptors", "desc") if k in lower), None)
    score_key = next((lower[k] for k in ("scores", "heatmaps", "heatmap", "sc") if k in lower), None)
    if kp_key is None or desc_key is None:
        raise ValueError(f"Unsupported XFeat ONNX outputs: {output_names}")
    return kp_key, desc_key, score_key


def _prepare_rgb_tensor(gray: np.ndarray, long_edge: int, turns: int, divisor: int = 32):
    rot = gray if turns == 0 else np.ascontiguousarray(np.rot90(gray, turns))
    h, w = rot.shape[:2]
    if long_edge and max(h, w) > long_edge:
        scale = long_edge / max(h, w)
        gw = max(divisor, round(w * scale / divisor) * divisor)
        gh = max(divisor, round(h * scale / divisor) * divisor)
        img = cv2.resize(rot, (gw, gh), interpolation=cv2.INTER_AREA)
    else:
        gw = max(divisor, (w // divisor) * divisor)
        gh = max(divisor, (h // divisor) * divisor)
        img = rot if (gw, gh) == (w, h) else cv2.resize(rot, (gw, gh), interpolation=cv2.INTER_AREA)
    f = img.astype(np.float32) / 255.0
    rgb = np.broadcast_to(f[None, None], (1, 3, gh, gw)).copy()
    return rgb, (gw, gh)


def _select_top_k(xy: np.ndarray, desc: np.ndarray, scores: np.ndarray | None, top_k: int):
    xy = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
    desc = l2_normalize(np.asarray(desc, dtype=np.float32).reshape(len(xy), -1))
    if top_k > 0 and len(xy) > top_k:
        if scores is not None and scores.size == len(xy):
            idx = np.argsort(-scores.reshape(-1), kind="stable")[:top_k]
        else:
            idx = np.arange(top_k)
        xy, desc = xy[idx], desc[idx]
    return xy, desc


class XFeatMatcher:
    """XFeat sparse feature extractor + vectorized mutual-NN cosine matcher."""

    rotation_equivariant = False

    def __init__(
        self,
        *,
        backend: str = "onnx",
        model_path: Path | None = None,
        expected_sha256: str | None = None,
        threads: int = 4,
        provider: str = "CPUExecutionProvider",
        top_k: int = 2048,
        min_cos: float = 0.82,
        max_ratio: float | None = 0.92,
        device: str = "cpu",
    ):
        self.backend = backend
        self.top_k = int(top_k)
        self.min_cos = float(min_cos)
        self.max_ratio = None if max_ratio is None else float(max_ratio)

        if backend == "onnx":
            if model_path is None:
                raise ValueError("model_path is required when backend='onnx'")
            import onnxruntime as ort

            path = Path(model_path)
            digest = _file_sha256(path)
            if expected_sha256 and digest != expected_sha256.lower():
                raise ValueError(f"XFeat ONNX SHA256 mismatch: {digest}")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(threads)
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(str(path), opts, providers=[provider])
            self._input_name = self.session.get_inputs()[0].name
            out_names = [o.name for o in self.session.get_outputs()]
            self._kp_name, self._desc_name, self._score_name = resolve_xfeat_onnx_outputs(out_names)
            self.model_id = f"xfeat-onnx-k{self.top_k}"
            self.model_sha256 = {path.name: digest}
            self.runtime = f"onnxruntime-{ort.__version__}:{provider}"
        elif backend == "torch":
            import torch

            torch.set_num_threads(max(1, int(threads)))
            self._torch = torch
            self._device = device
            self._model = torch.hub.load(
                "verlab/accelerated_features", "XFeat", pretrained=True, trust_repo=True
            ).to(device).eval()
            self.model_id = f"xfeat-torch-k{self.top_k}"
            self.model_sha256 = {"xfeat-hub": f"verlab-accelerated_features-{device}"}
            self.runtime = f"torch-{torch.__version__}:{device}"
        else:
            raise ValueError(f"Unsupported XFeat backend: {backend}")

    def features(self, gray: np.ndarray, long_edge: int, turns: int = 0) -> Features:
        rgb, (gw, gh) = _prepare_rgb_tensor(gray, long_edge, turns, divisor=32)
        if self.backend == "onnx":
            outputs = [self._kp_name, self._desc_name] + ([self._score_name] if self._score_name else [])
            res = self.session.run(outputs, {self._input_name: rgb})
            raw_xy = np.asarray(res[0], dtype=np.float32)
            raw_desc = np.asarray(res[1], dtype=np.float32)
            raw_scores = np.asarray(res[2], dtype=np.float32) if self._score_name else None
            if raw_xy.ndim == 3:
                raw_xy = raw_xy[0]
            if raw_desc.ndim == 3:
                # Handle either (B, N, 64) or (B, 64, N).
                raw_desc = raw_desc[0]
                if raw_desc.shape[0] != len(raw_xy) and raw_desc.shape[1] == len(raw_xy):
                    raw_desc = raw_desc.T
            if raw_scores is not None and raw_scores.size != len(raw_xy):
                raw_scores = None  # Dense heatmap [B,1,H,W] — skip direct 1-D score sorting.
            xy_m, desc = _select_top_k(raw_xy, raw_desc, raw_scores, self.top_k)
        else:
            with self._torch.inference_mode():
                t = self._torch.from_numpy(rgb).to(self._device)
                out = self._model.detectAndCompute(t, top_k=self.top_k)[0]
                raw_xy = out["keypoints"].detach().cpu().numpy()
                raw_desc = out["descriptors"].detach().cpu().numpy()
                raw_scores = out.get("scores")
                scores_np = None if raw_scores is None else raw_scores.detach().cpu().numpy()
            xy_m, desc = _select_top_k(raw_xy, raw_desc, scores_np, self.top_k)

        if len(xy_m) == 0:
            e2 = np.empty((0, 2), dtype=np.float32)
            return Features(e2, e2, np.empty((0, 64), dtype=np.float32))
        xy_src = source_pixels(xy_m, gray.shape[:2], np.array([gw, gh], dtype=np.float32), turns)
        h, w = gray.shape[:2]
        norm = xy_src / np.array([max(w, 1), max(h, 1)], dtype=np.float32)
        return Features(xy_src.astype(np.float32), norm.astype(np.float32), desc.astype(np.float32))

    def pairs(self, query: Features, ref: Features) -> tuple[np.ndarray, np.ndarray]:
        qi, ri, _ = mutual_nn_cosine_matches(
            query.desc, ref.desc, min_cos=self.min_cos, max_ratio=self.max_ratio
        )
        if len(qi) == 0:
            e2 = np.empty((0, 2), dtype=np.float32)
            return e2, e2
        return query.xy[qi].astype(np.float32), ref.xy[ri].astype(np.float32)


class MutualNNAdapter:
    """Wrap any sparse extractor (e.g. RaCo-ALIKED) to replace LightGlue with MNN cosine matching.

    Preserves `model_id` and `model_sha256` from the wrapped backend so it can reuse existing
    MapStore feature caches with zero re-extraction cost.
    """

    def __init__(self, base, *, min_cos: float = 0.78, max_ratio: float | None = 0.90):
        self._base = base
        self.model_id = base.model_id
        self.model_sha256 = dict(base.model_sha256)
        self.runtime = f"{base.runtime}+mnn-cosine"
        self.rotation_equivariant = bool(base.rotation_equivariant)
        self.min_cos = float(min_cos)
        self.max_ratio = None if max_ratio is None else float(max_ratio)
        self.report_id = f"{base.model_id}-mnn"

    def features(self, gray: np.ndarray, long_edge: int, turns: int = 0) -> Features:
        return self._base.features(gray, long_edge, turns)

    def pairs(self, query: Features, ref: Features) -> tuple[np.ndarray, np.ndarray]:
        qi, ri, _ = mutual_nn_cosine_matches(
            query.desc, ref.desc, min_cos=self.min_cos, max_ratio=self.max_ratio
        )
        if len(qi) == 0:
            e2 = np.empty((0, 2), dtype=np.float32)
            return e2, e2
        return query.xy[qi].astype(np.float32), ref.xy[ri].astype(np.float32)
