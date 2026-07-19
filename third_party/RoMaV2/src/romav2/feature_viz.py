from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().numpy()


def _minmax01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = x.astype(np.float32)
    lo = float(np.nanmin(x))
    hi = float(np.nanmax(x))
    return (x - lo) / (hi - lo + eps)


def _as_uint8_rgb(img01: np.ndarray) -> np.ndarray:
    img01 = np.clip(img01, 0.0, 1.0)
    if img01.ndim == 2:
        img01 = np.repeat(img01[..., None], 3, axis=-1)
    if img01.shape[-1] == 1:
        img01 = np.repeat(img01, 3, axis=-1)
    if img01.shape[-1] != 3:
        raise ValueError(f"Expected HxWx3, got {img01.shape=}")
    return (img01 * 255.0 + 0.5).astype(np.uint8)


def save_png(path: str | Path, img01: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_as_uint8_rgb(img01)).save(path)


def feature_to_energy01(feat_bhwd: torch.Tensor) -> np.ndarray:
    """Per-pixel L2 energy map in [0,1], returns HxW float32."""
    if feat_bhwd.ndim != 4:
        raise ValueError(f"Expected BHWD tensor, got {feat_bhwd.shape=}")
    energy = torch.linalg.vector_norm(feat_bhwd.float(), dim=-1)  # B,H,W
    energy = energy[0]
    return _minmax01(_to_numpy(energy))


def feature_to_pca_rgb01(feat_bhwd: torch.Tensor, max_pixels: int = 200_000) -> np.ndarray:
    """PCA(3) over channels, returns HxWx3 float32 in [0,1]. Uses image 0 in batch."""
    if feat_bhwd.ndim != 4:
        raise ValueError(f"Expected BHWD tensor, got {feat_bhwd.shape=}")
    x = feat_bhwd[0].float()  # H,W,D
    H, W, D = x.shape
    x2 = x.reshape(H * W, D)
    x2 = x2 - x2.mean(dim=0, keepdim=True)

    n = x2.shape[0]
    if n > max_pixels:
        idx = torch.randperm(n, device=x2.device)[:max_pixels]
        x_fit = x2[idx]
    else:
        x_fit = x2

    # Compute PCA via SVD on a subsample, then project full.
    # x_fit: N x D
    try:
        _, _, v = torch.linalg.svd(x_fit, full_matrices=False)
    except RuntimeError:
        # fallback: move to cpu for stability
        x_fit_cpu = x_fit.cpu()
        _, _, v_cpu = torch.linalg.svd(x_fit_cpu, full_matrices=False)
        v = v_cpu.to(x2.device)

    comps = v[:3].T  # D x 3
    y = x2 @ comps  # (H*W) x 3
    y = y.reshape(H, W, 3)
    y_np = _to_numpy(y)
    # normalize each component independently then stack
    out = np.stack([_minmax01(y_np[..., i]) for i in range(3)], axis=-1)
    return out


def _spatial_grads(img01_hw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # simple forward differences, padded to original size
    gx = np.zeros_like(img01_hw, dtype=np.float32)
    gy = np.zeros_like(img01_hw, dtype=np.float32)
    gx[:, :-1] = img01_hw[:, 1:] - img01_hw[:, :-1]
    gy[:-1, :] = img01_hw[1:, :] - img01_hw[:-1, :]
    return gx, gy


def structure_score(img01_hw: np.ndarray) -> float:
    """Higher => more spatial structure (proxy for geometric usefulness)."""
    gx, gy = _spatial_grads(img01_hw)
    g = np.sqrt(gx * gx + gy * gy)
    return float(np.mean(g))


def corner_score(img01_hw: np.ndarray, k: float = 0.04) -> float:
    """
    Lightweight Harris-like cornerness proxy.
    We do not blur to avoid extra deps; this is a coarse ranking signal.
    """
    gx, gy = _spatial_grads(img01_hw)
    Ixx = gx * gx
    Iyy = gy * gy
    Ixy = gx * gy
    det = Ixx * Iyy - Ixy * Ixy
    trace = Ixx + Iyy
    R = det - k * (trace * trace)
    return float(np.mean(np.maximum(R, 0.0)))


def cosine_consistency(
    featA_bhwd: torch.Tensor,
    featB_bhwd: torch.Tensor,
    warp_AB_bhw2: torch.Tensor,
    overlapA_bhw1: torch.Tensor | None = None,
) -> float:
    """
    Warp B to A using warp_AB, then compute mean cosine similarity over pixels.
    All tensors must be same spatial resolution.
    """
    if featA_bhwd.shape[:3] != featB_bhwd.shape[:3]:
        raise ValueError("featA and featB must have same H,W")
    if warp_AB_bhw2.shape[:3] != featA_bhwd.shape[:3]:
        raise ValueError("warp_AB must match feature resolution")

    A = featA_bhwd.float()
    B = featB_bhwd.float()
    A = F.normalize(A, dim=-1)
    B = F.normalize(B, dim=-1)

    B_chw = B.permute(0, 3, 1, 2)  # B,D,H,W
    B_warp = F.grid_sample(B_chw, warp_AB_bhw2, mode="bilinear", align_corners=False)
    B_warp = B_warp.permute(0, 2, 3, 1)  # B,H,W,D

    sim = (A * B_warp).sum(dim=-1)  # B,H,W
    if overlapA_bhw1 is not None:
        w = overlapA_bhw1[..., 0].float().clamp(min=0.0, max=1.0)
        num = (sim * w).sum()
        den = w.sum().clamp_min(1e-6)
        return float((num / den).detach().cpu())
    return float(sim.mean().detach().cpu())


def resize_warp(
    warp_bhw2: torch.Tensor, target_h: int, target_w: int
) -> torch.Tensor:
    """Interpolate a BH W 2 normalized warp field to target resolution."""
    if warp_bhw2.ndim != 4 or warp_bhw2.shape[-1] != 2:
        raise ValueError(f"Expected BxHxWx2 warp, got {warp_bhw2.shape=}")
    x = warp_bhw2.permute(0, 3, 1, 2)  # B,2,H,W
    x = F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
    return x.permute(0, 2, 3, 1).contiguous()


@dataclass(frozen=True)
class Captured:
    name: str
    tensor: torch.Tensor


class HookBank:
    def __init__(self):
        self.captured: list[Captured] = []
        self._handles: list[Any] = []

    def add(self, module: torch.nn.Module, name: str, fn: Callable[[Any], torch.Tensor] | None = None):
        def _hook(_m, _inp, out):
            t = fn(out) if fn is not None else out
            if isinstance(t, torch.Tensor):
                self.captured.append(Captured(name=name, tensor=t))

        self._handles.append(module.register_forward_hook(_hook))

    def clear(self):
        self.captured.clear()

    def close(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()

