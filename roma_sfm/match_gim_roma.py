"""GIM-RoMa pairwise matcher → sparse pixel correspondences.

Uses the official GIM inference path from https://github.com/xuelunshen/gim
(`demo.py --model gim_roma`): pad → `RoMa.match` → `RoMa.sample` → unpad.
"""

from __future__ import annotations

import hashlib
import random
import warnings
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from tqdm import tqdm


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image {path}")
    return image[:, :, ::-1].copy()


def _resize_image(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """size is (width, height)."""
    h, w = image.shape[:2]
    interp = cv2.INTER_AREA
    if w < size[0] or h < size[1]:
        interp = cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=interp)


def _preprocess(
    image: np.ndarray,
    *,
    resize_max: int | None = None,
    dfactor: int = 8,
) -> tuple[torch.Tensor, np.ndarray]:
    """Match GIM `demo.preprocess`: float CHW in [0,1], divisible by dfactor.

    Returns (tensor CxHxW, scale_xy) where scale maps processed pixels → original.
    """
    image = image.astype(np.float32, copy=False)
    size = image.shape[:2][::-1]  # (w, h)

    if resize_max is not None:
        scale = resize_max / max(size)
        if scale < 1.0:
            size_new = tuple(int(round(x * scale)) for x in size)
            image = _resize_image(image, size_new)

    image_t = torch.from_numpy(image.transpose(2, 0, 1) / 255.0).float()
    size_new = tuple(int(x // dfactor * dfactor) for x in image_t.shape[-2:])
    image_t = TF.resize(image_t, size=size_new)
    # scale: original (w,h) / processed (w',h')
    scale = np.array(size, dtype=np.float64) / np.array(size_new[::-1], dtype=np.float64)
    return image_t, scale


def _load_gim_roma_state(checkpoint: Path) -> dict[str, Any]:
    state = torch.load(str(checkpoint), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"unexpected checkpoint format: {checkpoint}")
    cleaned: dict[str, Any] = {}
    for key, value in state.items():
        if key.startswith("model."):
            cleaned[key[len("model.") :]] = value
        else:
            cleaned[key] = value
    return cleaned


class GimRoMaPairMatcher:
    def __init__(
        self,
        checkpoint: Path | str,
        *,
        img_size: int = 672,
        num_matches: int = 5000,
        min_confidence: float = 0.05,
        resize_max: int | None = None,
        device: str = "cuda:0",
        seed: int = 0,
    ):
        from networks.roma.roma import RoMa
        from tools import get_padding_size

        self._get_padding_size = get_padding_size
        self.img_size = int(img_size)
        self.num_matches = int(num_matches)
        self.min_confidence = float(min_confidence)
        self.resize_max = None if resize_max in (None, 0) else int(resize_max)
        self.device = device
        self.seed = int(seed)
        self.checkpoint = Path(checkpoint)

        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                f"GIM-RoMa checkpoint not found: {self.checkpoint}. "
                "Download gim_roma_100h.ckpt into third_party/gim/weights/ "
                "(Google Drive / OneDrive links in the GIM README)."
            )

        self.model = RoMa(img_size=[self.img_size])
        self.model.load_state_dict(_load_gim_roma_state(self.checkpoint))
        self.model = self.model.eval()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            self.model = self.model.to(device)

    def _pair_seed(self, path_a: Path, path_b: Path) -> int:
        pair_digest = hashlib.sha256(
            f"{path_a.name}\0{path_b.name}".encode("utf-8")
        ).digest()
        return (
            self.seed + int.from_bytes(pair_digest[:8], byteorder="little")
        ) % (2**31 - 1)

    @torch.inference_mode()
    def match_paths(
        self,
        path_a: Path | str,
        path_b: Path | str,
        *,
        rgb0: np.ndarray | None = None,
        rgb1: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        path_a = Path(path_a)
        path_b = Path(path_b)

        pair_seed = self._pair_seed(path_a, path_b)
        random.seed(pair_seed)
        np.random.seed(pair_seed)
        torch.manual_seed(pair_seed)
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(pair_seed)

        image0, scale0 = _preprocess(
            _read_rgb(path_a) if rgb0 is None else rgb0,
            resize_max=self.resize_max,
        )
        image1, scale1 = _preprocess(
            _read_rgb(path_b) if rgb1 is None else rgb1,
            resize_max=self.resize_max,
        )
        image0 = image0.to(self.device)[None]
        image1 = image1.to(self.device)[None]

        width = height = self.img_size
        (
            orig_width0,
            orig_height0,
            pad_left0,
            pad_right0,
            pad_top0,
            pad_bottom0,
        ) = self._get_padding_size(image0, height, width)
        (
            orig_width1,
            orig_height1,
            pad_left1,
            pad_right1,
            pad_top1,
            pad_bottom1,
        ) = self._get_padding_size(image1, height, width)
        image0_ = F.pad(image0, (pad_left0, pad_right0, pad_top0, pad_bottom0))
        image1_ = F.pad(image1, (pad_left1, pad_right1, pad_top1, pad_bottom1))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dense_matches, dense_certainty = self.model.match(image0_, image1_)
            sparse_matches, mconf = self.model.sample(
                dense_matches, dense_certainty, self.num_matches
            )

        height0, width0 = image0_.shape[-2:]
        height1, width1 = image1_.shape[-2:]

        kpts0 = sparse_matches[:, :2]
        kpts0 = torch.stack(
            (
                width0 * (kpts0[:, 0] + 1) / 2,
                height0 * (kpts0[:, 1] + 1) / 2,
            ),
            dim=-1,
        )
        kpts1 = sparse_matches[:, 2:]
        kpts1 = torch.stack(
            (
                width1 * (kpts1[:, 0] + 1) / 2,
                height1 * (kpts1[:, 1] + 1) / 2,
            ),
            dim=-1,
        )

        kpts0 = kpts0 - kpts0.new_tensor((pad_left0, pad_top0))[None]
        kpts1 = kpts1 - kpts1.new_tensor((pad_left1, pad_top1))[None]
        mask = (
            (kpts0[:, 0] > 0)
            & (kpts0[:, 1] > 0)
            & (kpts1[:, 0] > 0)
            & (kpts1[:, 1] > 0)
            & (kpts0[:, 0] <= (orig_width0 - 1))
            & (kpts1[:, 0] <= (orig_width1 - 1))
            & (kpts0[:, 1] <= (orig_height0 - 1))
            & (kpts1[:, 1] <= (orig_height1 - 1))
        )
        kpts0 = kpts0[mask]
        kpts1 = kpts1[mask]
        mconf = mconf[mask]

        # Map from dfactor-resized space back to the original image pixels.
        scale0_t = kpts0.new_tensor(scale0)
        scale1_t = kpts1.new_tensor(scale1)
        kpts0 = kpts0 * scale0_t[None]
        kpts1 = kpts1 * scale1_t[None]

        kpts_a = kpts0.detach().float().cpu().numpy()
        kpts_b = kpts1.detach().float().cpu().numpy()
        conf = mconf.detach().float().cpu().numpy()

        keep = conf >= self.min_confidence
        return {
            "kpts0": kpts_a[keep],
            "kpts1": kpts_b[keep],
            "confidence": conf[keep],
        }


def match_pair_list(
    matcher: GimRoMaPairMatcher,
    pairs: list[tuple[Path, Path]],
    *,
    show_progress: bool = True,
    on_pair=None,
) -> dict[str, np.ndarray]:
    """Return raw matches keyed by 'path0 path1' with array (N,5)=x0,y0,x1,y1,conf.

    on_pair(key, arr) is called after each pair (e.g. to persist cache).
    Prefetches the next pair's RGB on a background thread while the GPU matches.
    """
    from concurrent.futures import Future, ThreadPoolExecutor

    out: dict[str, np.ndarray] = {}
    interactive_progress = show_progress and sys.stderr.isatty()
    pair_list = [(Path(p0), Path(p1)) for p0, p1 in pairs]
    it = tqdm(pair_list, desc="GIM-RoMa match") if interactive_progress else pair_list
    total = len(pair_list)

    def _load_rgb_pair(pair: tuple[Path, Path]):
        p0, p1 = pair
        return _read_rgb(p0), _read_rgb(p1)

    with ThreadPoolExecutor(max_workers=1) as pool:
        next_future: Future | None = (
            pool.submit(_load_rgb_pair, pair_list[0]) if pair_list else None
        )
        for pair_index, (p0, p1) in enumerate(it, start=1):
            assert next_future is not None
            rgb0, rgb1 = next_future.result()
            if pair_index < total:
                next_future = pool.submit(_load_rgb_pair, pair_list[pair_index])
            res = matcher.match_paths(p0, p1, rgb0=rgb0, rgb1=rgb1)
            if len(res["confidence"]) == 0:
                arr = np.zeros((0, 5), dtype=np.float64)
            else:
                arr = np.concatenate(
                    [
                        res["kpts0"],
                        res["kpts1"],
                        res["confidence"][:, None],
                    ],
                    axis=1,
                ).astype(np.float64)
            key = f"{p0} {p1}"
            out[key] = arr
            if on_pair is not None:
                on_pair(key, arr)
            if (
                show_progress
                and not interactive_progress
                and (pair_index % 1000 == 0 or pair_index == total)
            ):
                print(
                    f"GIM-RoMa match: {pair_index}/{total} pairs complete",
                    file=sys.stderr,
                    flush=True,
                )
    return out


def build_matcher_from_cfg(roma_cfg: dict[str, Any]) -> GimRoMaPairMatcher:
    from .paths import resolve_path

    checkpoint = roma_cfg.get(
        "checkpoint", "third_party/gim/weights/gim_roma_100h.ckpt"
    )
    return GimRoMaPairMatcher(
        checkpoint=resolve_path(checkpoint),
        img_size=int(roma_cfg.get("img_size", 672)),
        num_matches=int(roma_cfg.get("num_matches", 5000)),
        min_confidence=float(roma_cfg.get("min_confidence", 0.05)),
        resize_max=roma_cfg.get("resize_max"),
        device=str(roma_cfg.get("device", "cuda:0")),
        seed=int(roma_cfg.get("seed", 0)),
    )
