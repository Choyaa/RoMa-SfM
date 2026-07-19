"""RoMaV2 pairwise matcher → sparse pixel correspondences."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


class RoMaV2PairMatcher:
    def __init__(
        self,
        setting: str = "mega1500",
        num_matches: int = 5000,
        compile_model: bool = False,
        min_confidence: float = 0.05,
        preserve_overlap_scores: bool = True,
        device: str = "cuda:0",
        seed: int = 0,
    ):
        torch.set_float32_matmul_precision("highest")
        from romav2 import RoMaV2

        cfg = RoMaV2.Cfg(compile=bool(compile_model))
        self.model = RoMaV2(cfg)
        self.model.apply_setting(setting)
        # Mega1500 normally clips every overlap prediction above 0.05 to 1.0.
        # That is useful for its benchmark sampler, but makes downstream
        # confidence filtering/ranking a no-op.  Preserve the continuous
        # overlap probabilities for SfM unless explicitly disabled.
        self.preserve_overlap_scores = bool(preserve_overlap_scores)
        if self.preserve_overlap_scores:
            self.model.threshold = None
        self.num_matches = int(num_matches)
        self.min_confidence = float(min_confidence)
        self.device = device
        self.seed = int(seed)
        if device.startswith("cuda") and torch.cuda.is_available():
            self.model = self.model.to(device)

    @torch.no_grad()
    def match_paths(self, path_a: Path | str, path_b: Path | str) -> dict[str, np.ndarray]:
        path_a = Path(path_a)
        path_b = Path(path_b)
        im_a = Image.open(path_a).convert("RGB")
        im_b = Image.open(path_b).convert("RGB")
        h_a, w_a = im_a.size[1], im_a.size[0]
        h_b, w_b = im_b.size[1], im_b.size[0]

        # RoMa's dense sampler is stochastic.  Derive a stable per-pair seed so
        # a resumed run that computes only missing q-q pairs produces the same
        # result as a clean run over the complete pair list.
        pair_digest = hashlib.sha256(
            f"{path_a.name}\0{path_b.name}".encode("utf-8")
        ).digest()
        pair_seed = (
            self.seed + int.from_bytes(pair_digest[:8], byteorder="little")
        ) % (2**31 - 1)
        random.seed(pair_seed)
        np.random.seed(pair_seed)
        torch.manual_seed(pair_seed)
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(pair_seed)

        preds = self.model.match(str(path_a), str(path_b))
        matches, conf, _, _ = self.model.sample(preds, self.num_matches)
        kpts_a, kpts_b = self.model.to_pixel_coordinates(matches, h_a, w_a, h_b, w_b)

        kpts_a = kpts_a.detach().float().cpu().numpy()
        kpts_b = kpts_b.detach().float().cpu().numpy()
        conf = conf.detach().float().cpu().numpy()

        keep = conf >= self.min_confidence
        return {
            "kpts0": kpts_a[keep],
            "kpts1": kpts_b[keep],
            "confidence": conf[keep],
        }


def match_pair_list(
    matcher: RoMaV2PairMatcher,
    pairs: list[tuple[Path, Path]],
    *,
    show_progress: bool = True,
    on_pair=None,
) -> dict[str, np.ndarray]:
    """Return raw matches keyed by 'path0 path1' with array (N,5)=x0,y0,x1,y1,conf.

    on_pair(key, arr) is called after each pair (e.g. to persist cache).
    """
    out: dict[str, np.ndarray] = {}
    interactive_progress = show_progress and sys.stderr.isatty()
    it = tqdm(pairs, desc="RoMaV2 match") if interactive_progress else pairs
    total = len(pairs)
    for pair_index, (p0, p1) in enumerate(it, start=1):
        res = matcher.match_paths(p0, p1)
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
                f"RoMaV2 match: {pair_index}/{total} pairs complete",
                file=sys.stderr,
                flush=True,
            )
    return out


def build_matcher_from_cfg(roma_cfg: dict[str, Any]) -> RoMaV2PairMatcher:
    return RoMaV2PairMatcher(
        setting=str(roma_cfg.get("setting", "mega1500")),
        num_matches=int(roma_cfg.get("num_matches", 5000)),
        compile_model=bool(roma_cfg.get("compile", False)),
        min_confidence=float(roma_cfg.get("min_confidence", 0.05)),
        preserve_overlap_scores=bool(
            roma_cfg.get("preserve_overlap_scores", True)
        ),
        device=str(roma_cfg.get("device", "cuda:0")),
        seed=int(roma_cfg.get("seed", 0)),
    )
