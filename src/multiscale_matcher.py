"""Hierarchical Multi-Scale Pyramid Matcher for cross-sensor scale invariance (OHRC ↔ TMC ↔ IIRS)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .sift_matcher import match_sift


class MultiScaleMatchError(RuntimeError):
    """Raised when Multi-Scale matching fails."""


@dataclass
class MultiScaleResult:
    pts_a: np.ndarray
    pts_b: np.ndarray
    n_candidates: int
    elapsed_sec: float
    best_scale_ratio: float
    octave_matches: dict[float, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def match_multiscale(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    scale_levels: tuple[float, ...] = (1.0, 0.5, 0.25),
    ratio: float = 0.75,
    min_matches_per_octave: int = 4,
) -> MultiScaleResult:
    """Match across multiple image resolution pyramids.

    Specifically addresses scale differences between OHRC (0.25m), TMC-2 (5m), and IIRS (80m)
    by systematically searching scale space and projecting candidate correspondences back to
    the base coordinate system.
    """
    start = time.perf_counter()
    warnings: list[str] = []

    all_pts_a: list[np.ndarray] = []
    all_pts_b: list[np.ndarray] = []
    octave_counts: dict[float, int] = {}

    h_a, w_a = gray_a.shape[:2]

    for scale in scale_levels:
        if scale == 1.0:
            scaled_a = gray_a
        else:
            new_w = max(64, int(round(w_a * scale)))
            new_h = max(64, int(round(h_a * scale)))
            scaled_a = cv2.resize(gray_a, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Match scaled A against base B
        res = match_sift(scaled_a, gray_b, ratio=ratio)
        if res.n_candidates >= min_matches_per_octave:
            # Re-project points from scaled_a back to original gray_a coordinate system
            pts_a_unscaled = res.pts_a / float(scale)
            all_pts_a.append(pts_a_unscaled)
            all_pts_b.append(res.pts_b)
            octave_counts[scale] = res.n_candidates
        else:
            octave_counts[scale] = res.n_candidates

    # Also test scaling B relative to A (for opposite sensor resolution hierarchy)
    h_b, w_b = gray_b.shape[:2]
    for scale in (0.707, 0.5, 0.25):
        new_w = max(64, int(round(w_b * scale)))
        new_h = max(64, int(round(h_b * scale)))
        scaled_b = cv2.resize(gray_b, (new_w, new_h), interpolation=cv2.INTER_AREA)
        res = match_sift(gray_a, scaled_b, ratio=ratio)
        if res.n_candidates >= min_matches_per_octave:
            pts_b_unscaled = res.pts_b / float(scale)
            all_pts_a.append(res.pts_a)
            all_pts_b.append(pts_b_unscaled)
            octave_counts[1.0 / scale] = res.n_candidates

    if not all_pts_a:
        return MultiScaleResult(
            pts_a=np.zeros((0, 2), dtype=np.float32),
            pts_b=np.zeros((0, 2), dtype=np.float32),
            n_candidates=0,
            elapsed_sec=time.perf_counter() - start,
            best_scale_ratio=1.0,
            octave_matches=octave_counts,
            warnings=["No cross-octave scale matches exceeded the threshold."],
        )

    merged_a = np.vstack(all_pts_a)
    merged_b = np.vstack(all_pts_b)

    # Spatial deduplication of point correspondences
    dedup_a, dedup_b = _deduplicate_matches(merged_a, merged_b, dist_thresh=2.0)

    best_scale = max(octave_counts, key=octave_counts.get) if octave_counts else 1.0

    return MultiScaleResult(
        pts_a=dedup_a,
        pts_b=dedup_b,
        n_candidates=len(dedup_a),
        elapsed_sec=time.perf_counter() - start,
        best_scale_ratio=float(best_scale),
        octave_matches=octave_counts,
        warnings=warnings,
    )


def _deduplicate_matches(
    pts_a: np.ndarray, pts_b: np.ndarray, dist_thresh: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    if len(pts_a) <= 1:
        return pts_a, pts_b

    keep = []
    seen = []

    for i in range(len(pts_a)):
        pa = pts_a[i]
        pb = pts_b[i]
        is_dup = False
        for sa, sb in seen:
            if np.linalg.norm(pa - sa) < dist_thresh and np.linalg.norm(pb - sb) < dist_thresh:
                is_dup = True
                break
        if not is_dup:
            seen.append((pa, pb))
            keep.append(i)

    return pts_a[keep], pts_b[keep]
