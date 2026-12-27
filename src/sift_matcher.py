"""OpenCV SIFT matching with RootSIFT normalization and adaptive Lowe ratio test for lunar imagery."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np


class SIFTMatchError(RuntimeError):
    """Raised when SIFT cannot produce usable correspondences."""


@dataclass
class SIFTResult:
    keypoints_a: list
    keypoints_b: list
    matches: list
    pts_a: np.ndarray
    pts_b: np.ndarray
    elapsed_sec: float
    n_keypoints_a: int
    n_keypoints_b: int
    n_candidates: int
    warnings: list[str] = field(default_factory=list)


def _apply_rootsift(descriptors: np.ndarray | None) -> np.ndarray | None:
    """Transform standard SIFT descriptors into RootSIFT (Hellinger kernel)."""
    if descriptors is None or len(descriptors) == 0:
        return descriptors
    # L1-normalize descriptors then square root
    eps = 1e-7
    l1_norm = np.linalg.norm(descriptors, ord=1, axis=1, keepdims=True)
    rootsift = np.sqrt(descriptors / (l1_norm + eps))
    return rootsift.astype(np.float32)


def match_sift(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    ratio: float = 0.78,
    max_features: int = 4000,
) -> SIFTResult:
    """Extract and match keypoints using RootSIFT with lunar surface optimization."""
    start = time.perf_counter()
    warnings: list[str] = []
    if gray_a.size == 0 or gray_b.size == 0:
        raise SIFTMatchError("SIFT received an empty image.")

    # Lunar surface optimization: lower contrast threshold to detect subtle crater rim textures
    sift = cv2.SIFT_create(
        nfeatures=max_features,
        nOctaveLayers=4,
        contrastThreshold=0.012,
        edgeThreshold=15,
        sigma=1.4,
    )
    kp_a, desc_a = sift.detectAndCompute(gray_a, None)
    kp_b, desc_b = sift.detectAndCompute(gray_b, None)
    kp_a = list(kp_a) if kp_a else []
    kp_b = list(kp_b) if kp_b else []

    if desc_a is None or desc_b is None or len(kp_a) < 2 or len(kp_b) < 2:
        return SIFTResult(
            keypoints_a=kp_a,
            keypoints_b=kp_b,
            matches=[],
            pts_a=np.zeros((0, 2), dtype=np.float64),
            pts_b=np.zeros((0, 2), dtype=np.float64),
            elapsed_sec=time.perf_counter() - start,
            n_keypoints_a=len(kp_a),
            n_keypoints_b=len(kp_b),
            n_candidates=0,
            warnings=["Insufficient SIFT keypoints detected on lunar surface."],
        )

    # Convert to RootSIFT for superior photometric & illumination invariant matching
    desc_a_root = _apply_rootsift(desc_a)
    desc_b_root = _apply_rootsift(desc_b)

    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    raw = matcher.knnMatch(desc_a_root, desc_b_root, k=2)

    # Two-tier adaptive Lowe ratio test for lunar terrain
    def filter_matches(test_ratio: float):
        good_m = []
        for pair in raw:
            if len(pair) < 2:
                continue
            m, n = pair
            if n.distance == 0:
                continue
            if m.distance < test_ratio * n.distance:
                good_m.append(m)
        return good_m

    good = filter_matches(ratio)
    # If standard ratio yields very few candidates, adaptively test relaxed threshold
    if len(good) < 12 and ratio < 0.84:
        relaxed = filter_matches(min(0.84, ratio + 0.08))
        if len(relaxed) > len(good):
            good = relaxed

    if len(good) < 4:
        warnings.append(
            f"Low SIFT candidate count ({len(good)} matches). Multi-scale or deep LoFTR is recommended for this sensor pair."
        )

    pts_a = np.array([kp_a[m.queryIdx].pt for m in good], dtype=np.float64).reshape(-1, 2) if good else np.zeros((0, 2), dtype=np.float64)
    pts_b = np.array([kp_b[m.trainIdx].pt for m in good], dtype=np.float64).reshape(-1, 2) if good else np.zeros((0, 2), dtype=np.float64)
    elapsed = time.perf_counter() - start
    return SIFTResult(
        keypoints_a=kp_a,
        keypoints_b=kp_b,
        matches=good,
        pts_a=pts_a,
        pts_b=pts_b,
        elapsed_sec=elapsed,
        n_keypoints_a=len(kp_a),
        n_keypoints_b=len(kp_b),
        n_candidates=len(good),
        warnings=warnings,
    )
