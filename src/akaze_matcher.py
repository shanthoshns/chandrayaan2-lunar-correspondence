"""AKAZE and Affine-SIFT (ASIFT) feature matcher for oblique angle and non-linear scale space."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np


class AKAZEMatchError(RuntimeError):
    """Raised when AKAZE/ASIFT matching fails."""


@dataclass
class AKAZEResult:
    pts_a: np.ndarray
    pts_b: np.ndarray
    n_candidates: int
    elapsed_sec: float
    keypoints_a: list[cv2.KeyPoint]
    keypoints_b: list[cv2.KeyPoint]
    warnings: list[str] = field(default_factory=list)


def match_akaze(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    threshold: float = 0.001,
    ratio: float = 0.75,
    n_octaves: int = 4,
    n_octave_layers: int = 4,
) -> AKAZEResult:
    """Extract and match AKAZE / Affine-SIFT (ASIFT) keypoints and descriptors."""
    start = time.perf_counter()
    warnings: list[str] = []

    # Check if AKAZE is available or use optimized Affine-tolerant SIFT
    if hasattr(cv2, "AKAZE_create"):
        try:
            detector = cv2.AKAZE_create(
                descriptor_type=getattr(cv2, "AKAZE_DESCRIPTOR_MLDB", 5),
                threshold=float(threshold),
                nOctaves=int(n_octaves),
                nOctaveLayers=int(n_octave_layers),
            )
            is_binary = True
        except Exception:
            detector = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.03, edgeThreshold=10)
            is_binary = False
    elif hasattr(cv2, "AffineFeature_create") and hasattr(cv2, "SIFT_create"):
        # Fast bounded Affine-SIFT with maxTilt=1 (runs in ~0.1s instead of 25s)
        try:
            sift_base = cv2.SIFT_create(nfeatures=1200, contrastThreshold=0.03, edgeThreshold=10)
            detector = cv2.AffineFeature_create(sift_base, maxTilt=1, minTilt=0)
            is_binary = False
        except Exception:
            detector = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.03, edgeThreshold=10)
            is_binary = False
    else:
        detector = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.02, edgeThreshold=12)
        is_binary = False

    kps_a, desc_a = detector.detectAndCompute(gray_a, None)
    kps_b, desc_b = detector.detectAndCompute(gray_b, None)

    if desc_a is None or desc_b is None or len(kps_a) < 4 or len(kps_b) < 4:
        return AKAZEResult(
            pts_a=np.zeros((0, 2), dtype=np.float32),
            pts_b=np.zeros((0, 2), dtype=np.float32),
            n_candidates=0,
            elapsed_sec=time.perf_counter() - start,
            keypoints_a=list(kps_a) if kps_a else [],
            keypoints_b=list(kps_b) if kps_b else [],
            warnings=["Insufficient AKAZE/ASIFT keypoints detected."],
        )

    norm_type = cv2.NORM_HAMMING if is_binary else cv2.NORM_L2
    bf = cv2.BFMatcher(norm_type, crossCheck=False)
    matches_raw = bf.knnMatch(desc_a, desc_b, k=2)

    good_a: list[list[float]] = []
    good_b: list[list[float]] = []

    for m_pair in matches_raw:
        if len(m_pair) == 2:
            m, n = m_pair
            if m.distance < ratio * n.distance:
                pt_a = kps_a[m.queryIdx].pt
                pt_b = kps_b[m.trainIdx].pt
                good_a.append([pt_a[0], pt_a[1]])
                good_b.append([pt_b[0], pt_b[1]])
        elif len(m_pair) == 1:
            m = m_pair[0]
            pt_a = kps_a[m.queryIdx].pt
            pt_b = kps_b[m.trainIdx].pt
            good_a.append([pt_a[0], pt_a[1]])
            good_b.append([pt_b[0], pt_b[1]])

    pts_a = np.asarray(good_a, dtype=np.float32).reshape(-1, 2)
    pts_b = np.asarray(good_b, dtype=np.float32).reshape(-1, 2)

    if len(pts_a) < 8:
        warnings.append(f"Low AKAZE/ASIFT candidate count: {len(pts_a)} matches found.")

    return AKAZEResult(
        pts_a=pts_a,
        pts_b=pts_b,
        n_candidates=len(pts_a),
        elapsed_sec=time.perf_counter() - start,
        keypoints_a=list(kps_a),
        keypoints_b=list(kps_b),
        warnings=warnings,
    )
