"""ORB (Oriented FAST and Rotated BRIEF) feature matcher."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np


class ORBMatchError(RuntimeError):
    """Raised when ORB matching encounters an unrecoverable failure."""


@dataclass
class ORBResult:
    pts_a: np.ndarray
    pts_b: np.ndarray
    n_candidates: int
    elapsed_sec: float
    keypoints_a: list[cv2.KeyPoint]
    keypoints_b: list[cv2.KeyPoint]
    warnings: list[str] = field(default_factory=list)


def match_orb(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    n_features: int = 4000,
    ratio: float = 0.80,
    scale_factor: float = 1.2,
    n_levels: int = 8,
) -> ORBResult:
    """Extract and match ORB binary keypoints and descriptors."""
    start = time.perf_counter()
    warnings: list[str] = []

    orb = cv2.ORB_create(
        nfeatures=int(n_features),
        scaleFactor=float(scale_factor),
        nlevels=int(n_levels),
        edgeThreshold=15,
        firstLevel=0,
        WTA_K=2,
        scoreType=cv2.ORB_HARRIS_SCORE,
        patchSize=31,
        fastThreshold=10,
    )

    kps_a, desc_a = orb.detectAndCompute(gray_a, None)
    kps_b, desc_b = orb.detectAndCompute(gray_b, None)

    if desc_a is None or desc_b is None or len(kps_a) < 4 or len(kps_b) < 4:
        return ORBResult(
            pts_a=np.zeros((0, 2), dtype=np.float32),
            pts_b=np.zeros((0, 2), dtype=np.float32),
            n_candidates=0,
            elapsed_sec=time.perf_counter() - start,
            keypoints_a=list(kps_a) if kps_a else [],
            keypoints_b=list(kps_b) if kps_b else [],
            warnings=["Insufficient ORB keypoints detected."],
        )

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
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
        warnings.append(f"Low ORB candidate count: {len(pts_a)} matches found.")

    return ORBResult(
        pts_a=pts_a,
        pts_b=pts_b,
        n_candidates=len(pts_a),
        elapsed_sec=time.perf_counter() - start,
        keypoints_a=list(kps_a),
        keypoints_b=list(kps_b),
        warnings=warnings,
    )
