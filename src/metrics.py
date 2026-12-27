"""Correspondence quality metrics computed from actual matcher/RANSAC output."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .geometric_verification import GeometricResult


@dataclass
class CorrespondenceMetrics:
    method: str
    candidate_matches: int
    verified_inliers: int
    inlier_ratio: float
    rmse: float
    spatial_coverage: float
    mean_confidence: float | None
    processing_time_sec: float
    valid: bool
    notes: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def compute_metrics(
    method: str,
    n_candidates: int,
    geometry: GeometricResult,
    image_shape: tuple[int, int],
    processing_time_sec: float,
    confidence: np.ndarray | None = None,
) -> CorrespondenceMetrics:
    inliers = geometry.n_inliers
    ratio = (inliers / n_candidates) if n_candidates else 0.0
    coverage = spatial_coverage(geometry.pts_a_inliers, image_shape)
    mean_conf = None
    if confidence is not None and len(confidence) > 0:
        conf = np.asarray(confidence, dtype=np.float64).reshape(-1)
        if len(conf) == len(geometry.inlier_mask):
            conf = conf[geometry.inlier_mask]
        mean_conf = float(np.mean(conf)) if conf.size else None
    rmse = float(geometry.rmse) if np.isfinite(geometry.rmse) else float("nan")
    notes = geometry.message
    return CorrespondenceMetrics(
        method=method,
        candidate_matches=int(n_candidates),
        verified_inliers=int(inliers),
        inlier_ratio=float(ratio),
        rmse=rmse,
        spatial_coverage=float(coverage),
        mean_confidence=mean_conf,
        processing_time_sec=float(processing_time_sec),
        valid=bool(geometry.valid),
        notes=notes,
    )


def spatial_coverage(points: np.ndarray, image_shape: tuple[int, int]) -> float:
    """Fraction of image area covered by the convex hull of inliers, clipped to 1."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    h, w = image_shape[:2]
    image_area = float(max(h * w, 1))
    if len(points) < 3:
        return 0.0
    try:
        hull = ConvexHull(points)
        hull_area = float(hull.volume)  # 2D ConvexHull.volume is the polygon area
    except (QhullError, ValueError):
        return 0.0
    return float(np.clip(hull_area / image_area, 0.0, 1.0))
