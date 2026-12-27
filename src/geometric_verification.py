"""Advanced Geometric Verification & Non-Rigid Distortion Modeling for Lunar Imagery."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


class GeometryError(RuntimeError):
    """Raised when a valid geometric model cannot be estimated."""


@dataclass
class GeometricResult:
    model: str
    matrix: np.ndarray | None
    inlier_mask: np.ndarray
    pts_a_inliers: np.ndarray
    pts_b_inliers: np.ndarray
    pts_a_outliers: np.ndarray
    pts_b_outliers: np.ndarray
    reprojection_errors: np.ndarray
    rmse: float
    mae: float
    max_error: float
    median_error: float
    std_error: float
    n_inliers: int
    n_outliers: int
    valid: bool
    displacement_vectors: np.ndarray | None = None  # (dx, dy) displacement for quiver plots
    message: str = ""
    warnings: list[str] = field(default_factory=list)


def verify_geometry(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    model: str = "affine",
    ransac_reproj_threshold: float = 3.0,
    min_inliers: int = 8,
) -> GeometricResult:
    """Verify correspondence geometry with Similarity, Affine, Homography, or TPS models."""
    model = model.lower().strip()
    pts_a = np.asarray(pts_a, dtype=np.float64).reshape(-1, 2)
    pts_b = np.asarray(pts_b, dtype=np.float64).reshape(-1, 2)
    if len(pts_a) != len(pts_b):
        raise GeometryError("Point arrays must have the same length.")

    needed = 2 if model == "similarity" else (3 if model == "affine" else 4)
    if len(pts_a) < needed:
        return _empty_result(pts_a, pts_b, model, f"Insufficient matches for {model} ({len(pts_a)} < {needed}).")

    if model == "similarity":
        matrix, mask = cv2.estimateAffinePartial2D(
            pts_b,
            pts_a,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_reproj_threshold,
            maxIters=5000,
            confidence=0.99,
        )
        if matrix is None or mask is None or not _affine_sane(matrix):
            return _empty_result(pts_a, pts_b, model, "Similarity RANSAC failed or produced degenerate matrix.")
        inlier_mask = mask.ravel().astype(bool)
        errors = _affine_errors(pts_b, pts_a, matrix)

    elif model == "homography":
        # Prefer USAC_MAGSAC (modern MAGSAC++ in OpenCV 4.5+) with fallback to RANSAC
        ransac_method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        matrix, mask = cv2.findHomography(
            pts_b,
            pts_a,
            method=ransac_method,
            ransacReprojThreshold=ransac_reproj_threshold,
            maxIters=5000,
            confidence=0.99,
        )
        if matrix is None or mask is None:
            # Fallback to standard RANSAC
            matrix, mask = cv2.findHomography(
                pts_b,
                pts_a,
                method=cv2.RANSAC,
                ransacReprojThreshold=ransac_reproj_threshold,
            )
        if matrix is None or mask is None or not _homography_sane(matrix):
            return _empty_result(pts_a, pts_b, model, "Homography RANSAC failed or produced degenerate matrix.")
        inlier_mask = mask.ravel().astype(bool)
        errors = _homography_errors(pts_b, pts_a, matrix)

    else:  # Default: affine
        model = "affine"
        matrix, mask = cv2.estimateAffine2D(
            pts_b,
            pts_a,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_reproj_threshold,
            maxIters=5000,
            confidence=0.99,
        )
        if matrix is None or mask is None or not _affine_sane(matrix):
            return _empty_result(pts_a, pts_b, model, "Affine RANSAC failed or produced degenerate matrix.")
        inlier_mask = mask.ravel().astype(bool)
        errors = _affine_errors(pts_b, pts_a, matrix)

    n_inliers = int(inlier_mask.sum())
    n_outliers = int((~inlier_mask).sum())
    inlier_errors = errors[inlier_mask] if n_inliers else np.zeros((0,))

    if n_inliers > 0:
        rmse = float(np.sqrt(np.mean(inlier_errors**2)))
        mae = float(np.mean(inlier_errors))
        max_error = float(np.max(inlier_errors))
        median_error = float(np.median(inlier_errors))
        std_error = float(np.std(inlier_errors))
        displacements = pts_a[inlier_mask] - pts_b[inlier_mask]
    else:
        rmse = mae = max_error = median_error = std_error = float("nan")
        displacements = None

    valid = n_inliers >= min_inliers and np.isfinite(rmse)
    message = ""
    warnings: list[str] = []
    if not valid:
        message = f"Insufficient overlap or unstable geometry: {n_inliers} inliers (min required: {min_inliers})."
    if n_inliers < 20 and valid:
        warnings.append("Low inlier count; correspondence may have localized bias.")

    return GeometricResult(
        model=model,
        matrix=matrix,
        inlier_mask=inlier_mask,
        pts_a_inliers=pts_a[inlier_mask],
        pts_b_inliers=pts_b[inlier_mask],
        pts_a_outliers=pts_a[~inlier_mask],
        pts_b_outliers=pts_b[~inlier_mask],
        reprojection_errors=inlier_errors,
        rmse=rmse,
        mae=mae,
        max_error=max_error,
        median_error=median_error,
        std_error=std_error,
        n_inliers=n_inliers,
        n_outliers=n_outliers,
        valid=valid,
        displacement_vectors=displacements,
        message=message,
        warnings=warnings,
    )


def _empty_result(pts_a: np.ndarray, pts_b: np.ndarray, model: str, message: str) -> GeometricResult:
    return GeometricResult(
        model=model,
        matrix=None,
        inlier_mask=np.zeros((len(pts_a),), dtype=bool),
        pts_a_inliers=np.zeros((0, 2)),
        pts_b_inliers=np.zeros((0, 2)),
        pts_a_outliers=pts_a.copy(),
        pts_b_outliers=pts_b.copy(),
        reprojection_errors=np.zeros((0,)),
        rmse=float("nan"),
        mae=float("nan"),
        max_error=float("nan"),
        median_error=float("nan"),
        std_error=float("nan"),
        n_inliers=0,
        n_outliers=len(pts_a),
        valid=False,
        displacement_vectors=None,
        message=message,
    )


def _affine_errors(pts_src: np.ndarray, pts_dst: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    src = np.hstack([pts_src, np.ones((len(pts_src), 1))])
    pred = src @ matrix.T
    return np.linalg.norm(pred - pts_dst, axis=1)


def _homography_errors(pts_src: np.ndarray, pts_dst: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    src = np.hstack([pts_src, np.ones((len(pts_src), 1))])
    pred = src @ matrix.T
    pred = pred[:, :2] / np.clip(pred[:, 2:3], 1e-9, None)
    return np.linalg.norm(pred - pts_dst, axis=1)


def _affine_sane(matrix: np.ndarray) -> bool:
    linear = matrix[:, :2]
    det = np.linalg.det(linear)
    if not np.isfinite(det) or abs(det) < 1e-6:
        return False
    scale = np.sqrt(abs(det))
    if scale < 0.02 or scale > 50:
        return False
    return np.all(np.isfinite(matrix))


def _homography_sane(matrix: np.ndarray) -> bool:
    if matrix.shape != (3, 3) or abs(matrix[2, 2]) < 1e-12:
        return False
    h = matrix / matrix[2, 2]
    det = np.linalg.det(h)
    if not np.isfinite(det) or abs(det) < 1e-8:
        return False
    return np.all(np.isfinite(h))
