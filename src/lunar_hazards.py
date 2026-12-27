"""Lunar Lander Touchdown & Crater Hazard Assessment Engine."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class HazardAnalysisResult:
    hazard_map: np.ndarray
    safe_landing_overlay: np.ndarray
    roughness_score: float
    safety_percentage: float
    safest_touchdown_coords: tuple[int, int]
    hazard_zones_count: int


def analyze_lunar_landing_hazards(
    image: np.ndarray,
    slope_weight: float = 0.5,
    roughness_weight: float = 0.5,
    min_safe_radius_px: int = 35,
) -> HazardAnalysisResult:
    """Analyze lunar surface topography for lander touchdown hazards.

    Detects steep crater walls, boulder fields, and shadow traps to compute
    safe landing zones (e.g. Vikram Lander style ellipse targeting).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape[:2]

    # 1. Slope estimation via gradient magnitude
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    slope = cv2.magnitude(grad_x, grad_y)
    slope_norm = cv2.normalize(slope, None, 0, 1, cv2.NORM_MINMAX)

    # 2. Local surface roughness via Laplacian variance
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    lap_sq = lap**2
    roughness = cv2.GaussianBlur(lap_sq, (15, 15), 0)
    roughness_norm = cv2.normalize(roughness, None, 0, 1, cv2.NORM_MINMAX)

    # 3. Shadow traps (extreme dark regions where surface is invisible)
    shadow_mask = gray < 20

    # Combined hazard index [0..1] (0 = Smooth flat regolith, 1 = Severe hazard)
    hazard_index = slope_weight * slope_norm + roughness_weight * roughness_norm
    hazard_index[shadow_mask] = 1.0
    hazard_index = np.clip(hazard_index, 0.0, 1.0)

    # Safe zone detection (hazard below threshold)
    safe_mask = hazard_index < 0.35
    safety_percentage = float(safe_mask.sum() / safe_mask.size * 100.0)
    mean_roughness = float(np.mean(roughness_norm) * 100.0)

    # Find optimal touchdown point (maximum distance from hazards)
    dist_transform = cv2.distanceTransform(safe_mask.astype(np.uint8), cv2.DIST_L2, 5)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist_transform)
    safest_x, safest_y = max_loc

    # Render Visual Hazard Heatmap
    hazard_uint8 = (hazard_index * 255).astype(np.uint8)
    hazard_color = cv2.applyColorMap(hazard_uint8, cv2.COLORMAP_JET)
    hazard_color = cv2.cvtColor(hazard_color, cv2.COLOR_BGR2RGB)

    # Render Landing Zone Overlay
    base_color = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB) if image.ndim == 2 else image.copy()
    overlay = base_color.copy()

    # Red tint on hazardous terrain
    hazard_tint = np.zeros_like(base_color)
    hazard_tint[:, :] = (255, 30, 30)
    overlay = np.where(hazard_index[:, :, None] > 0.5, cv2.addWeighted(base_color, 0.5, hazard_tint, 0.5, 0), overlay)

    # Green tint on ultra-smooth landing zones
    safe_tint = np.zeros_like(base_color)
    safe_tint[:, :] = (30, 255, 100)
    overlay = np.where(safe_mask[:, :, None], cv2.addWeighted(base_color, 0.7, safe_tint, 0.3, 0), overlay)

    # Draw Recommended Landing Target Ellipse (Chandrayaan-3 style)
    if max_val > 5:
        r = int(min(max_val, min_safe_radius_px))
        cv2.ellipse(overlay, (safest_x, safest_y), (r * 2, r), 25, 0, 360, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(overlay, (safest_x, safest_y), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(
            overlay,
            "PRIMARY TOUCHDOWN TARGET (SHIV SHAKTI CLASS)",
            (max(10, safest_x - 140), max(25, safest_y - r - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Count distinct hazardous clusters
    _, num_labels = cv2.connectedComponents((hazard_index > 0.6).astype(np.uint8))

    return HazardAnalysisResult(
        hazard_map=hazard_color,
        safe_landing_overlay=overlay,
        roughness_score=mean_roughness,
        safety_percentage=safety_percentage,
        safest_touchdown_coords=(safest_x, safest_y),
        hazard_zones_count=num_labels - 1,
    )
