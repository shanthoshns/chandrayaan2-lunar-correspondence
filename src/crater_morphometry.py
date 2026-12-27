"""Crater Morphometry Analyzer — automated crater detection, diameter/depth measurement."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CraterMeasurement:
    center_x: int
    center_y: int
    diameter_px: float
    estimated_diameter_m: float
    estimated_depth_m: float
    depth_diameter_ratio: float
    rim_brightness: float
    floor_brightness: float
    circularity: float


@dataclass
class CraterAnalysisResult:
    annotated_image: np.ndarray
    craters: list[CraterMeasurement]
    total_craters: int
    size_histogram: np.ndarray
    crater_density: float  # craters per km²


def detect_and_measure_craters(
    image: np.ndarray,
    resolution_m_per_px: float = 0.5,
    min_radius_px: int = 8,
    max_radius_px: int = 80,
    sensitivity: float = 0.5,
) -> CraterAnalysisResult:
    """Detect circular craters using multi-scale Hough Circle Transform and measure morphometry.

    Returns annotated overlay, per-crater measurements (diameter, depth estimate, circularity),
    and crater size frequency distribution.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape[:2]

    # Enhance for crater rim detection
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(blur)

    # Hough Circle Transform for crater detection
    param1 = int(100 * (1.1 - sensitivity))
    param2 = int(40 * (1.1 - sensitivity))
    param1 = max(30, min(200, param1))
    param2 = max(15, min(80, param2))

    circles = cv2.HoughCircles(
        enhanced,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_radius_px * 2,
        param1=param1,
        param2=param2,
        minRadius=min_radius_px,
        maxRadius=max_radius_px,
    )

    craters: list[CraterMeasurement] = []
    annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB) if image.ndim == 2 else image.copy()

    if circles is not None:
        circles_int = np.round(circles[0]).astype(int)

        for cx, cy, r in circles_int:
            # Ensure within bounds
            if cx - r < 0 or cy - r < 0 or cx + r >= w or cy + r >= h:
                continue

            diameter_px = float(r * 2)
            diameter_m = diameter_px * resolution_m_per_px

            # Measure rim vs floor brightness for depth estimate
            # Create rim annulus mask
            rim_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(rim_mask, (cx, cy), r + 3, 255, 4)
            rim_brightness = float(np.mean(gray[rim_mask > 0])) if np.any(rim_mask > 0) else 128.0

            # Floor region
            floor_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(floor_mask, (cx, cy), max(2, r // 2), 255, -1)
            floor_brightness = float(np.mean(gray[floor_mask > 0])) if np.any(floor_mask > 0) else 128.0

            # Depth estimate from brightness difference (shape-from-shading proxy)
            brightness_diff = max(0, rim_brightness - floor_brightness)
            estimated_depth_m = brightness_diff * 0.15 * resolution_m_per_px

            # Depth/Diameter ratio (fresh simple craters ~0.2, degraded ~0.05)
            dd_ratio = estimated_depth_m / diameter_m if diameter_m > 0 else 0.0

            # Circularity: measure how circular the detected region is
            # Extract edge contour and measure circularity
            roi = gray[max(0, cy-r):min(h, cy+r), max(0, cx-r):min(w, cx+r)]
            if roi.size > 0:
                edges = cv2.Canny(roi, 50, 150)
                contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    area = cv2.contourArea(largest)
                    perimeter = cv2.arcLength(largest, True)
                    circularity = (4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0
                else:
                    circularity = 0.5
            else:
                circularity = 0.5

            craters.append(CraterMeasurement(
                center_x=int(cx),
                center_y=int(cy),
                diameter_px=diameter_px,
                estimated_diameter_m=diameter_m,
                estimated_depth_m=estimated_depth_m,
                depth_diameter_ratio=dd_ratio,
                rim_brightness=rim_brightness,
                floor_brightness=floor_brightness,
                circularity=min(1.0, circularity),
            ))

            # Draw annotation
            # Color by relative depth: shallow=cyan, deep=red
            depth_frac = min(1.0, brightness_diff / 80.0)
            color = (
                int(255 * depth_frac),
                int(200 * (1 - depth_frac)),
                int(255 * (1 - depth_frac)),
            )
            cv2.circle(annotated, (cx, cy), r, color, 2, cv2.LINE_AA)
            cv2.circle(annotated, (cx, cy), 2, (0, 255, 255), -1, cv2.LINE_AA)

            # Label
            label = f"{diameter_m:.0f}m"
            cv2.putText(annotated, label, (cx + r + 4, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1, cv2.LINE_AA)

    # Sort by diameter descending
    craters.sort(key=lambda c: c.diameter_px, reverse=True)

    # Title
    cv2.putText(
        annotated,
        f"Detected Craters: {len(craters)} ({resolution_m_per_px} m/px)",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Crater size frequency distribution (CSFD) histogram
    if craters:
        diameters = [c.estimated_diameter_m for c in craters]
        import io
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 3), dpi=120, facecolor="#0e1420")
        ax.set_facecolor("#161f30")
        ax.hist(diameters, bins=min(20, len(diameters)), color="#38bdf8", edgecolor="#070b14", alpha=0.85)
        ax.set_xlabel("Crater Diameter (m)", color="#b2bec3", fontsize=9)
        ax.set_ylabel("Count", color="#b2bec3", fontsize=9)
        ax.set_title("Crater Size-Frequency Distribution (CSFD)", color="white", fontsize=11)
        ax.tick_params(colors="#b2bec3", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#2d3436")
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        hist_img = cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
        hist_img = cv2.cvtColor(hist_img, cv2.COLOR_BGR2RGB)
    else:
        hist_img = np.zeros((200, 400, 3), dtype=np.uint8)
        cv2.putText(hist_img, "No craters detected", (80, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)

    # Crater density (craters/km²)
    area_km2 = (h * resolution_m_per_px * w * resolution_m_per_px) / 1e6
    density = len(craters) / area_km2 if area_km2 > 0 else 0.0

    return CraterAnalysisResult(
        annotated_image=annotated,
        craters=craters,
        total_craters=len(craters),
        size_histogram=hist_img,
        crater_density=density,
    )
