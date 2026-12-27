"""Sun-Angle, Scale, and Illumination Invariance Stress Testing Engine."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .pipeline import PipelineConfig, run_pipeline
from .synthetic import make_lunar_surface, transform_image


def simulate_sun_angle_shift(
    image: np.ndarray,
    azimuth_deg: float = 45.0,
    elevation_deg: float = 25.0,
    shadow_strength: float = 0.6,
) -> np.ndarray:
    """Simulate lunar surface illumination shift by casting directional shadow gradients."""
    h, w = image.shape[:2]
    rad_az = np.radians(azimuth_deg)
    rad_el = np.radians(elevation_deg)

    # Direction vector of incident sunlight
    dx = np.cos(rad_az) * np.cos(rad_el)
    dy = np.sin(rad_az) * np.cos(rad_el)

    # Compute surface gradient from topography
    grad_x = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)

    # Shading = N . L (Lambertian approximation on micro-relief)
    shading = (grad_x * dx + grad_y * dy) * 0.05
    shaded = image.astype(np.float32) + shading * 255.0 * shadow_strength

    # Add global illumination gradient
    y_coords, x_coords = np.mgrid[0:h, 0:w]
    grad_plane = (x_coords * dx + y_coords * dy) / max(h, w)
    shaded += grad_plane * 40.0 * (1.0 - np.sin(rad_el))

    shaded = np.clip(shaded, 0, 255).astype(np.uint8)
    return shaded


def run_scale_sweep(
    base_image: np.ndarray,
    scales: Sequence[float] = (0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0),
    active_methods: list[str] = ["SIFT", "ORB", "AKAZE", "MultiScale"],
    progress_cb: Callable[[str, float], None] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Sweep scale variation and evaluate inlier count & RMSE across matchers."""
    rows = []
    total = len(scales)

    for i, s in enumerate(scales):
        if progress_cb:
            progress_cb(f"Testing Scale: {s:.2f}x", (i + 1) / total)

        # Scale image B
        transformed_b = transform_image(base_image, scale=s, angle_deg=5.0, noise_sigma=3.0, seed=i)

        cfg = PipelineConfig(
            active_methods=active_methods,
            skip_loftr=True,  # Fast sweep
            match_max_side=1280,
        )
        res = run_pipeline(base_image, transformed_b, config=cfg)

        for name, bundle in res.methods.items():
            rows.append(
                {
                    "Scale Factor": s,
                    "Method": name,
                    "Inliers": bundle.geometry.n_inliers,
                    "Inlier Ratio (%)": bundle.metrics.inlier_ratio * 100.0,
                    "RMSE (px)": bundle.geometry.rmse if np.isfinite(bundle.geometry.rmse) else 10.0,
                    "Valid": bundle.geometry.valid,
                }
            )

    df = pd.DataFrame(rows)
    fig_arr = plot_sweep_results(df, x_col="Scale Factor", title="Scale Invariance Benchmark (Inliers vs Scale Factor)")
    return df, fig_arr


def run_sun_angle_sweep(
    base_image: np.ndarray,
    azimuths: Sequence[float] = (0, 45, 90, 135, 180, 225, 270, 315),
    elevation_deg: float = 20.0,
    active_methods: list[str] = ["SIFT", "LoFTR", "AKAZE", "MultiScale"],
    progress_cb: Callable[[str, float], None] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Sweep simulated solar azimuth and evaluate correspondence robustness."""
    rows = []
    total = len(azimuths)

    for i, az in enumerate(azimuths):
        if progress_cb:
            progress_cb(f"Testing Solar Azimuth: {az}°", (i + 1) / total)

        # Image A illuminated from 0°, Image B illuminated from az°
        img_a = simulate_sun_angle_shift(base_image, azimuth_deg=0.0, elevation_deg=elevation_deg)
        img_b = simulate_sun_angle_shift(base_image, azimuth_deg=az, elevation_deg=elevation_deg)

        cfg = PipelineConfig(
            active_methods=active_methods,
            enhancement_mode="phase_congruency",  # Test illumination-invariant mode
            match_max_side=1280,
        )
        res = run_pipeline(img_a, img_b, config=cfg)

        for name, bundle in res.methods.items():
            rows.append(
                {
                    "Solar Azimuth (deg)": az,
                    "Method": name,
                    "Inliers": bundle.geometry.n_inliers,
                    "Inlier Ratio (%)": bundle.metrics.inlier_ratio * 100.0,
                    "RMSE (px)": bundle.geometry.rmse if np.isfinite(bundle.geometry.rmse) else 10.0,
                    "Valid": bundle.geometry.valid,
                }
            )

    df = pd.DataFrame(rows)
    fig_arr = plot_sweep_results(
        df, x_col="Solar Azimuth (deg)", title="Sun-Angle Invariance Benchmark (Inliers vs Solar Azimuth)"
    )
    return df, fig_arr


def plot_sweep_results(df: pd.DataFrame, x_col: str, title: str) -> np.ndarray:
    """Plot multi-method sweep curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=120, facecolor="#0e1420")
    ax1.set_facecolor("#161f30")
    ax2.set_facecolor("#161f30")

    methods = df["Method"].unique()
    colors = ["#00d4aa", "#ff7675", "#74b9ff", "#ffeaa7", "#a29bfe"]

    for i, m in enumerate(methods):
        sub = df[df["Method"] == m].sort_values(by=x_col)
        c = colors[i % len(colors)]
        ax1.plot(sub[x_col], sub["Inliers"], marker="o", linewidth=2, color=c, label=m)
        ax2.plot(sub[x_col], sub["RMSE (px)"], marker="s", linewidth=2, color=c, label=m)

    ax1.set_title("Verified Inlier Count", color="white", fontsize=11, pad=8)
    ax1.set_xlabel(x_col, color="#b2bec3", fontsize=9)
    ax1.set_ylabel("Inlier Count", color="#b2bec3", fontsize=9)
    ax1.grid(color="#2d3436", linestyle=":")
    ax1.tick_params(colors="#b2bec3", labelsize=8)
    ax1.legend(facecolor="#1e293b", edgecolor="none", labelcolor="white", fontsize=8)

    ax2.set_title("Reprojection RMSE", color="white", fontsize=11, pad=8)
    ax2.set_xlabel(x_col, color="#b2bec3", fontsize=9)
    ax2.set_ylabel("RMSE (pixels)", color="#b2bec3", fontsize=9)
    ax2.grid(color="#2d3436", linestyle=":")
    ax2.tick_params(colors="#b2bec3", labelsize=8)
    ax2.legend(facecolor="#1e293b", edgecolor="none", labelcolor="white", fontsize=8)

    plt.suptitle(title, color="white", fontsize=12, y=1.02)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
