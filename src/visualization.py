"""Scientific visualizations for correspondence, displacement fields, and comparative metrics."""

from __future__ import annotations

import io
from typing import Sequence

import cv2
import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt
import numpy as np


def limit_points(
    pts_a: np.ndarray, pts_b: np.ndarray, max_draw: int = 120, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    pts_a = np.asarray(pts_a).reshape(-1, 2)
    pts_b = np.asarray(pts_b).reshape(-1, 2)
    n = len(pts_a)
    if n <= max_draw:
        return pts_a, pts_b
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=max_draw, replace=False))
    return pts_a[idx], pts_b[idx]


def draw_matches(
    image_a: np.ndarray,
    image_b: np.ndarray,
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    title_note: str = "",
    max_draw: int = 120,
    color: tuple[int, int, int] | None = None,
    errors: np.ndarray | None = None,
) -> np.ndarray:
    """Draw correspondence lines between Image A and Image B.

    If errors are provided, color-codes match lines from Green (low error) to Red (high error).
    """
    a = _color(image_a)
    b = _color(image_b)
    h1, w1 = a.shape[:2]
    h2, w2 = b.shape[:2]
    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = a
    canvas[:h2, w1 : w1 + w2] = b

    pts_a = np.asarray(pts_a).reshape(-1, 2)
    pts_b = np.asarray(pts_b).reshape(-1, 2)
    n = len(pts_a)
    if n == 0:
        if title_note:
            cv2.putText(canvas, title_note, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return canvas

    if n > max_draw:
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(n, size=max_draw, replace=False))
        pa, pb = pts_a[idx], pts_b[idx]
        sub_errors = errors[idx] if errors is not None and len(errors) == n else None
    else:
        pa, pb = pts_a, pts_b
        sub_errors = errors

    for i, ((x1, y1), (x2, y2)) in enumerate(zip(pa, pb)):
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2 + w1)), int(round(y2)))

        if sub_errors is not None and len(sub_errors) > 0:
            err = sub_errors[i]
            # Map error 0..4 px to Green..Yellow..Red
            norm_err = min(max(err / 4.0, 0.0), 1.0)
            r = int(255 * norm_err)
            g = int(255 * (1.0 - norm_err))
            line_color = (r, g, 50)
        elif color is not None:
            line_color = color
        else:
            line_color = (0, 255, 160)

        cv2.line(canvas, p1, p2, line_color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 3, (255, 80, 80), -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 3, (80, 180, 255), -1, cv2.LINE_AA)

    if title_note:
        cv2.putText(canvas, title_note, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def draw_quiver_field(
    image_a: np.ndarray,
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    scale_factor: float = 1.0,
    max_arrows: int = 150,
) -> np.ndarray:
    """Render displacement vector field (quiver plot) over Image A."""
    base = _color(image_a).copy()
    pts_a = np.asarray(pts_a).reshape(-1, 2)
    pts_b = np.asarray(pts_b).reshape(-1, 2)
    n = len(pts_a)
    if n == 0:
        return base

    if n > max_arrows:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, size=max_arrows, replace=False)
        pa, pb = pts_a[idx], pts_b[idx]
    else:
        pa, pb = pts_a, pts_b

    displacements = pb - pa
    mags = np.linalg.norm(displacements, axis=1)
    max_mag = np.max(mags) if len(mags) > 0 and np.max(mags) > 0 else 1.0

    for (x1, y1), (dx, dy), mag in zip(pa, displacements, mags):
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x1 + dx * scale_factor)), int(round(y1 + dy * scale_factor)))

        # Color vector by relative magnitude
        norm_mag = min(max(mag / max_mag, 0.0), 1.0)
        color = (
            int(255 * norm_mag),
            int(255 * (1.0 - norm_mag * 0.5)),
            int(100 + 155 * (1.0 - norm_mag)),
        )
        cv2.arrowedLine(base, p1, p2, color, 2, tipLength=0.25, line_type=cv2.LINE_AA)
        cv2.circle(base, p1, 2, (255, 255, 0), -1)

    cv2.putText(
        base,
        f"Displacement Vectors ({len(pa)} arrows, max shift: {max_mag:.1f}px)",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return base


def draw_coverage_hull(image_a: np.ndarray, pts_a: np.ndarray) -> np.ndarray:
    """Render convex hull and inlier density distribution over Image A."""
    base = _color(image_a).copy()
    pts = np.asarray(pts_a).reshape(-1, 2)
    if len(pts) < 3:
        return base

    hull = cv2.convexHull(pts.astype(np.int32))
    overlay = base.copy()
    cv2.fillPoly(overlay, [hull], (0, 180, 255))
    cv2.polylines(base, [hull], True, (0, 220, 255), 2, cv2.LINE_AA)
    # Blend semi-transparent polygon
    cv2.addWeighted(overlay, 0.25, base, 0.75, 0, base)

    for pt in pts:
        cv2.circle(base, (int(round(pt[0])), int(round(pt[1]))), 3, (0, 255, 120), -1, cv2.LINE_AA)

    hull_area = cv2.contourArea(hull)
    img_area = base.shape[0] * base.shape[1]
    coverage = (hull_area / img_area * 100.0) if img_area > 0 else 0.0

    cv2.putText(
        base,
        f"Spatial Inlier Coverage: {coverage:.1f}% ({len(pts)} points)",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return base


def side_by_side(image_a: np.ndarray, image_b: np.ndarray, label_a="Image A", label_b="Image B") -> np.ndarray:
    a = _color(image_a)
    b = _color(image_b)
    h = min(a.shape[0], b.shape[0])
    a = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h))
    b = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h))
    vis = np.hstack([a, b])
    cv2.putText(vis, label_a, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 220, 80), 2)
    cv2.putText(vis, label_b, (a.shape[1] + 12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 220, 80), 2)
    return vis


def plot_error_histogram(reprojection_errors: np.ndarray, method_name: str = "Selected Method") -> np.ndarray:
    """Generate Matplotlib figure of reprojection error distribution."""
    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=120, facecolor="#0e1420")
    ax.set_facecolor("#161f30")

    if len(reprojection_errors) > 0:
        ax.hist(
            reprojection_errors,
            bins=25,
            color="#00d4aa",
            edgecolor="#070b14",
            alpha=0.85,
            density=True,
        )
        mean_err = np.mean(reprojection_errors)
        ax.axvline(mean_err, color="#ff7675", linestyle="--", linewidth=2, label=f"Mean: {mean_err:.2f}px")
        ax.legend(facecolor="#1e293b", edgecolor="none", labelcolor="white")
    else:
        ax.text(0.5, 0.5, "No inliers available", ha="center", va="center", color="white")

    ax.set_title(f"{method_name} - Residual Reprojection Errors", color="white", fontsize=11, pad=10)
    ax.set_xlabel("Reprojection Error (pixels)", color="#b2bec3", fontsize=9)
    ax.set_ylabel("Density", color="#b2bec3", fontsize=9)
    ax.tick_params(colors="#b2bec3", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#2d3436")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def plot_radar_comparison(methods_metrics: dict[str, dict[str, float]]) -> np.ndarray:
    """Generate radar comparison chart across multiple algorithms."""
    labels = ["Inliers", "Inlier Ratio", "Low RMSE", "Coverage", "Speed"]
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 5), subplot_kw=dict(polar=True), dpi=120, facecolor="#0e1420")
    ax.set_facecolor("#161f30")

    colors = ["#00d4aa", "#ff7675", "#74b9ff", "#ffeaa7", "#a29bfe"]

    for i, (name, metrics) in enumerate(methods_metrics.items()):
        # Normalize metrics to 0..1 scale for radar chart
        inliers_norm = min(metrics.get("inliers", 0) / 200.0, 1.0)
        ratio_norm = min(metrics.get("ratio", 0), 1.0)
        rmse_val = metrics.get("rmse", 5.0)
        rmse_norm = float(1.0 / (1.0 + rmse_val / 3.0))
        cov_norm = min(metrics.get("coverage", 0), 1.0)
        time_val = metrics.get("time", 2.0)
        speed_norm = float(1.0 / (1.0 + time_val / 1.0))

        values = [inliers_norm, ratio_norm, rmse_norm, cov_norm, speed_norm]
        values += values[:1]

        c = colors[i % len(colors)]
        ax.plot(angles, values, color=c, linewidth=2, label=name)
        ax.fill(angles, values, color=c, alpha=0.15)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), labels, color="white", fontsize=9)
    ax.set_rlabel_position(0)
    ax.set_rticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], color="#b2bec3", fontsize=7)
    ax.grid(color="#2d3436")
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), facecolor="#1e293b", edgecolor="none", labelcolor="white")
    plt.title("Multi-Algorithm Performance Benchmark", color="white", size=11, y=1.08)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _color(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return image.copy()
