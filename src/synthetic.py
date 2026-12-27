"""Synthetic lunar surface and famous landing site simulation engine."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np


def make_lunar_surface(size: int = 640, seed: int = 7, crater_density: int = 55, roughness: float = 4.0) -> np.ndarray:
    """Synthesize realistic lunar regolith topography with multi-scale crater impacts."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    base = 95 + 22 * np.sin(xx / 42.0) + 16 * np.cos(yy / 53.0)
    base += rng.normal(0, roughness, size=(size, size))
    img = np.clip(base, 0, 255).astype(np.uint8)

    for _ in range(crater_density):
        cx = int(rng.integers(20, size - 20))
        cy = int(rng.integers(20, size - 20))
        r = int(rng.integers(5, 42))
        shade = int(rng.integers(25, 85))
        # Crater floor
        cv2.circle(img, (cx, cy), r, shade, -1)
        # Elevated bright crater rim
        cv2.circle(img, (cx, cy), r, min(shade + 50, 240), max(1, r // 10))
        # Central peak if crater is large
        if r > 16:
            cv2.circle(img, (cx + r // 6, cy - r // 6), max(2, r // 5), min(shade + 70, 245), -1)

    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def generate_lunar_site_pair(site_name: str, size: int = 640) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Generate authentic synthetic pairs simulating famous lunar sites with sensor variations."""
    site = site_name.lower()

    if "shiv shakti" in site or "chandrayaan-3" in site:
        # South polar region: 69.37° S latitude, low sun elevation, deep shadow relief, OHRC vs TMC-2
        a = make_lunar_surface(size, seed=2023, crater_density=70, roughness=6.0)
        # Low sun angle illumination shift
        from .stress_test import simulate_sun_angle_shift
        a_shaded = simulate_sun_angle_shift(a, azimuth_deg=45.0, elevation_deg=12.0, shadow_strength=0.85)
        # Target image from different pass with 8.5° rotation and scale difference
        b = transform_image(a, scale=0.88, angle_deg=10.5, brightness=-15, contrast=1.3, noise_sigma=5.0, seed=3)
        b_shaded = simulate_sun_angle_shift(b, azimuth_deg=165.0, elevation_deg=15.0, shadow_strength=0.75)
        return a_shaded, b_shaded, "OHRC", "TMC-2"

    elif "apollo 11" in site or "tranquility" in site:
        # Mare Tranquillitatis: smooth volcanic mare basalt, subtle micro-craters
        a = make_lunar_surface(size, seed=1969, crater_density=35, roughness=2.5)
        b = transform_image(a, scale=0.92, angle_deg=-6.0, brightness=8, contrast=1.1, noise_sigma=3.0, seed=11)
        return a, b, "TMC-2", "TMC-2"

    elif "tycho" in site:
        # Prominent young impact crater with ray systems and central peak
        a = make_lunar_surface(size, seed=108, crater_density=80, roughness=5.5)
        # Giant central crater
        cv2.circle(a, (size // 2, size // 2), size // 4, 30, -1)
        cv2.circle(a, (size // 2, size // 2), size // 4, 240, 4)
        cv2.circle(a, (size // 2 + 10, size // 2 - 10), 18, 250, -1)
        b = transform_image(a, scale=0.82, angle_deg=18.0, brightness=-20, contrast=1.35, noise_sigma=7.0, seed=5)
        return a, b, "OHRC", "OHRC"

    elif "shackleton" in site:
        # Lunar South Pole permanently shadowed crater rim
        a = make_lunar_surface(size, seed=89, crater_density=90, roughness=7.0)
        from .stress_test import simulate_sun_angle_shift
        a_shaded = simulate_sun_angle_shift(a, azimuth_deg=220.0, elevation_deg=8.0, shadow_strength=0.95)
        b = transform_image(a, scale=0.78, angle_deg=-14.0, brightness=-25, contrast=1.4, noise_sigma=8.0, seed=7)
        b_shaded = simulate_sun_angle_shift(b, azimuth_deg=40.0, elevation_deg=10.0, shadow_strength=0.9)
        return a_shaded, b_shaded, "OHRC", "IIRS"

    else:
        # Default crater field
        a = make_lunar_surface(size, seed=42)
        b = transform_image(a, scale=0.85, angle_deg=12.0, brightness=-18, contrast=1.25, noise_sigma=6.0, seed=3)
        return a, b, "OHRC", "TMC-2"


def transform_image(
    image: np.ndarray,
    scale: float = 1.0,
    angle_deg: float = 0.0,
    brightness: int = 0,
    contrast: float = 1.0,
    noise_sigma: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, scale)
    warped = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    out = warped.astype(np.float32)
    out = out * float(contrast) + float(brightness)
    if noise_sigma > 0:
        rng = np.random.default_rng(seed)
        out = out + rng.normal(0.0, noise_sigma, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def write_demo_pair(output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    a, b, _, _ = generate_lunar_site_pair("shiv_shakti", size=640)
    path_a = output_dir / "synthetic_a.png"
    path_b = output_dir / "synthetic_b.png"
    cv2.imwrite(str(path_a), a)
    cv2.imwrite(str(path_b), b)
    return path_a, path_b
