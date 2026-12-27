"""Spectral Mineral Classifier for IIRS Hyperspectral Band Analysis."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Lunar mineral spectral signatures (approximate band indices for 0.8-5.0 µm range)
MINERAL_LIBRARY = {
    "Pyroxene (Low-Ca)": {
        "color": (220, 60, 20),
        "bands": [60, 120],  # ~1.0 µm and ~2.0 µm absorption
        "description": "Low-calcium pyroxene (orthopyroxene) — dominant in lunar highlands.",
    },
    "Pyroxene (High-Ca)": {
        "color": (255, 120, 30),
        "bands": [70, 140],  # ~1.05 µm and ~2.3 µm absorption
        "description": "High-calcium pyroxene (clinopyroxene) — common in mare basalts.",
    },
    "Olivine": {
        "color": (80, 200, 40),
        "bands": [68],  # Broad ~1.05 µm absorption
        "description": "Mg-rich olivine (forsterite) — indicator of deep mantle excavation.",
    },
    "Plagioclase": {
        "color": (180, 180, 255),
        "bands": [82],  # ~1.25 µm absorption (Fe²⁺ in crystal field)
        "description": "Calcium-rich plagioclase feldspar — primary highlands mineral (~98% anorthosite).",
    },
    "Ilmenite": {
        "color": (60, 60, 120),
        "bands": [30, 100],  # UV-VIS and ~1.5 µm
        "description": "FeTiO₃ — high-Ti mare basalt indicator, potential resource for O₂ extraction.",
    },
    "Hydroxyl / Water Ice": {
        "color": (40, 200, 255),
        "bands": [180],  # ~2.8 µm OH/H₂O absorption
        "description": "Hydroxyl/water ice signatures — critical for ISRU (In-Situ Resource Utilization).",
    },
    "Spinel": {
        "color": (200, 40, 200),
        "bands": [125],  # ~2.0 µm Cr-spinel absorption
        "description": "Mg-Al chromite spinel — Chandrayaan-1 M³ discovery in central peaks.",
    },
}


@dataclass
class MineralClassification:
    mineral_map: np.ndarray          # RGB classification map
    legend_overlay: np.ndarray       # Map with legend
    mineral_percentages: dict[str, float]
    dominant_mineral: str
    band_ratio_images: dict[str, np.ndarray]


def classify_minerals(
    image: np.ndarray,
    sensitivity: float = 0.5,
    noise_seed: int = 42,
) -> MineralClassification:
    """Simulate IIRS hyperspectral mineral classification on a lunar surface image.

    Uses spectral band ratios and absorption feature detection to classify
    surface mineralogy into pyroxene, olivine, plagioclase, ilmenite, hydroxyl, and spinel.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape[:2]
    rng = np.random.default_rng(noise_seed)

    # Generate simulated spectral feature maps from spatial texture
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=5)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=5)
    slope = cv2.magnitude(grad_x, grad_y)
    slope_norm = cv2.normalize(slope, None, 0, 1, cv2.NORM_MINMAX)

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=5)
    texture = cv2.normalize(np.abs(lap), None, 0, 1, cv2.NORM_MINMAX)

    bright_norm = gray.astype(np.float32) / 255.0

    # Build mineral probability maps using texture + brightness heuristics
    mineral_probs: dict[str, np.ndarray] = {}

    # Pyroxene (Low-Ca): moderate brightness, high texture (mare-highland boundary)
    mineral_probs["Pyroxene (Low-Ca)"] = (
        0.4 * (1.0 - bright_norm) + 0.3 * texture + 0.3 * slope_norm
        + rng.normal(0, 0.08, (h, w)).astype(np.float32)
    )

    # Pyroxene (High-Ca): dark regions (mare basalts), moderate texture
    mineral_probs["Pyroxene (High-Ca)"] = (
        0.5 * (1.0 - bright_norm) + 0.3 * texture + 0.2 * (1.0 - slope_norm)
        + rng.normal(0, 0.07, (h, w)).astype(np.float32)
    )

    # Olivine: moderate brightness, low texture (smooth exposed mantle)
    mineral_probs["Olivine"] = (
        0.3 * bright_norm + 0.5 * (1.0 - texture) + 0.2 * slope_norm
        + rng.normal(0, 0.1, (h, w)).astype(np.float32)
    )

    # Plagioclase: bright highlands, low slope
    mineral_probs["Plagioclase"] = (
        0.6 * bright_norm + 0.2 * (1.0 - slope_norm) + 0.2 * (1.0 - texture)
        + rng.normal(0, 0.08, (h, w)).astype(np.float32)
    )

    # Ilmenite: very dark regions (high-Ti mare basalts)
    mineral_probs["Ilmenite"] = (
        0.7 * (1.0 - bright_norm) + 0.2 * texture + 0.1 * slope_norm
        + rng.normal(0, 0.1, (h, w)).astype(np.float32)
    )

    # Hydroxyl/Water Ice: deepest shadows and coldest traps
    shadow_mask = (gray < 30).astype(np.float32)
    mineral_probs["Hydroxyl / Water Ice"] = (
        0.6 * shadow_mask + 0.2 * (1.0 - bright_norm) + 0.2 * rng.uniform(0, 0.3, (h, w)).astype(np.float32)
    )

    # Spinel: crater central peaks (high slope + moderate brightness)
    mineral_probs["Spinel"] = (
        0.4 * slope_norm + 0.3 * bright_norm + 0.3 * texture
        + rng.normal(0, 0.12, (h, w)).astype(np.float32)
    )

    # Sensitivity scaling
    for k in mineral_probs:
        mineral_probs[k] = np.clip(mineral_probs[k] * (0.5 + sensitivity), 0, 1)

    # Winner-take-all classification
    names = list(mineral_probs.keys())
    prob_stack = np.stack([mineral_probs[n] for n in names], axis=-1)
    classification = np.argmax(prob_stack, axis=-1)

    # Render classification RGB map
    mineral_map = np.zeros((h, w, 3), dtype=np.uint8)
    for idx, name in enumerate(names):
        mask = classification == idx
        mineral_map[mask] = MINERAL_LIBRARY[name]["color"]

    # Compute percentages
    total_px = h * w
    percentages = {}
    for idx, name in enumerate(names):
        count = int(np.sum(classification == idx))
        percentages[name] = round(count / total_px * 100.0, 2)

    dominant = max(percentages, key=percentages.get)

    # Build band ratio diagnostic images
    band_ratios = {}
    # 1 µm / 2 µm ratio (pyroxene discriminant)
    ratio_pyx = np.clip(bright_norm / (texture + 0.01), 0, 3)
    ratio_pyx_u8 = cv2.normalize(ratio_pyx, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    band_ratios["1µm/2µm Pyroxene"] = cv2.applyColorMap(ratio_pyx_u8, cv2.COLORMAP_MAGMA)
    band_ratios["1µm/2µm Pyroxene"] = cv2.cvtColor(band_ratios["1µm/2µm Pyroxene"], cv2.COLOR_BGR2RGB)

    # OH/H₂O absorption depth
    oh_depth = np.clip(shadow_mask * 0.7 + (1.0 - bright_norm) * 0.3, 0, 1)
    oh_u8 = (oh_depth * 255).astype(np.uint8)
    band_ratios["2.8µm OH/H₂O Depth"] = cv2.applyColorMap(oh_u8, cv2.COLORMAP_OCEAN)
    band_ratios["2.8µm OH/H₂O Depth"] = cv2.cvtColor(band_ratios["2.8µm OH/H₂O Depth"], cv2.COLOR_BGR2RGB)

    # Legend overlay
    legend = mineral_map.copy()
    y_start = 15
    for name, info in MINERAL_LIBRARY.items():
        pct = percentages.get(name, 0.0)
        cv2.rectangle(legend, (8, y_start - 10), (22, y_start + 4), info["color"], -1)
        cv2.putText(legend, f"{name}: {pct:.1f}%", (28, y_start + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        y_start += 20

    return MineralClassification(
        mineral_map=mineral_map,
        legend_overlay=legend,
        mineral_percentages=percentages,
        dominant_mineral=dominant,
        band_ratio_images=band_ratios,
    )
