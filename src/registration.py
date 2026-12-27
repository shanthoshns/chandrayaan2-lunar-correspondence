"""Warp and register Image B onto Image A with advanced multi-mode visual inspection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from .geometric_verification import GeometricResult


class RegistrationError(RuntimeError):
    """Raised when warping cannot be performed."""


InterpMethod = Literal["linear", "cubic", "lanczos"]


@dataclass
class RegistrationResult:
    registered_b: np.ndarray
    overlay: np.ndarray
    difference: np.ndarray
    difference_raw: np.ndarray
    checkerboard: np.ndarray
    anaglyph: np.ndarray
    split_view: np.ndarray
    matrix: np.ndarray
    model: str
    overlap_area_px: int
    overlap_fraction: float


def register_image(
    image_a: np.ndarray,
    image_b: np.ndarray,
    geometry: GeometricResult,
    interp: InterpMethod = "cubic",
    checker_tiles: int = 8,
) -> RegistrationResult:
    """Warp image B onto A coordinate system and generate comprehensive visual comparison products."""
    if geometry.matrix is None or not geometry.valid:
        raise RegistrationError(
            geometry.message or "Cannot register images without a valid RANSAC transform."
        )

    a = _as_color(image_a)
    b = _as_color(image_b)
    h, w = a.shape[:2]
    matrix = geometry.matrix
    model = geometry.model

    flags = cv2.INTER_LANCZOS4 if interp == "lanczos" else (cv2.INTER_CUBIC if interp == "cubic" else cv2.INTER_LINEAR)

    if model == "homography":
        warped = cv2.warpPerspective(b, matrix, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        warped = cv2.warpAffine(b, matrix, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Compute valid overlap mask
    mask_b = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY) > 0
    mask_a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) > 0
    overlap_mask = mask_a & mask_b
    overlap_area_px = int(overlap_mask.sum())
    total_area_px = h * w
    overlap_fraction = float(overlap_area_px / total_area_px) if total_area_px > 0 else 0.0

    # 1. Alpha blended overlay
    overlay = cv2.addWeighted(a, 0.5, warped, 0.5, 0)

    # 2. Difference image (Absolute & Heatmap)
    a_gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.int16)
    b_gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY).astype(np.int16)
    diff_raw = np.clip(np.abs(a_gray - b_gray), 0, 255).astype(np.uint8)
    diff_masked = np.where(overlap_mask, diff_raw, 0).astype(np.uint8)
    diff_color = cv2.applyColorMap(diff_masked, cv2.COLORMAP_TURBO)
    diff_color = cv2.cvtColor(diff_color, cv2.COLOR_BGR2RGB)
    # Dim non-overlapping areas
    diff_color[~overlap_mask] = diff_color[~overlap_mask] // 4

    # 3. Checkerboard Composite
    checkerboard = _create_checkerboard(a, warped, n_tiles=checker_tiles)

    # 4. Red-Cyan Anaglyph (Image A in Red, Warped B in Cyan/Green+Blue)
    anaglyph = np.zeros_like(a)
    anaglyph[:, :, 0] = a[:, :, 0]  # Red channel from A
    anaglyph[:, :, 1] = warped[:, :, 1]  # Green channel from B
    anaglyph[:, :, 2] = warped[:, :, 2]  # Blue channel from B

    # 5. Split View (Diagonal or Vertical 50/50 split with dividing line)
    split_view = _create_split_view(a, warped)

    return RegistrationResult(
        registered_b=warped,
        overlay=overlay,
        difference=diff_color,
        difference_raw=diff_masked,
        checkerboard=checkerboard,
        anaglyph=anaglyph,
        split_view=split_view,
        matrix=matrix,
        model=model,
        overlap_area_px=overlap_area_px,
        overlap_fraction=overlap_fraction,
    )


def _create_checkerboard(img_a: np.ndarray, img_b: np.ndarray, n_tiles: int = 8) -> np.ndarray:
    h, w = img_a.shape[:2]
    tile_h = max(1, h // n_tiles)
    tile_w = max(1, w // n_tiles)
    out = img_a.copy()
    for i in range(n_tiles + 1):
        for j in range(n_tiles + 1):
            if (i + j) % 2 == 1:
                y1 = min(h, i * tile_h)
                y2 = min(h, (i + 1) * tile_h)
                x1 = min(w, j * tile_w)
                x2 = min(w, (j + 1) * tile_w)
                if y2 > y1 and x2 > x1:
                    out[y1:y2, x1:x2] = img_b[y1:y2, x1:x2]
    return out


def _create_split_view(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    h, w = img_a.shape[:2]
    split_x = w // 2
    out = np.zeros_like(img_a)
    out[:, :split_x] = img_a[:, :split_x]
    out[:, split_x:] = img_b[:, split_x:]
    # Draw high-visibility divider line
    cv2.line(out, (split_x, 0), (split_x, h), (255, 255, 0), 2)
    return out


def _as_color(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 3:
        return image
    return image[:, :, :3]
