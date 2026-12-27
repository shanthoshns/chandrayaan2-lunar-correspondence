"""Advanced preprocessing with Sun-angle and illumination invariant feature enhancement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from .image_loader import LoadedImage, to_grayscale_uint8

EnhancementMode = Literal["standard", "clahe", "phase_congruency", "retinex", "gradient"]


@dataclass
class PreprocessConfig:
    enhancement_mode: EnhancementMode = "clahe"
    apply_clahe: bool = True
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    denoise: bool = True
    denoise_strength: int = 5
    match_max_side: int = 1600
    loftr_max_side: int = 1024
    sensor_hint: str = "Unknown"
    normalize_illumination: bool = False


@dataclass
class PreprocessedImage:
    gray: np.ndarray
    color: np.ndarray
    valid_mask: np.ndarray
    scale_to_loaded: float
    config: PreprocessConfig
    sensor: str
    feature_map: np.ndarray | None = None  # Additional structural map (e.g. phase congruency or retinex)


def preprocess(image: LoadedImage | np.ndarray, config: PreprocessConfig | None = None) -> PreprocessedImage:
    config = config or PreprocessConfig()
    
    if isinstance(image, np.ndarray):
        gray = image.copy()
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
        if gray.dtype != np.uint8:
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        mask = np.ones(gray.shape[:2], dtype=bool)
    else:
        gray = to_grayscale_uint8(image)
        mask = image.valid_mask
        if mask.shape[:2] != gray.shape[:2]:
            mask = cv2.resize(
                mask.astype(np.uint8),
                (gray.shape[1], gray.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

    # 1. Scale to matching resolution FIRST to accelerate filtering by up to 50x
    scaled_gray, scale = _resize_max_side(gray, config.match_max_side)
    mask_scaled = cv2.resize(
        mask.astype(np.uint8),
        (scaled_gray.shape[1], scaled_gray.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    scaled_gray = np.where(mask_scaled, scaled_gray, 0).astype(np.uint8)

    # 2. Mild denoising to reduce sensor noise while preserving crater rims
    if config.denoise and config.denoise_strength > 0:
        k = int(config.denoise_strength)
        if k % 2 == 0:
            k += 1
        k = max(3, min(k, 7))
        scaled_gray = cv2.medianBlur(scaled_gray, k)

    # 3. Apply chosen illumination / structural enhancement mode on scaled resolution
    mode = config.enhancement_mode.lower() if config.enhancement_mode else "clahe"
    feature_map = None

    if mode == "phase_congruency":
        enhanced = compute_phase_congruency(scaled_gray)
        feature_map = enhanced.copy()
        scaled_gray = enhanced
    elif mode == "retinex":
        enhanced = multiscale_retinex(scaled_gray)
        feature_map = enhanced.copy()
        scaled_gray = enhanced
    elif mode == "gradient":
        enhanced = compute_gradient_magnitude(scaled_gray)
        feature_map = enhanced.copy()
        scaled_gray = enhanced
    elif mode == "clahe" or config.apply_clahe:
        clip = float(np.clip(config.clahe_clip, 1.0, 8.0))
        grid = int(np.clip(config.clahe_grid, 4, 16))
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
        scaled_gray = clahe.apply(scaled_gray)

    if config.normalize_illumination and mode not in {"phase_congruency", "retinex"}:
        scaled_gray = normalize_lunar_illumination(scaled_gray)

    scaled_gray = np.where(mask_scaled, scaled_gray, 0).astype(np.uint8)
    color_scaled = cv2.cvtColor(scaled_gray, cv2.COLOR_GRAY2RGB)

    return PreprocessedImage(
        gray=scaled_gray,
        color=color_scaled,
        valid_mask=mask_scaled,
        scale_to_loaded=scale,
        config=config,
        sensor=config.sensor_hint,
        feature_map=feature_map,
    )


def compute_phase_congruency(image: np.ndarray, n_scales: int = 4, n_orientations: int = 6) -> np.ndarray:
    """Compute Phase Congruency feature map.

    Phase Congruency is an illumination and contrast-invariant model of feature perception.
    It identifies key structural boundaries (crater rims, ridges) where Fourier components
    are in phase, remaining stable across varying Sun elevation and azimuth angles.
    """
    img_float = image.astype(np.float32) / 255.0
    rows, cols = img_float.shape

    # Fast 2D frequency grid setup
    y = np.linspace(-0.5, 0.5, rows, endpoint=False)
    x = np.linspace(-0.5, 0.5, cols, endpoint=False)
    u, v = np.meshgrid(x, y)
    radius = np.sqrt(u**2 + v**2)
    radius[radius == 0] = 1e-5
    theta = np.arctan2(v, u)

    # Transform to frequency domain
    f_image = np.fft.fftshift(np.fft.fft2(img_float))

    energy_total = np.zeros((rows, cols), dtype=np.float32)
    amplitude_total = np.zeros((rows, cols), dtype=np.float32)

    # Log-Gabor filter bank across multiple orientations and scales
    min_wavelength = 3.0
    mult = 2.1
    sigma_on_f = 0.55
    d_theta_on_sigma = 1.2
    theta_sigma = (np.pi / n_orientations) / d_theta_on_sigma

    for o in range(n_orientations):
        angl = o * np.pi / n_orientations
        # Angular spread filter
        d_theta = np.abs(np.arctan2(np.sin(theta - angl), np.cos(theta - angl)))
        spread = np.exp(-(d_theta**2) / (2 * theta_sigma**2))

        sum_e = np.zeros((rows, cols), dtype=np.float32)
        sum_o = np.zeros((rows, cols), dtype=np.float32)
        sum_an = np.zeros((rows, cols), dtype=np.float32)

        for s in range(n_scales):
            wavelength = min_wavelength * (mult**s)
            fo = 1.0 / wavelength
            # Log-Gabor radial component
            log_gabor = np.exp(-((np.log(radius / fo)) ** 2) / (2 * np.log(sigma_on_f) ** 2))
            log_gabor[radius > 0.5] = 0.0

            filter_bank = log_gabor * spread
            # Filter in frequency domain and invert
            filtered = np.fft.ifft2(np.fft.ifftshift(f_image * filter_bank))
            e = np.real(filtered)
            o_resp = np.imag(filtered)
            an = np.sqrt(e**2 + o_resp**2)

            sum_e += e
            sum_o += o_resp
            sum_an += an

        energy = np.sqrt(sum_e**2 + sum_o**2)
        energy_total += np.maximum(energy - 1e-4, 0.0)
        amplitude_total += sum_an

    # Phase Congruency = Total Energy / Sum of Amplitudes
    epsilon = 1e-4
    pc = energy_total / (amplitude_total + epsilon)
    pc = np.clip(pc, 0.0, 1.0)

    # Normalize to uint8 image
    pc_uint8 = (pc * 255.0).astype(np.uint8)
    return pc_uint8


def multiscale_retinex(image: np.ndarray, sigmas: tuple[int, ...] = (15, 80, 250)) -> np.ndarray:
    """Multi-Scale Retinex (MSR) algorithm for dynamic range compression and shadow normalization.

    Compensates for severe solar angle shadow effects on the Moon by separating reflectance
    from illumination variations.
    """
    img_f = image.astype(np.float32) + 1.0
    retinex = np.zeros_like(img_f)

    for sigma in sigmas:
        blur = cv2.GaussianBlur(img_f, (0, 0), sigma)
        retinex += np.log10(img_f) - np.log10(blur + 1e-4)

    retinex = retinex / len(sigmas)

    # Robust percentile normalization
    p_low, p_high = np.percentile(retinex, (1, 99))
    if p_high > p_low:
        norm = (retinex - p_low) / (p_high - p_low)
    else:
        norm = retinex - p_low
    norm = np.clip(norm, 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def compute_gradient_magnitude(image: np.ndarray) -> np.ndarray:
    """Compute normalized Scharr gradient magnitude for edge-based cross-modal correspondence."""
    grad_x = cv2.Scharr(image, cv2.CV_32F, 1, 0)
    grad_y = cv2.Scharr(image, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(grad_x, grad_y)
    p_low, p_high = np.percentile(mag, (1, 99))
    if p_high > p_low:
        norm = (mag - p_low) / (p_high - p_low)
    else:
        norm = mag
    norm = np.clip(norm, 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def normalize_lunar_illumination(image: np.ndarray) -> np.ndarray:
    """Homomorphic / high-pass filtering to equalize illumination gradients."""
    img_f = image.astype(np.float32) + 1.0
    log_img = np.log(img_f)
    # Estimate background illumination with large Gaussian kernel
    illumination = cv2.GaussianBlur(log_img, (0, 0), 45)
    reflectance = log_img - illumination
    # Normalize back
    exp_img = np.exp(reflectance)
    p_low, p_high = np.percentile(exp_img, (2, 98))
    if p_high > p_low:
        norm = (exp_img - p_low) / (p_high - p_low)
    else:
        norm = exp_img
    return (np.clip(norm, 0.0, 1.0) * 255.0).astype(np.uint8)


def prepare_loftr_pair(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    max_side: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    a, scale_a = _resize_max_side(gray_a, max_side)
    b, scale_b = _resize_max_side(gray_b, max_side)
    a = _pad_to_multiple(a, 8)
    b = _pad_to_multiple(b, 8)
    return a, b, scale_a, scale_b


def _resize_max_side(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image, 1.0
    scale = max_side / float(longest)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def _pad_to_multiple(image: np.ndarray, multiple: int) -> np.ndarray:
    h, w = image.shape[:2]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return image
    return cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
