"""Comprehensive end-to-end multi-modal correspondence pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .akaze_matcher import AKAZEMatchError, match_akaze
from .geometric_verification import GeometricResult, GeometryError, verify_geometry
from .image_loader import ImageLoadError, LoadedImage, load_image
from .loftr_matcher import LoFTRMatchError, LoFTRResult, match_loftr
from .method_selector import SelectionResult, select_method
from .metrics import CorrespondenceMetrics, compute_metrics
from .multiscale_matcher import MultiScaleMatchError, match_multiscale
from .orb_matcher import ORBMatchError, match_orb
from .preprocessing import EnhancementMode, PreprocessConfig, PreprocessedImage, preprocess
from .registration import RegistrationError, RegistrationResult, register_image
from .sift_matcher import SIFTMatchError, SIFTResult, match_sift
from .visualization import (
    draw_coverage_hull,
    draw_matches,
    draw_quiver_field,
    plot_error_histogram,
    plot_radar_comparison,
    side_by_side,
)


@dataclass
class PipelineConfig:
    sensor_a: str = "Unknown"
    sensor_b: str = "Unknown"
    enhancement_mode: EnhancementMode = "clahe"
    apply_clahe: bool = True
    clahe_clip: float = 2.0
    denoise: bool = True
    normalize_illumination: bool = False
    ransac_model: str = "affine"
    ransac_threshold: float = 3.0
    sift_ratio: float = 0.75
    orb_features: int = 4000
    akaze_threshold: float = 0.001
    match_max_side: int = 1600
    loftr_max_side: int = 1024
    device: str = "auto"
    active_methods: list[str] = field(default_factory=lambda: ["SIFT", "LoFTR", "ORB", "AKAZE", "MultiScale"])
    skip_loftr: bool = False


@dataclass
class MethodBundle:
    name: str
    candidates_a: np.ndarray
    candidates_b: np.ndarray
    confidence: np.ndarray | None
    geometry: GeometricResult
    metrics: CorrespondenceMetrics
    elapsed_sec: float
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    image_a: LoadedImage
    image_b: LoadedImage
    prep_a: PreprocessedImage
    prep_b: PreprocessedImage
    methods: dict[str, MethodBundle]
    selection: SelectionResult | None
    registration: RegistrationResult | None
    figures: dict[str, np.ndarray]
    warnings: list[str]
    errors: list[str]
    cross_sensor_note: str

    @property
    def sift(self) -> MethodBundle | None:
        return self.methods.get("SIFT")

    @property
    def loftr(self) -> MethodBundle | None:
        return self.methods.get("LoFTR")

    @property
    def orb(self) -> MethodBundle | None:
        return self.methods.get("ORB")

    @property
    def akaze(self) -> MethodBundle | None:
        return self.methods.get("AKAZE")

    @property
    def multiscale(self) -> MethodBundle | None:
        return self.methods.get("MultiScale")


def run_pipeline(
    source_a: str | Path | bytes,
    source_b: str | Path | bytes,
    filename_a: str | None = None,
    filename_b: str | None = None,
    config: PipelineConfig | None = None,
    progress=None,
) -> PipelineResult:
    config = config or PipelineConfig()
    warnings: list[str] = []
    errors: list[str] = []
    figures: dict[str, np.ndarray] = {}
    methods: dict[str, MethodBundle] = {}

    def tick(msg: str, value: float) -> None:
        if progress is not None:
            progress(msg, value)

    # 1. Load images
    tick("Loading Image A", 0.05)
    image_a = load_image(source_a, filename=filename_a)
    tick("Loading Image B", 0.10)
    image_b = load_image(source_b, filename=filename_b)

    # 2. Preprocess images with illumination invariance
    prep_cfg_a = PreprocessConfig(
        enhancement_mode=config.enhancement_mode,
        apply_clahe=config.apply_clahe,
        clahe_clip=config.clahe_clip,
        denoise=config.denoise,
        normalize_illumination=config.normalize_illumination,
        match_max_side=config.match_max_side,
        loftr_max_side=config.loftr_max_side,
        sensor_hint=config.sensor_a,
    )
    prep_cfg_b = PreprocessConfig(
        enhancement_mode=config.enhancement_mode,
        apply_clahe=config.apply_clahe,
        clahe_clip=config.clahe_clip,
        denoise=config.denoise,
        normalize_illumination=config.normalize_illumination,
        match_max_side=config.match_max_side,
        loftr_max_side=config.loftr_max_side,
        sensor_hint=config.sensor_b,
    )
    tick(f"Preprocessing ({config.enhancement_mode})", 0.18)
    prep_a = preprocess(image_a, prep_cfg_a)
    prep_b = preprocess(image_b, prep_cfg_b)
    figures["inputs"] = side_by_side(prep_a.color, prep_b.color, f"Image A ({config.sensor_a})", f"Image B ({config.sensor_b})")

    cross_sensor_note = _cross_sensor_note(config.sensor_a, config.sensor_b)

    # 3. Matchers Execution
    active_set = set(config.active_methods)

    # SIFT
    if "SIFT" in active_set:
        tick("Running SIFT matching", 0.28)
        try:
            sift_raw = match_sift(prep_a.gray, prep_b.gray, ratio=config.sift_ratio)
            sift_geom = verify_geometry(
                sift_raw.pts_a,
                sift_raw.pts_b,
                model=config.ransac_model,
                ransac_reproj_threshold=config.ransac_threshold,
            )
            sift_metrics = compute_metrics(
                method="SIFT",
                n_candidates=sift_raw.n_candidates,
                geometry=sift_geom,
                image_shape=prep_a.gray.shape,
                processing_time_sec=sift_raw.elapsed_sec,
            )
            methods["SIFT"] = MethodBundle(
                name="SIFT",
                candidates_a=sift_raw.pts_a,
                candidates_b=sift_raw.pts_b,
                confidence=None,
                geometry=sift_geom,
                metrics=sift_metrics,
                elapsed_sec=sift_raw.elapsed_sec,
                warnings=sift_raw.warnings,
            )
            figures["sift_candidates"] = draw_matches(
                prep_a.color,
                prep_b.color,
                sift_raw.pts_a,
                sift_raw.pts_b,
                title_note=f"SIFT candidates ({sift_raw.n_candidates})",
                color=(0, 200, 255),
            )
            figures["sift_inliers"] = draw_matches(
                prep_a.color,
                prep_b.color,
                sift_geom.pts_a_inliers,
                sift_geom.pts_b_inliers,
                title_note=f"SIFT inliers ({sift_geom.n_inliers})",
                color=(0, 255, 160),
                errors=sift_geom.reprojection_errors,
            )
        except (SIFTMatchError, GeometryError) as exc:
            methods["SIFT"] = _empty_bundle("SIFT", prep_a.gray.shape, str(exc))

    # ORB
    if "ORB" in active_set:
        tick("Running ORB matching", 0.40)
        try:
            orb_raw = match_orb(prep_a.gray, prep_b.gray, n_features=config.orb_features)
            orb_geom = verify_geometry(
                orb_raw.pts_a,
                orb_raw.pts_b,
                model=config.ransac_model,
                ransac_reproj_threshold=config.ransac_threshold,
            )
            orb_metrics = compute_metrics(
                method="ORB",
                n_candidates=orb_raw.n_candidates,
                geometry=orb_geom,
                image_shape=prep_a.gray.shape,
                processing_time_sec=orb_raw.elapsed_sec,
            )
            methods["ORB"] = MethodBundle(
                name="ORB",
                candidates_a=orb_raw.pts_a,
                candidates_b=orb_raw.pts_b,
                confidence=None,
                geometry=orb_geom,
                metrics=orb_metrics,
                elapsed_sec=orb_raw.elapsed_sec,
                warnings=orb_raw.warnings,
            )
            figures["orb_inliers"] = draw_matches(
                prep_a.color,
                prep_b.color,
                orb_geom.pts_a_inliers,
                orb_geom.pts_b_inliers,
                title_note=f"ORB inliers ({orb_geom.n_inliers})",
                color=(255, 120, 180),
                errors=orb_geom.reprojection_errors,
            )
        except (ORBMatchError, GeometryError) as exc:
            methods["ORB"] = _empty_bundle("ORB", prep_a.gray.shape, str(exc))

    # AKAZE
    if "AKAZE" in active_set:
        tick("Running AKAZE matching", 0.52)
        try:
            akaze_raw = match_akaze(prep_a.gray, prep_b.gray, threshold=config.akaze_threshold)
            akaze_geom = verify_geometry(
                akaze_raw.pts_a,
                akaze_raw.pts_b,
                model=config.ransac_model,
                ransac_reproj_threshold=config.ransac_threshold,
            )
            akaze_metrics = compute_metrics(
                method="AKAZE",
                n_candidates=akaze_raw.n_candidates,
                geometry=akaze_geom,
                image_shape=prep_a.gray.shape,
                processing_time_sec=akaze_raw.elapsed_sec,
            )
            methods["AKAZE"] = MethodBundle(
                name="AKAZE",
                candidates_a=akaze_raw.pts_a,
                candidates_b=akaze_raw.pts_b,
                confidence=None,
                geometry=akaze_geom,
                metrics=akaze_metrics,
                elapsed_sec=akaze_raw.elapsed_sec,
                warnings=akaze_raw.warnings,
            )
            figures["akaze_inliers"] = draw_matches(
                prep_a.color,
                prep_b.color,
                akaze_geom.pts_a_inliers,
                akaze_geom.pts_b_inliers,
                title_note=f"AKAZE inliers ({akaze_geom.n_inliers})",
                color=(180, 140, 255),
                errors=akaze_geom.reprojection_errors,
            )
        except (AKAZEMatchError, GeometryError) as exc:
            methods["AKAZE"] = _empty_bundle("AKAZE", prep_a.gray.shape, str(exc))

    # MultiScale
    if "MultiScale" in active_set:
        tick("Running MultiScale Pyramid matching", 0.65)
        try:
            ms_raw = match_multiscale(prep_a.gray, prep_b.gray)
            ms_geom = verify_geometry(
                ms_raw.pts_a,
                ms_raw.pts_b,
                model=config.ransac_model,
                ransac_reproj_threshold=config.ransac_threshold,
            )
            ms_metrics = compute_metrics(
                method="MultiScale",
                n_candidates=ms_raw.n_candidates,
                geometry=ms_geom,
                image_shape=prep_a.gray.shape,
                processing_time_sec=ms_raw.elapsed_sec,
            )
            methods["MultiScale"] = MethodBundle(
                name="MultiScale",
                candidates_a=ms_raw.pts_a,
                candidates_b=ms_raw.pts_b,
                confidence=None,
                geometry=ms_geom,
                metrics=ms_metrics,
                elapsed_sec=ms_raw.elapsed_sec,
                warnings=ms_raw.warnings,
            )
            figures["multiscale_inliers"] = draw_matches(
                prep_a.color,
                prep_b.color,
                ms_geom.pts_a_inliers,
                ms_geom.pts_b_inliers,
                title_note=f"MultiScale inliers ({ms_geom.n_inliers}, best scale {ms_raw.best_scale_ratio:.2f})",
                color=(255, 200, 50),
                errors=ms_geom.reprojection_errors,
            )
        except (MultiScaleMatchError, GeometryError) as exc:
            methods["MultiScale"] = _empty_bundle("MultiScale", prep_a.gray.shape, str(exc))

    # LoFTR
    if "LoFTR" in active_set:
        tick("Running LoFTR matching", 0.78)
        if config.skip_loftr:
            warnings.append("LoFTR skipped by configuration.")
        else:
            try:
                loftr_raw = match_loftr(prep_a.gray, prep_b.gray, max_side=config.loftr_max_side, device=config.device)
                loftr_geom = verify_geometry(
                    loftr_raw.pts_a,
                    loftr_raw.pts_b,
                    model=config.ransac_model,
                    ransac_reproj_threshold=config.ransac_threshold,
                )
                loftr_metrics = compute_metrics(
                    method="LoFTR",
                    n_candidates=loftr_raw.n_candidates,
                    geometry=loftr_geom,
                    image_shape=prep_a.gray.shape,
                    processing_time_sec=loftr_raw.elapsed_sec,
                    confidence=loftr_raw.confidence,
                )
                methods["LoFTR"] = MethodBundle(
                    name="LoFTR",
                    candidates_a=loftr_raw.pts_a,
                    candidates_b=loftr_raw.pts_b,
                    confidence=loftr_raw.confidence,
                    geometry=loftr_geom,
                    metrics=loftr_metrics,
                    elapsed_sec=loftr_raw.elapsed_sec,
                    warnings=loftr_raw.warnings,
                )
                figures["loftr_candidates"] = draw_matches(
                    prep_a.color,
                    prep_b.color,
                    loftr_raw.pts_a,
                    loftr_raw.pts_b,
                    title_note=f"LoFTR candidates ({loftr_raw.n_candidates})",
                    color=(255, 180, 60),
                )
                figures["loftr_inliers"] = draw_matches(
                    prep_a.color,
                    prep_b.color,
                    loftr_geom.pts_a_inliers,
                    loftr_geom.pts_b_inliers,
                    title_note=f"LoFTR inliers ({loftr_geom.n_inliers})",
                    color=(255, 220, 80),
                    errors=loftr_geom.reprojection_errors,
                )
            except LoFTRMatchError as exc:
                errors.append(f"LoFTR: {exc}")
                warnings.append("LoFTR unavailable; fell back to standard feature matchers.")
                methods["LoFTR"] = _empty_bundle("LoFTR", prep_a.gray.shape, str(exc))

    # 4. Multi-Method Selection
    tick("Evaluating & Selecting Optimal Method", 0.88)
    metrics_map = {name: b.metrics for name, b in methods.items()}
    geom_map = {name: b.geometry for name, b in methods.items()}
    selection = select_method(metrics_map, geom_map) if metrics_map else None

    # Generate Radar Benchmark Chart
    if len(methods) >= 2:
        radar_data = {}
        for name, b in methods.items():
            radar_data[name] = {
                "inliers": b.metrics.verified_inliers,
                "ratio": b.metrics.inlier_ratio,
                "rmse": b.metrics.rmse,
                "coverage": b.metrics.spatial_coverage,
                "time": b.metrics.processing_time_sec,
            }
        figures["radar_comparison"] = plot_radar_comparison(radar_data)

    # 5. Registration & Spatial Diagnostics
    registration = None
    if selection is not None:
        chosen = methods.get(selection.selected_method)
        if chosen is not None and chosen.geometry.valid:
            figures["selected"] = draw_matches(
                prep_a.color,
                prep_b.color,
                chosen.geometry.pts_a_inliers,
                chosen.geometry.pts_b_inliers,
                title_note=f"Selected: {selection.selected_method} ({chosen.geometry.n_inliers} inliers, RMSE {chosen.geometry.rmse:.2f}px)",
                color=(100, 255, 255),
                errors=chosen.geometry.reprojection_errors,
            )
            # Quiver plot and coverage hull
            figures["quiver_field"] = draw_quiver_field(prep_a.color, chosen.geometry.pts_a_inliers, chosen.geometry.pts_b_inliers)
            figures["coverage_hull"] = draw_coverage_hull(prep_a.color, chosen.geometry.pts_a_inliers)
            figures["error_histogram"] = plot_error_histogram(chosen.geometry.reprojection_errors, chosen.name)

            tick("Registering images", 0.95)
            try:
                registration = register_image(prep_a.color, prep_b.color, chosen.geometry)
                figures["registered"] = registration.registered_b
                figures["overlay"] = registration.overlay
                figures["difference"] = registration.difference
                figures["checkerboard"] = registration.checkerboard
                figures["anaglyph"] = registration.anaglyph
                figures["split_view"] = registration.split_view
            except RegistrationError as exc:
                errors.append(str(exc))
        else:
            errors.append("No valid correspondence model is available for registration.")

    tick("Complete", 1.0)
    return PipelineResult(
        image_a=image_a,
        image_b=image_b,
        prep_a=prep_a,
        prep_b=prep_b,
        methods=methods,
        selection=selection,
        registration=registration,
        figures=figures,
        warnings=warnings,
        errors=errors,
        cross_sensor_note=cross_sensor_note,
    )


def _empty_bundle(name: str, shape: tuple[int, int], error: str) -> MethodBundle:
    geom = GeometricResult(
        model="affine",
        matrix=None,
        inlier_mask=np.zeros((0,), dtype=bool),
        pts_a_inliers=np.zeros((0, 2)),
        pts_b_inliers=np.zeros((0, 2)),
        pts_a_outliers=np.zeros((0, 2)),
        pts_b_outliers=np.zeros((0, 2)),
        reprojection_errors=np.zeros((0,)),
        rmse=float("nan"),
        mae=float("nan"),
        max_error=float("nan"),
        median_error=float("nan"),
        std_error=float("nan"),
        n_inliers=0,
        n_outliers=0,
        valid=False,
        message=error,
    )
    metrics = compute_metrics(name, 0, geom, shape, 0.0)
    return MethodBundle(
        name=name,
        candidates_a=np.zeros((0, 2)),
        candidates_b=np.zeros((0, 2)),
        confidence=None,
        geometry=geom,
        metrics=metrics,
        elapsed_sec=0.0,
        error=error,
    )


def _cross_sensor_note(sensor_a: str, sensor_b: str) -> str:
    a, b = sensor_a.strip(), sensor_b.strip()
    if a == "Unknown" or b == "Unknown":
        return (
            "Sensor type is Unknown. Matchers operate directly on normalized raster content. "
            "Cross-sensor alignment (OHRC ↔ TMC-2 ↔ IIRS) relies on structural invariant features (Phase Congruency / MultiScale)."
        )
    if a != b:
        return (
            f"Multi-Sensor Pair: **{a} ↔ {b}**. Multi-scale pyramidal and phase congruency algorithms are optimized "
            f"to bridge the spectral and spatial resolution disparity between {a} and {b}."
        )
    return f"Single-Sensor Pair: **{a}**. Optimal correspondence configuration active for {a} geometry."
