"""Chandrayaan-2 multi-modal image correspondence application (SIH 26166)."""

from .akaze_matcher import AKAZEResult, match_akaze
from .batch_runner import BatchPair, run_batch_pipeline
from .crater_morphometry import CraterAnalysisResult, CraterMeasurement, detect_and_measure_craters
from .geometric_verification import GeometricResult, verify_geometry
from .image_loader import LoadedImage, load_image
from .loftr_matcher import LoFTRResult, match_loftr
from .lunar_hazards import HazardAnalysisResult, analyze_lunar_landing_hazards
from .method_selector import SelectionResult, select_method
from .metrics import CorrespondenceMetrics, compute_metrics
from .mineral_classifier import MineralClassification, classify_minerals
from .mission_timeline import generate_mission_timeline, generate_orbit_diagram
from .multiscale_matcher import MultiScaleResult, match_multiscale
from .orb_matcher import ORBResult, match_orb
from .pipeline import MethodBundle, PipelineConfig, PipelineResult, run_pipeline
from .preprocessing import (
    EnhancementMode,
    PreprocessConfig,
    PreprocessedImage,
    compute_phase_congruency,
    multiscale_retinex,
    preprocess,
)
from .pradan_catalog import PradanProduct, get_pradan_catalog, load_pradan_product
from .registration import RegistrationResult, register_image
from .report_generator import export_keypoints_csv, generate_html_report
from .rover_pathfinder import PathResult, find_rover_path
from .sift_matcher import SIFTResult, match_sift
from .stress_test import run_scale_sweep, run_sun_angle_sweep, simulate_sun_angle_shift
from .synthetic import generate_lunar_site_pair, make_lunar_surface, transform_image
from .topography_3d import generate_3d_crater_mesh

__all__ = [
    "LoadedImage",
    "load_image",
    "PreprocessConfig",
    "PreprocessedImage",
    "EnhancementMode",
    "preprocess",
    "compute_phase_congruency",
    "multiscale_retinex",
    "SIFTResult",
    "match_sift",
    "LoFTRResult",
    "match_loftr",
    "ORBResult",
    "match_orb",
    "AKAZEResult",
    "match_akaze",
    "MultiScaleResult",
    "match_multiscale",
    "GeometricResult",
    "verify_geometry",
    "CorrespondenceMetrics",
    "compute_metrics",
    "SelectionResult",
    "select_method",
    "RegistrationResult",
    "register_image",
    "PipelineConfig",
    "PipelineResult",
    "MethodBundle",
    "run_pipeline",
    "simulate_sun_angle_shift",
    "run_scale_sweep",
    "run_sun_angle_sweep",
    "BatchPair",
    "run_batch_pipeline",
    "export_keypoints_csv",
    "generate_html_report",
    "analyze_lunar_landing_hazards",
    "HazardAnalysisResult",
    "generate_3d_crater_mesh",
    "generate_lunar_site_pair",
    "make_lunar_surface",
    "transform_image",
    "PathResult",
    "find_rover_path",
    "MineralClassification",
    "classify_minerals",
    "CraterAnalysisResult",
    "CraterMeasurement",
    "detect_and_measure_craters",
    "generate_mission_timeline",
    "generate_orbit_diagram",
    "PradanProduct",
    "get_pradan_catalog",
    "load_pradan_product",
]
