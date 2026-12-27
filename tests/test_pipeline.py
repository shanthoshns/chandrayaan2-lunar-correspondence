"""Comprehensive unit and integration test suite for Chandrayaan-2 correspondence engine."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.akaze_matcher import match_akaze
from src.batch_runner import BatchPair, run_batch_pipeline
from src.crater_morphometry import detect_and_measure_craters
from src.geometric_verification import verify_geometry
from src.image_loader import load_image
from src.method_selector import select_method
from src.metrics import compute_metrics
from src.mineral_classifier import classify_minerals
from src.mission_timeline import generate_mission_timeline, generate_orbit_diagram
from src.multiscale_matcher import match_multiscale
from src.orb_matcher import match_orb
from src.pipeline import PipelineConfig, run_pipeline
from src.preprocessing import (
    PreprocessConfig,
    compute_phase_congruency,
    multiscale_retinex,
    preprocess,
)
from src.registration import register_image
from src.report_generator import export_keypoints_csv, generate_html_report
from src.rover_pathfinder import find_rover_path
from src.sift_matcher import match_sift
from src.stress_test import run_scale_sweep, simulate_sun_angle_shift
from src.synthetic import make_lunar_surface, transform_image, write_demo_pair


@pytest.fixture(scope="session")
def lunar_pair(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pair")
    a = make_lunar_surface(512, seed=21)
    b = transform_image(a, scale=0.9, angle_deg=8.0, brightness=-12, contrast=1.2, noise_sigma=5.0, seed=4)
    pa, pb = folder / "a.png", folder / "b.png"
    cv2.imwrite(str(pa), a)
    cv2.imwrite(str(pb), b)
    return pa, pb, a, b


def test_images_load(lunar_pair):
    pa, pb, _, _ = lunar_pair
    la = load_image(pa)
    lb = load_image(pb)
    assert la.array.size > 0
    assert lb.valid_mask.any()
    assert la.display.dtype == np.uint8


def test_uint16_and_float_load(tmp_path):
    gray = make_lunar_surface(128, seed=1)
    u16 = gray.astype(np.uint16) * 200
    f32 = gray.astype(np.float32) / 255.0
    p16 = tmp_path / "a.tif"
    p32 = tmp_path / "b.tif"
    import tifffile

    tifffile.imwrite(p16, u16)
    tifffile.imwrite(p32, f32)
    a = load_image(p16)
    b = load_image(p32)
    assert a.display.dtype == np.uint8
    assert b.display.dtype == np.uint8


def test_preprocessing_and_illumination_modes(lunar_pair):
    pa, _, _, _ = lunar_pair
    image = load_image(pa)
    
    # 1. CLAHE
    prep_clahe = preprocess(image, PreprocessConfig(enhancement_mode="clahe", match_max_side=400))
    assert prep_clahe.gray.ndim == 2
    assert prep_clahe.gray.dtype == np.uint8

    # 2. Phase Congruency
    pc = compute_phase_congruency(prep_clahe.gray)
    assert pc.shape == prep_clahe.gray.shape
    assert pc.dtype == np.uint8

    # 3. Multi-Scale Retinex
    msr = multiscale_retinex(prep_clahe.gray)
    assert msr.shape == prep_clahe.gray.shape
    assert msr.dtype == np.uint8


def test_all_matchers(lunar_pair):
    pa, pb, _, _ = lunar_pair
    a = preprocess(load_image(pa), PreprocessConfig(match_max_side=512))
    b = preprocess(load_image(pb), PreprocessConfig(match_max_side=512))

    # SIFT
    sift = match_sift(a.gray, b.gray)
    assert sift.n_candidates >= 6

    # ORB
    orb = match_orb(a.gray, b.gray)
    assert orb.n_candidates >= 6

    # AKAZE
    akaze = match_akaze(a.gray, b.gray)
    assert akaze.n_candidates >= 6

    # MultiScale
    ms = match_multiscale(a.gray, b.gray)
    assert ms.n_candidates >= 6


def test_geometric_models(lunar_pair):
    pa, pb, _, _ = lunar_pair
    a = preprocess(load_image(pa), PreprocessConfig(match_max_side=512))
    b = preprocess(load_image(pb), PreprocessConfig(match_max_side=512))
    sift = match_sift(a.gray, b.gray)

    # 1. Affine
    g_aff = verify_geometry(sift.pts_a, sift.pts_b, model="affine")
    assert g_aff.valid
    assert np.isfinite(g_aff.rmse)
    assert g_aff.displacement_vectors is not None

    # 2. Similarity
    g_sim = verify_geometry(sift.pts_a, sift.pts_b, model="similarity")
    assert g_sim.valid
    assert np.isfinite(g_sim.rmse)

    # 3. Homography
    g_hom = verify_geometry(sift.pts_a, sift.pts_b, model="homography")
    assert g_hom.valid
    assert np.isfinite(g_hom.rmse)


def test_registration_modes(lunar_pair):
    pa, pb, _, _ = lunar_pair
    a = preprocess(load_image(pa))
    b = preprocess(load_image(pb))
    sift = match_sift(a.gray, b.gray)
    geom = verify_geometry(sift.pts_a, sift.pts_b)
    reg = register_image(a.color, b.color, geom)
    
    assert reg.registered_b.shape == a.color.shape
    assert reg.overlay.shape == a.color.shape
    assert reg.checkerboard.shape == a.color.shape
    assert reg.anaglyph.shape == a.color.shape
    assert reg.split_view.shape == a.color.shape
    assert reg.overlap_fraction > 0.0


def test_full_pipeline_multi_algorithm(lunar_pair):
    pa, pb, _, _ = lunar_pair
    result = run_pipeline(
        pa,
        pb,
        config=PipelineConfig(
            loftr_max_side=512,
            match_max_side=512,
            sensor_a="OHRC",
            sensor_b="TMC-2",
            active_methods=["SIFT", "ORB", "AKAZE", "MultiScale"],
        ),
    )
    assert result.selection is not None
    assert result.selection.selected_method in {"SIFT", "ORB", "AKAZE", "MultiScale", "LoFTR"}
    assert result.registration is not None
    assert "quiver_field" in result.figures
    assert "coverage_hull" in result.figures
    assert "error_histogram" in result.figures


def test_batch_runner_and_reports(tmp_path):
    surf_a = make_lunar_surface(256, seed=1)
    surf_b = transform_image(surf_a, scale=0.95, angle_deg=3.0, noise_sigma=2.0)
    p_a = tmp_path / "a.png"
    p_b = tmp_path / "b.png"
    cv2.imwrite(str(p_a), surf_a)
    cv2.imwrite(str(p_b), surf_b)

    pairs = [BatchPair(pair_id="TEST_01", source_a=p_a, source_b=p_b, sensor_a="OHRC", sensor_b="TMC-2")]
    df_batch, csv_path = run_batch_pipeline(pairs, tmp_path / "batch_out")
    assert len(df_batch) == 1
    assert csv_path.exists()

    # Test report generation
    res = run_pipeline(p_a, p_b, config=PipelineConfig(active_methods=["SIFT"]))
    html = generate_html_report(res)
    assert "<html" in html and "Chandrayaan-2" in html
    df_kps = export_keypoints_csv(res)
    assert len(df_kps) > 0


def test_stress_test_simulations(tmp_path):
    surf = make_lunar_surface(200, seed=5)
    shaded = simulate_sun_angle_shift(surf, azimuth_deg=90.0, elevation_deg=30.0)
    assert shaded.shape == surf.shape
    assert shaded.dtype == np.uint8

    df_sweep, fig_arr = run_scale_sweep(surf, scales=[0.7, 1.0, 1.3], active_methods=["SIFT"])
    assert len(df_sweep) > 0
    assert fig_arr.ndim == 3


def test_rover_pathfinder():
    """Test Pragyan rover A* pathfinding on synthetic terrain."""
    surf = make_lunar_surface(300, seed=77)
    result = find_rover_path(
        surf,
        start=(30, 150),
        goal=(270, 150),
        resolution_m_per_px=0.5,
        rover_speed_cm_s=2.0,
    )

    assert len(result.path_coords) >= 2
    assert result.estimated_distance_m > 0
    assert result.traversal_time_min > 0
    assert result.path_overlay.ndim == 3
    assert result.path_overlay.shape[2] == 3
    assert len(result.elevation_profile) > 0


def test_crater_morphometry():
    """Test automated crater detection and morphometry measurements."""
    surf = make_lunar_surface(400, seed=55)
    result = detect_and_measure_craters(
        surf,
        resolution_m_per_px=0.5,
        min_radius_px=6,
        max_radius_px=60,
        sensitivity=0.5,
    )

    assert result.total_craters >= 0
    assert result.annotated_image.ndim == 3
    assert result.size_histogram.ndim == 3
    assert result.crater_density >= 0.0

    if result.craters:
        c = result.craters[0]
        assert c.estimated_diameter_m > 0
        assert 0.0 <= c.circularity <= 1.0


def test_mineral_classifier():
    """Test spectral mineral classification on synthetic terrain."""
    surf = make_lunar_surface(300, seed=33)
    result = classify_minerals(surf, sensitivity=0.5)

    assert result.mineral_map.shape == (300, 300, 3)
    assert result.legend_overlay.shape == (300, 300, 3)
    assert len(result.mineral_percentages) == 7
    assert sum(result.mineral_percentages.values()) > 99.0
    assert result.dominant_mineral in result.mineral_percentages
    assert len(result.band_ratio_images) >= 2


def test_mission_timeline():
    """Test mission timeline and orbit diagram generation."""
    timeline = generate_mission_timeline()
    assert timeline.ndim == 3
    assert timeline.shape[2] == 3
    assert timeline.shape[0] > 100
    assert timeline.shape[1] > 100

    orbit = generate_orbit_diagram()
    assert orbit.ndim == 3
    assert orbit.shape[2] == 3
    assert orbit.shape[0] > 100


def test_pradan_catalog():
    """Test loading authentic ISRO PRADAN Chandrayaan-2 image products."""
    from src.pradan_catalog import get_pradan_catalog, load_pradan_product

    catalog = get_pradan_catalog()
    assert len(catalog) >= 5

    first_prod = catalog[0]
    img_a, img_b, prod = load_pradan_product(first_prod.id)
    assert img_a.ndim == 2
    assert img_b.ndim == 2
    assert img_a.size > 0
    assert img_b.size > 0
    assert prod.resolution_m == 0.25

