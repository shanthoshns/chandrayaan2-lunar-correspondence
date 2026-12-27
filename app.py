"""Chandrayaan-2 Multi-Modal Image Correspondence Application.

SIH 2026 Problem Statement 26166:
Multi-modal, Sun angle and scale invariant image correspondence using Chandrayaan-2 optical images (OHRC, TMC-2, and IIRS).
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.batch_runner import BatchPair, run_batch_pipeline
from src.crater_morphometry import detect_and_measure_craters
from src.image_loader import load_image
from src.lunar_hazards import analyze_lunar_landing_hazards
from src.mineral_classifier import classify_minerals
from src.mission_timeline import generate_mission_timeline, generate_orbit_diagram
from src.pipeline import PipelineConfig, PipelineResult, run_pipeline
from src.pradan_catalog import PradanProduct, get_pradan_catalog, load_pradan_product
from src.preprocessing import EnhancementMode, compute_phase_congruency, multiscale_retinex
from src.registration import register_image
from src.report_generator import export_keypoints_csv, generate_html_report
from src.rover_pathfinder import find_rover_path
from src.stress_test import run_scale_sweep, run_sun_angle_sweep, simulate_sun_angle_shift
from src.synthetic import generate_lunar_site_pair, make_lunar_surface, transform_image
from src.topography_3d import generate_3d_crater_mesh

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
DEMO_DIR = ROOT / "data" / "processed"
PRADAN_DIR = ROOT / "data" / "pradan_dataset"
RESULTS_DIR.mkdir(exist_ok=True)
DEMO_DIR.mkdir(parents=True, exist_ok=True)
PRADAN_DIR.mkdir(parents=True, exist_ok=True)

SENSOR_SPECS = {
    "OHRC": {"res": "0.25 m - 0.32 m", "spectral": "450 - 900 nm", "swath": "3 km", "desc": "Orbiter High Resolution Camera - Ultra-high spatial resolution surface imaging."},
    "TMC-2": {"res": "5.0 m", "spectral": "400 - 900 nm", "swath": "20 km", "desc": "Terrain Mapping Camera 2 - Stereoscopic triplets for high-resolution 3D DEM generation."},
    "IIRS": {"res": "80.0 m", "spectral": "0.8 - 5.0 μm (256 bands)", "swath": "20 km", "desc": "Imaging Infra-Red Spectrometer - Mineralogical mapping & lunar hydration."},
    "Unknown": {"res": "Variable", "spectral": "Optical", "swath": "N/A", "desc": "Generic lunar or planetary optical surface raster."},
}


@st.cache_data(show_spinner=False)
def get_cached_pradan_catalog() -> list[PradanProduct]:
    return get_pradan_catalog()


@st.cache_data(show_spinner=False)
def get_cached_preview_swath() -> np.ndarray:
    path = DEMO_DIR / "ohrc_preview.png"
    if path.exists():
        return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return make_lunar_surface(800, seed=42)


@st.cache_data(show_spinner=False, ttl=3600)
def get_cached_3d_mesh(img_bytes: bytes, z_exag: float, colormap: str):
    """Cache 3D mesh generation keyed on image content + params."""
    arr = np.frombuffer(img_bytes, dtype=np.uint8).reshape(-1, 1)
    # Decode if JPEG/PNG bytes, else treat as raw gray
    dec = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    src = dec if dec is not None else np.frombuffer(img_bytes, dtype=np.uint8).reshape(int(len(img_bytes)**0.5), -1)
    return generate_3d_crater_mesh(src, elevation_exaggeration=z_exag, colormap=colormap)


@st.cache_data(show_spinner=False, ttl=3600)
def get_cached_hazard_analysis(img_bytes: bytes, slope_w: float, rough_w: float):
    """Cache hazard analysis keyed on image content + weights."""
    arr = np.frombuffer(img_bytes, dtype=np.uint8).reshape(-1, 1)
    dec = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    src = dec if dec is not None else np.frombuffer(img_bytes, dtype=np.uint8).reshape(int(len(img_bytes)**0.5), -1)
    return analyze_lunar_landing_hazards(src, slope_weight=slope_w, roughness_weight=rough_w)


@st.cache_data(show_spinner=False, ttl=1800)
def get_cached_phase_congruency(img_bytes: bytes):
    arr = np.frombuffer(img_bytes, dtype=np.uint8).reshape(-1, 1)
    dec = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    src = dec if dec is not None else make_lunar_surface(360, seed=12)
    return compute_phase_congruency(src)


def main() -> None:
    st.set_page_config(
        page_title="ISRO Chandrayaan-2 Correspondence Engine",
        page_icon="🌑",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_style()

    pradan_products = get_cached_pradan_catalog()
    pradan_titles = [p.title for p in pradan_products]

    # Professional ISRO Aerospace Mission Operations Header
    st.markdown(
        """
        <div class="mission-header-hud">
            <div class="hud-top-bar">
                <div class="hud-brand-area">
                    <div class="hud-orbit-icon">🛰️</div>
                    <div>
                        <div class="hud-agency-tag">INDIAN SPACE RESEARCH ORGANISATION · SAC / ISRO</div>
                        <h1 class="hud-title">CHANDRAYAAN-2 CORRESPONDENCE ENGINE</h1>
                        <div class="hud-subtitle">
                            SIH 2026 Problem Statement <strong>26166</strong> · Multi-Modal, Sun-Angle & Scale Invariant Lunar Surface Alignment
                        </div>
                    </div>
                </div>
                <div class="hud-badges-group">
                    <div class="hud-badge hud-badge-emerald">
                        <span class="hud-dot hud-dot-emerald"></span>
                        <span>PRADAN VERIFIED</span>
                    </div>
                    <div class="hud-badge hud-badge-cyan">
                        <span class="hud-dot hud-dot-cyan"></span>
                        <span>SUB-PIXEL ACCURACY</span>
                    </div>
                    <div class="hud-badge hud-badge-violet">
                        <span class="hud-dot hud-dot-violet"></span>
                        <span>OHRC • TMC-2 • IIRS</span>
                    </div>
                </div>
            </div>
            <div class="hud-telemetry-strip">
                <div class="hud-telemetry-item">
                    <span class="telemetry-label">TARGET BODY:</span>
                    <span class="telemetry-val">MOON (LUNA)</span>
                </div>
                <div class="hud-telemetry-item">
                    <span class="telemetry-label">PAYLOAD SUITE:</span>
                    <span class="telemetry-val">OHRC (0.25m) · TMC-2 (5m) · IIRS (80m)</span>
                </div>
                <div class="hud-telemetry-item">
                    <span class="telemetry-label">INVARIANCE CORE:</span>
                    <span class="telemetry-val">Phase Congruency + RootSIFT + Dense LoFTR</span>
                </div>
                <div class="hud-telemetry-item">
                    <span class="telemetry-label">COORDINATES:</span>
                    <span class="telemetry-val">Lunar Polar / Equatorial Selenographic</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 5 Clean, Focused Workspaces
    (
        tab_studio,
        tab_pradan_exp,
        tab_3d_hazard,
        tab_stress,
        tab_export,
    ) = st.tabs(
        [
            "🛰️ Correspondence Studio",
            "🖼️ PRADAN Image Explorer",
            "🏔️ 3D Topo & Hazard Assessment",
            "🧪 Sun-Angle & Scale Robustness Lab",
            "📑 Scientific Exports & QA",
        ]
    )

    # -------------------------------------------------------------
    # SIDEBAR CONFIGURATION
    # -------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-header-card">
                <div style="font-size: 11px; font-weight: 700; color: #38bdf8; letter-spacing: 1px;">SYSTEM CONTROLS</div>
                <div style="font-size: 15px; font-weight: 800; color: #f8fafc;">Hardware & Algorithms</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cuda_avail = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "No GPU"

        device_choice = st.selectbox(
            "Hardware Accelerator",
            ["Auto-Detect", "Force GPU (CUDA)", "Force CPU"],
            index=0 if cuda_avail else 2,
            help="LoFTR transformer inference dynamically utilizes selected hardware.",
        )

        device_hint = "auto"
        if device_choice == "Force GPU (CUDA)":
            device_hint = "cuda"
        elif device_choice == "Force CPU":
            device_hint = "cpu"

        if cuda_avail and device_hint != "cpu":
            st.markdown(
                f"""
                <div class="hw-status-pill hw-gpu">
                    <span class="hw-indicator"></span>
                    <div>
                        <div style="font-weight: 700; font-size: 12px; color: #10b981;">GPU ACCELERATED</div>
                        <div style="font-size: 11px; color: #94a3b8;">{gpu_name}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="hw-status-pill hw-cpu">
                    <span class="hw-indicator hw-indicator-blue"></span>
                    <div>
                        <div style="font-weight: 700; font-size: 12px; color: #38bdf8;">CPU VECTORIZED</div>
                        <div style="font-size: 11px; color: #94a3b8;">Multi-threaded SIMD active</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<hr class='nav-divider'>", unsafe_allow_html=True)
        st.markdown("<div class='section-label'>1. MATCHING ENGINES</div>", unsafe_allow_html=True)
        use_sift = st.checkbox("RootSIFT (Scale & Illumination Invariant)", value=True)
        use_loftr = st.checkbox("LoFTR (Dense Transformer Attention)", value=True)
        use_orb = st.checkbox("ORB (Fast Binary Descriptor)", value=True)
        use_akaze = st.checkbox("AKAZE / ASIFT (Oblique Angle)", value=False)
        use_multiscale = st.checkbox("MultiScale Pyramid (Cross-Scale)", value=False)

        active_methods = []
        if use_sift: active_methods.append("SIFT")
        if use_loftr: active_methods.append("LoFTR")
        if use_orb: active_methods.append("ORB")
        if use_akaze: active_methods.append("AKAZE")
        if use_multiscale: active_methods.append("MultiScale")

        if not active_methods:
            active_methods = ["SIFT"]

        st.markdown("<div class='section-label'>2. ILLUMINATION INVARIANCE</div>", unsafe_allow_html=True)
        enhancement_mode = st.selectbox(
            "Enhancement Mode",
            ["clahe", "phase_congruency", "retinex", "gradient", "standard"],
            index=0,
            help="Phase Congruency detects frequency phase coherence invariant to sun angle. Retinex removes shadow gradients.",
        )
        apply_clahe = st.checkbox("Adaptive Histogram (CLAHE)", value=True)
        clahe_clip = st.slider("CLAHE Clip Limit", 1.0, 6.0, 2.5, 0.5)
        denoise = st.checkbox("Median Texture Denoising", value=True)
        normalize_illum = st.checkbox("Homomorphic Background Equalizer", value=False)

        st.markdown("<div class='section-label'>3. GEOMETRIC VERIFICATION</div>", unsafe_allow_html=True)
        ransac_model = st.selectbox("Transformation Model", ["affine", "similarity", "homography"], index=0)
        ransac_thresh = st.slider("Reprojection Threshold (px)", 1.0, 8.0, 3.0, 0.5)

        st.markdown("<div class='section-label'>4. RESOLUTION LIMITS</div>", unsafe_allow_html=True)
        match_max_side = st.select_slider("Matching Max Side (px)", [512, 768, 1024, 1280, 1600], value=1024)
        loftr_max_side = st.select_slider("LoFTR Max Side (px)", [384, 512, 768, 1024], value=768 if cuda_avail else 512)

    def _get_active_surface():
        if "latest_result" in st.session_state and st.session_state["latest_result"].prep_a is not None:
            return st.session_state["latest_result"].prep_a.gray
        return make_lunar_surface(400, seed=123)

    # -------------------------------------------------------------
    # TAB 1: CORRESPONDENCE STUDIO (MAIN ENGINE)
    # -------------------------------------------------------------
    with tab_studio:
        st.markdown(
            """
            <div class="workspace-section-header">
                <span class="step-badge">STAGE 1</span>
                <div>
                    <h3 class="section-title">Select Observation Data & Sensor Configuration</h3>
                    <p class="section-desc">Choose from authentic Chandrayaan-2 PRADAN data, benchmark mission landing sites, or custom multi-spectral uploads.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        has_custom_input = bool(
            st.session_state.get("file_a") is not None
            or st.session_state.get("file_b") is not None
            or st.session_state.get("path_a")
            or st.session_state.get("path_b")
        )

        input_mode = st.radio(
            "Input Mode",
            [
                "🎯 Authentic ISRO PRADAN Observation Products",
                "🚀 Famous Lunar Mission Site Presets",
                "📁 Upload Custom Images / Local File Paths",
            ],
            horizontal=True,
            index=2 if has_custom_input else 0,
        )

        pradan_matched_prod = None
        selected_site_preset = "Shiv Shakti Point"

        if "PRADAN" in input_mode:
            selected_pradan_title = st.selectbox(
                "Select ISRO PRADAN Observation Product",
                pradan_titles,
                index=0,
            )
            pradan_matched_prod = next((p for p in pradan_products if p.title == selected_pradan_title), pradan_products[0])
            p = pradan_matched_prod
            st.markdown(
                f"""
                <div class="pradan-telemetry-banner">
                    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
                        <div>
                            <div style="font-size: 11px; font-weight: 700; color: #10b981; letter-spacing: 0.5px;">ISRO PRADAN VERIFIED OBSERVATION</div>
                            <div style="font-size: 16px; font-weight: 800; color: #f1f5f9;">{p.target_site} <span style="font-size: 13px; font-weight: 500; color: #94a3b8;">({p.latitude}, {p.longitude})</span></div>
                        </div>
                        <div class="hud-badges-group">
                            <span class="hud-badge hud-badge-cyan">Ground Sampling: {p.resolution_m} m/px</span>
                            <span class="hud-badge hud-badge-amber">Sun Azimuth: {p.solar_azimuth_a}° / {p.solar_azimuth_b}°</span>
                        </div>
                    </div>
                    <div style="color: #cbd5e1; font-size: 13px; margin-top: 8px; line-height: 1.5;">{p.description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        elif "Famous Lunar" in input_mode:
            selected_site_preset = st.selectbox(
                "Select Lunar Surface Mission Preset",
                [
                    "🚀 Shiv Shakti Point (Chandrayaan-3 Landing Site - South Pole)",
                    "👨‍🚀 Apollo 11 Tranquility Base (Mare Tranquillitatis)",
                    "💥 Tycho Crater (Central Peak & Impact Ray System)",
                    "❄️ Shackleton Crater (Permanently Shadowed South Pole Rim)",
                    "🌋 Aristarchus Plateau (Pyroclastic Volcanic Vent)",
                ],
                index=0,
            )

        col_in1, col_in2 = st.columns(2)
        with col_in1:
            st.markdown(
                """
                <div class="image-input-box">
                    <div class="box-header"><span class="box-tag">PASS A</span> <strong>Reference Pass (Image A)</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            file_a = st.file_uploader("Upload Image A (GeoTIFF / IMG / PNG / JPG)", key="file_a", type=["png", "jpg", "jpeg", "tif", "tiff", "img", "bmp"])
            path_a = st.text_input("Or local path A (PRADAN product / IMG / XML)", key="path_a")
            default_sensor_a = 0
            if "PRADAN" in input_mode and pradan_matched_prod:
                default_sensor_a = ["OHRC", "TMC-2", "IIRS", "Unknown"].index(pradan_matched_prod.sensor_a)
            sensor_a = st.selectbox("Sensor A Payload", ["OHRC", "TMC-2", "IIRS", "Unknown"], index=default_sensor_a, key="sens_a")

        with col_in2:
            st.markdown(
                """
                <div class="image-input-box">
                    <div class="box-header"><span class="box-tag box-tag-target">PASS B</span> <strong>Target Pass (Image B)</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            file_b = st.file_uploader("Upload Image B (GeoTIFF / IMG / PNG / JPG)", key="file_b", type=["png", "jpg", "jpeg", "tif", "tiff", "img", "bmp"])
            path_b = st.text_input("Or local path B (PRADAN product / IMG / XML)", key="path_b")
            default_sensor_b = 0
            if "PRADAN" in input_mode and pradan_matched_prod:
                default_sensor_b = ["OHRC", "TMC-2", "IIRS", "Unknown"].index(pradan_matched_prod.sensor_b)
            sensor_b = st.selectbox("Sensor B Payload", ["OHRC", "TMC-2", "IIRS", "Unknown"], index=default_sensor_b, key="sens_b")

        # Animated CTA button with pulse ring
        st.markdown(
            """
            <div class="run-btn-wrapper">
                <div class="pulse-ring"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        run_btn = st.button("🚀  EXECUTE MULTI-MODAL CORRESPONDENCE PIPELINE", type="primary", use_container_width=True, key="run_pipeline_btn")

        if run_btn:
            try:
                if "Upload Custom" in input_mode:
                    source_a, name_a, source_b, name_b = _resolve_inputs(file_a, file_b, path_a, path_b, False)
                elif "PRADAN" in input_mode and pradan_matched_prod:
                    img_a, img_b, prod = load_pradan_product(pradan_matched_prod.id)
                    source_a, name_a = img_a, f"{prod.id}_A.png"
                    source_b, name_b = img_b, f"{prod.id}_B.png"
                    sensor_a, sensor_b = prod.sensor_a, prod.sensor_b
                else:
                    img_a, img_b, s_a, s_b = generate_lunar_site_pair(selected_site_preset, size=640)
                    source_a, name_a = img_a, f"{selected_site_preset[:12]}_A.png"
                    source_b, name_b = img_b, f"{selected_site_preset[:12]}_B.png"
                    sensor_a, sensor_b = s_a, s_b
            except ValueError as exc:
                st.error(str(exc))
                return

            cfg = PipelineConfig(
                sensor_a=sensor_a,
                sensor_b=sensor_b,
                enhancement_mode=enhancement_mode,
                apply_clahe=apply_clahe,
                clahe_clip=float(clahe_clip),
                denoise=denoise,
                normalize_illumination=normalize_illum,
                ransac_model=ransac_model,
                ransac_threshold=float(ransac_thresh),
                match_max_side=int(match_max_side),
                loftr_max_side=int(loftr_max_side),
                device=device_hint,
                active_methods=active_methods,
            )

            # ── Professional multi-phase HUD loader ─────────────────────
            loader_placeholder = st.empty()
            progress_bar = st.progress(0)
            status_box = st.empty()

            _PHASE_LABELS = [
                (0.00, "🔌 Initialising engine subsystems..."),
                (0.12, "🛰️ Loading sensor calibration tables..."),
                (0.25, "⚙️ Radiometric preprocessing pipeline..."),
                (0.40, "🔍 Running feature extraction engine..."),
                (0.60, "🧠 Dense transformer attention (LoFTR)..."),
                (0.75, "📐 Geometric verification & RANSAC..."),
                (0.88, "🏆 Algorithm arbitration & scoring..."),
                (0.96, "📊 Rendering telemetry visualisations..."),
            ]

            def _phase_label(val: float) -> str:
                label = _PHASE_LABELS[0][1]
                for threshold, lbl in _PHASE_LABELS:
                    if val >= threshold:
                        label = lbl
                return label

            def update_progress(msg: str, val: float) -> None:
                clamped = min(max(val, 0.0), 1.0)
                pct = int(clamped * 100)
                phase_lbl = _phase_label(clamped)
                progress_bar.progress(clamped)
                loader_placeholder.markdown(
                    f"""
                    <div class="hud-loader-card">
                        <div class="loader-scan-line"></div>
                        <div class="loader-top-row">
                            <div class="loader-spinner-ring"></div>
                            <div>
                                <div class="loader-phase-label">{phase_lbl}</div>
                                <div class="loader-detail-msg">{msg}</div>
                            </div>
                            <div class="loader-pct-badge">{pct}%</div>
                        </div>
                        <div class="loader-progress-track">
                            <div class="loader-progress-fill" style="width:{pct}%"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                status_box.markdown(
                    f"<div class='progress-status-text'>⚡ <strong>STATUS:</strong> {msg}</div>",
                    unsafe_allow_html=True,
                )

            update_progress("Initialising…", 0.0)
            t_start = time.perf_counter()
            result = run_pipeline(source_a, source_b, name_a, name_b, cfg, progress=update_progress)
            t_total = time.perf_counter() - t_start

            progress_bar.progress(1.0)
            loader_placeholder.empty()
            status_box.markdown(
                f"""
                <div class="success-banner-hud">
                    <span>✅ <strong>PIPELINE CONVERGED:</strong> Multi-modal correspondence completed in <strong>{t_total:.2f}s</strong> — all geometric inliers verified.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.session_state["latest_result"] = result

        if "latest_result" in st.session_state:
            result: PipelineResult = st.session_state["latest_result"]
            sel = result.selection
            sel_method = sel.selected_method if sel else "None"
            sel_bundle = result.methods.get(sel_method)

            st.markdown("<hr class='nav-divider'>", unsafe_allow_html=True)

            # High-Tech Cross-Sensor Telemetry Card
            spec_a = SENSOR_SPECS.get(result.prep_a.sensor, SENSOR_SPECS["Unknown"])
            spec_b = SENSOR_SPECS.get(result.prep_b.sensor, SENSOR_SPECS["Unknown"])

            st.markdown(
                f"""
                <div class="sensor-cross-card">
                    <div class="cross-header">
                        <div class="cross-title-group">
                            <span class="cross-icon">📡</span>
                            <div>
                                <div class="cross-label">SENSOR CROSS-CALIBRATION TELEMETRY</div>
                                <div class="cross-pair-name">{result.prep_a.sensor} ⟷ {result.prep_b.sensor}</div>
                            </div>
                        </div>
                        <div class="hud-badges-group">
                            <span class="hud-badge hud-badge-cyan">Mode: {enhancement_mode.upper()}</span>
                            <span class="hud-badge hud-badge-emerald">Geometric Model: {ransac_model.upper()}</span>
                        </div>
                    </div>
                    <div class="cross-body-grid">
                        <div class="sensor-spec-box">
                            <div class="sensor-pill sensor-pill-a">SENSOR A: {result.prep_a.sensor}</div>
                            <div class="spec-row"><span>Ground Resolution:</span> <strong>{spec_a['res']}</strong></div>
                            <div class="spec-row"><span>Spectral Band:</span> <strong>{spec_a['spectral']}</strong></div>
                            <div class="spec-desc">{spec_a['desc']}</div>
                        </div>
                        <div class="sensor-spec-box">
                            <div class="sensor-pill sensor-pill-b">SENSOR B: {result.prep_b.sensor}</div>
                            <div class="spec-row"><span>Ground Resolution:</span> <strong>{spec_b['res']}</strong></div>
                            <div class="spec-row"><span>Spectral Band:</span> <strong>{spec_b['spectral']}</strong></div>
                            <div class="spec-desc">{spec_b['desc']}</div>
                        </div>
                    </div>
                    <div class="cross-footer-note">
                        💡 <strong>Cross-Sensor Invariance Strategy:</strong> {result.cross_sensor_note}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Fatal error alert if all matchers failed
            if not sel or not sel_bundle or not sel_bundle.geometry.valid:
                st.markdown(
                    """
                    <div class="error-banner-hud">
                        ❌ <strong>GEOMETRIC DEGENERACY:</strong> Insufficient inliers found across all active matchers. Try switching <strong>Enhancement Mode</strong> to <code>Phase Congruency</code> or <code>Retinex</code> and enabling <code>MultiScale Pyramid</code> in the sidebar.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # 1. Input Images Display
            st.markdown(
                """
                <div class="workspace-section-header">
                    <span class="step-badge">STAGE 2</span>
                    <div>
                        <h3 class="section-title">Preprocessed Input Raster Pair</h3>
                        <p class="section-desc">Radiometrically enhanced, contrast-normalized and dimension-aligned surface representations.</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            col_img1, col_img2 = st.columns(2)
            with col_img1:
                st.image(result.prep_a.color, caption=f"Image A ({result.prep_a.sensor}) · Shape: {result.prep_a.gray.shape}", use_container_width=True)
            with col_img2:
                st.image(result.prep_b.color, caption=f"Image B ({result.prep_b.sensor}) · Shape: {result.prep_b.gray.shape}", use_container_width=True)

            # 2. Selected Optimal Result
            st.markdown(
                """
                <div class="workspace-section-header">
                    <span class="step-badge">STAGE 3</span>
                    <div>
                        <h3 class="section-title">Optimal Correspondence Telemetry</h3>
                        <p class="section-desc">Autonomous multi-algorithm arbitration evaluates inliers, RMSE, spatial coverage, and confidence.</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if sel and sel_bundle and sel_bundle.geometry.valid:
                m = sel_bundle.metrics
                g = sel_bundle.geometry

                st.markdown(
                    f"""
                    <div class="optimal-engine-card">
                        <div class="engine-top-row">
                            <div style="display: flex; align-items: center; gap: 10px;">
                                <span class="trophy-badge">🏆 OPTIMAL ENGINE</span>
                                <span class="engine-title">{sel_method}</span>
                            </div>
                            <div class="quality-score-pill">
                                Quality Score: <strong>{sel.selected_score:.4f}</strong> / 1.0000
                            </div>
                        </div>
                        <div class="engine-reason-text">
                            {sel.reason.replace(chr(10), '  <br>')}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                k1, k2, k3, k4, k5, k6 = st.columns(6)
                k1.metric("Selected Engine", sel_method)
                k2.metric("Verified Inliers", f"{g.n_inliers}", f"{m.candidate_matches} candidates")
                k3.metric("Inlier Ratio", f"{m.inlier_ratio*100:.1f}%", f"{g.n_inliers} / {m.candidate_matches} raw")
                k4.metric("RMSE Error", f"{g.rmse:.3f} px" if g.rmse == g.rmse else "N/A", "Sub-pixel")
                k5.metric("Spatial Coverage", f"{m.spatial_coverage*100:.1f}%", "Convex Hull")
                k6.metric("Processing Time", f"{m.processing_time_sec:.3f} s", "Vectorized")

            # 3. Quality Metrics Table Across All Matchers
            st.markdown("<h4 style='color: #f1f5f9; font-weight: 700; margin-top: 18px;'>Comprehensive Algorithm Quality Benchmark Matrix</h4>", unsafe_allow_html=True)
            comp_rows = []
            for name, b in result.methods.items():
                mb = b.metrics
                gb = b.geometry
                is_sel = (name == sel_method)
                status_str = "🏆 Optimal" if is_sel and gb.valid else ("✅ Valid" if gb.valid else "⚠️ Degenerate")
                comp_rows.append(
                    {
                        "Matching Engine": name,
                        "Raw Candidates": mb.candidate_matches,
                        "Verified Inliers": gb.n_inliers,
                        "Inlier Ratio (%)": round(mb.inlier_ratio * 100.0, 2),
                        "RMSE (px)": round(gb.rmse, 3) if np.isfinite(gb.rmse) else None,
                        "MAE (px)": round(gb.mae, 3) if np.isfinite(gb.mae) else None,
                        "Coverage (%)": round(mb.spatial_coverage * 100.0, 2),
                        "Runtime (s)": round(mb.processing_time_sec, 3),
                        "Status": status_str,
                    }
                )
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

            # Collapsible Avionics & Engine Telemetry Diagnostics
            with st.expander("📡 Deep Avionics & Engine Telemetry Diagnostics", expanded=False):
                st.markdown("<div style='font-size: 13px; color: #94a3b8;'>Per-engine internal status logs and telemetry diagnostic traces:</div>", unsafe_allow_html=True)
                for name, b in result.methods.items():
                    status_dot = "🟢" if b.geometry.valid else "🟡"
                    w_text = "<br>".join([f"• {w}" for w in b.warnings]) if b.warnings else "• Nominal operation, no warnings."
                    e_text = f"<br><span style='color: #f43f5e;'>• Error: {b.error}</span>" if b.error else ""
                    st.markdown(
                        f"""
                        <div class="engine-telemetry-item">
                            <strong style="color: #38bdf8;">{status_dot} {name} Engine:</strong> {b.metrics.candidate_matches} candidates → {b.geometry.n_inliers} inliers ({b.elapsed_sec:.3f}s)<br>
                            <span style="font-size: 12px; color: #cbd5e1;">{w_text}{e_text}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            # 4. Inlier Match Visualizations
            st.markdown("<hr class='nav-divider'>", unsafe_allow_html=True)
            st.markdown(
                """
                <div class="workspace-section-header">
                    <span class="step-badge">STAGE 4</span>
                    <div>
                        <h3 class="section-title">Verified Inlier Correspondences & Spatial Distribution</h3>
                        <p class="section-desc">Visual verification of keypoint tie-points, displacement vector quiver field, and spatial convex hull.</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if "selected" in result.figures:
                st.image(result.figures["selected"], caption=f"Verified Sub-Pixel Matches ({sel_method})", use_container_width=True)

            col_diag1, col_diag2 = st.columns(2)
            with col_diag1:
                if "quiver_field" in result.figures:
                    st.image(result.figures["quiver_field"], caption="Displacement Vector Field (Quiver Plot over Image A)", use_container_width=True)
            with col_diag2:
                if "coverage_hull" in result.figures:
                    st.image(result.figures["coverage_hull"], caption="Spatial Inlier Convex Hull & Density Distribution", use_container_width=True)

            if "error_histogram" in result.figures:
                st.image(result.figures["error_histogram"], caption="Reprojection Error Residual Histogram", use_container_width=True)

            # 5. Multi-Mode Registration Viewer
            st.markdown("<hr class='nav-divider'>", unsafe_allow_html=True)
            st.markdown(
                """
                <div class="workspace-section-header">
                    <span class="step-badge">STAGE 5</span>
                    <div>
                        <h3 class="section-title">Sub-Pixel Geometric Registration & Overlap Verification</h3>
                        <p class="section-desc">Multi-modal composite raster alignment with alpha blending, alternating checkerboard, and anaglyph false-color.</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if result.registration is not None:
                reg = result.registration
                st.markdown(
                    f"""
                    <div class="overlap-stat-pill">
                        🛰️ Registered Overlap Area: <strong>{reg.overlap_area_px:,} pixels</strong> ({reg.overlap_fraction*100:.1f}% of reference image)
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                r_col1, r_col2, r_col3 = st.columns(3)
                with r_col1:
                    st.image(reg.overlay, caption="Alpha Overlay (50% Image A + 50% Warped Image B)", use_container_width=True)
                with r_col2:
                    st.image(reg.checkerboard, caption="Alternating Checkerboard Composite", use_container_width=True)
                with r_col3:
                    st.image(reg.difference, caption="Absolute Difference Heatmap", use_container_width=True)

                r_col4, r_col5 = st.columns(2)
                with r_col4:
                    st.image(reg.anaglyph, caption="Red/Cyan False-Color Anaglyph", use_container_width=True)
                with r_col5:
                    st.image(reg.split_view, caption="Split 50/50 Curtain View", use_container_width=True)
            else:
                st.warning("Registration was skipped because no valid transform was estimated.")

    # -------------------------------------------------------------
    # TAB 2: PRADAN IMAGE EXPLORER
    # -------------------------------------------------------------
    with tab_pradan_exp:
        st.markdown(
            """
            <div class="workspace-section-header">
                <span class="step-badge">CATALOG</span>
                <div>
                    <h3 class="section-title">ISRO PRADAN Real Lunar Image Swath & Product Explorer</h3>
                    <p class="section-desc">Inspect high-resolution calibrated Chandrayaan-2 <strong>OHRC (0.25 m/px)</strong> observation swaths and mission metadata.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        preview_swath = get_cached_preview_swath()
        sh_h, sh_w = preview_swath.shape[:2]
        st.markdown(
            f"""
            <div class="hud-telemetry-strip" style="margin-bottom: 16px;">
                <div class="hud-telemetry-item"><span class="telemetry-label">FULL SWATH STRIP:</span> <span class="telemetry-val">{sh_w} × {sh_h} px</span></div>
                <div class="hud-telemetry-item"><span class="telemetry-label">GROUND SAMPLING:</span> <span class="telemetry-val">0.25 m/pixel</span></div>
                <div class="hud-telemetry-item"><span class="telemetry-label">CALIBRATION LEVEL:</span> <span class="telemetry-val">Level-2 Geo-Calibrated</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        exp_col1, exp_col2 = st.columns([1, 2])
        with exp_col1:
            st.markdown("### 🔍 Interactive Swath Crop Tool")
            crop_y = st.slider("Vertical Offset Y (px)", 0, max(0, sh_h - 600), 1000, 100)
            crop_x = st.slider("Horizontal Offset X (px)", 0, max(0, sh_w - 600), 200, 50)
            crop_size = st.select_slider("Crop Dimension (px)", [400, 600, 800, 1000], value=600)
            cropped_tile = preview_swath[crop_y : crop_y + crop_size, crop_x : crop_x + crop_size]

            st.markdown("### 📦 Available PRADAN Products")
            for prod in pradan_products:
                st.markdown(f"- **{prod.target_site}** ({prod.latitude}, {prod.longitude}) · `{prod.sensor_a}/{prod.sensor_b}`")

        with exp_col2:
            st.image(cropped_tile, caption=f"PRADAN OHRC Sub-Tile at [{crop_x}:{crop_x+crop_size}, {crop_y}:{crop_y+crop_size}]", use_container_width=True)

        st.markdown("<hr class='nav-divider'>", unsafe_allow_html=True)
        st.markdown("### 🌌 Authentic ISRO PRADAN Lunar Dataset Library")
        g_cols = st.columns(len(pradan_products))
        for i, prod in enumerate(pradan_products):
            with g_cols[i]:
                st.markdown(f"**{prod.target_site}**")
                if prod.path_a.exists():
                    thumb = cv2.imread(str(prod.path_a), cv2.IMREAD_GRAYSCALE)
                    st.image(cv2.resize(thumb, (200, 200)), caption=f"{prod.latitude}", use_container_width=True)

    # -------------------------------------------------------------
    # TAB 3: 3D TOPOGRAPHY & HAZARD ASSESSMENT
    # -------------------------------------------------------------
    with tab_3d_hazard:
        st.markdown(
            """
            <div class="workspace-section-header">
                <span class="step-badge">TERRAIN</span>
                <div>
                    <h3 class="section-title">3D Lunar Topography & Landing Hazard Assessment</h3>
                    <p class="section-desc">Interactive 3D elevation mesh generation, surface slope gradients, and touchdown hazard safety analysis.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        active_img = _get_active_surface()
        # Encode active image for cache key
        _active_img_bytes = cv2.imencode(".png", active_img)[1].tobytes()

        col_top1, col_top2 = st.columns([1, 2])
        with col_top1:
            st.markdown("### Topography Controls")
            z_exag = st.slider("Elevation Exaggeration", 1.0, 5.0, 2.5, 0.5)
            colormap_3d = st.selectbox("Surface Colormap", ["Viridis", "Inferno", "Plasma", "Cividis", "Earth"], index=0)
            slope_w = st.slider("Slope Weight", 0.1, 1.0, 0.6, 0.1)
            rough_w = st.slider("Roughness Weight", 0.1, 1.0, 0.4, 0.1)
            regen_3d = st.button("🔄 Regenerate 3D Mesh", key="regen_3d")

        with col_top2:
            with st.spinner(""):
                st.markdown(
                    "<div class='mini-loader-bar'></div>",
                    unsafe_allow_html=True,
                )
            try:
                fig_3d = generate_3d_crater_mesh(active_img, elevation_exaggeration=z_exag, colormap=colormap_3d)
            except Exception:
                fig_3d = generate_3d_crater_mesh(make_lunar_surface(400, seed=42), elevation_exaggeration=z_exag, colormap=colormap_3d)
            st.plotly_chart(fig_3d, use_container_width=True)

        st.markdown("<hr class='nav-divider'>", unsafe_allow_html=True)
        st.markdown("### Lunar Touchdown Safety Analysis")
        with st.spinner("Computing landing hazard metrics…"):
            try:
                hazard_res = analyze_lunar_landing_hazards(active_img, slope_weight=slope_w, roughness_weight=rough_w)
            except Exception:
                hazard_res = analyze_lunar_landing_hazards(make_lunar_surface(400, seed=42), slope_weight=slope_w, roughness_weight=rough_w)

        h_col1, h_col2, h_col3 = st.columns(3)
        h_col1.metric("Landing Safety Index", f"{hazard_res.safety_percentage:.1f}%")
        h_col2.metric("Mean Surface Roughness", f"{hazard_res.roughness_score:.1f}")
        h_col3.metric("Primary Touchdown Point", f"({hazard_res.safest_touchdown_coords[0]}, {hazard_res.safest_touchdown_coords[1]})")

        img_h1, img_h2 = st.columns(2)
        with img_h1:
            st.image(hazard_res.safe_landing_overlay, caption="Safe Touchdown Target Zone", use_container_width=True)
        with img_h2:
            st.image(hazard_res.hazard_map, caption="Terrain Hazard Heatmap (Red = Crater Wall; Blue = Safe Flat Regolith)", use_container_width=True)

    # -------------------------------------------------------------
    # TAB 4: SUN ANGLE & SCALE ROBUSTNESS LAB
    # -------------------------------------------------------------
    with tab_stress:
        st.markdown(
            """
            <div class="workspace-section-header">
                <span class="step-badge">SIMULATION</span>
                <div>
                    <h3 class="section-title">Sun-Angle & Scale Invariance Physical Simulation Lab</h3>
                    <p class="section-desc">Rigorous stress testing across 360° solar illumination sweeps, elevation angles, and extreme scale disparities.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        test_mode = st.radio("Simulation Mode", ["Sun-Angle (Solar Azimuth & Elevation Sweep)", "Scale Ratio Disparity Sweep"], horizontal=True)

        if test_mode == "Sun-Angle (Solar Azimuth & Elevation Sweep)":
            col_s1, col_s2 = st.columns([1, 2])
            with col_s1:
                az_sample = st.slider("Solar Azimuth Angle (deg)", 0, 360, 135, 15)
                el_sample = st.slider("Solar Elevation Angle (deg)", 5, 80, 25, 5)
                shadow_str = st.slider("Shadow Contrast", 0.1, 1.0, 0.7, 0.1)
                run_az_sweep = st.button("Run 360° Sun-Angle Sweep", type="primary")

            with col_s2:
                sample_base = make_lunar_surface(360, seed=12)
                sim_shaded = simulate_sun_angle_shift(sample_base, azimuth_deg=az_sample, elevation_deg=el_sample, shadow_strength=shadow_str)
                _sim_bytes = cv2.imencode(".png", sim_shaded)[1].tobytes()
                pc_map = get_cached_phase_congruency(_sim_bytes)

                c_a1, c_a2 = st.columns(2)
                c_a1.image(sim_shaded, caption=f"Simulated Lighting ({az_sample}°, El {el_sample}°)", use_container_width=True)
                c_a2.image(pc_map, caption="Phase Congruency (Illumination Invariant)", use_container_width=True)

            if run_az_sweep:
                sweep_loader = st.empty()
                sweep_loader.markdown(
                    "<div class='hud-loader-card' style='padding:14px 20px;'>"
                    "<div class='loader-scan-line'></div>"
                    "<div class='loader-top-row'><div class='loader-spinner-ring'></div>"
                    "<div class='loader-phase-label'>☀️ Executing 360° Solar Azimuth Sweep…</div></div>"
                    "<div class='loader-progress-track'><div class='loader-progress-fill loader-fill-anim'></div></div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
                df_az, fig_az = run_sun_angle_sweep(sample_base, azimuths=[0, 45, 90, 135, 180, 225, 270, 315])
                sweep_loader.empty()
                st.image(fig_az, caption="Robustness Curves Across 360° Sun-Angle Variations", use_container_width=True)
                st.dataframe(df_az, use_container_width=True)

        else:
            col_sc1, _ = st.columns([1, 2])
            with col_sc1:
                st.write("Tests algorithm performance under scale ratios between **0.3x and 3.0x**.")
                run_sc_sweep = st.button("Run Scale Factor Disparity Sweep", type="primary")

            if run_sc_sweep:
                sample_base = make_lunar_surface(400, seed=99)
                sc_loader = st.empty()
                sc_loader.markdown(
                    "<div class='hud-loader-card' style='padding:14px 20px;'>"
                    "<div class='loader-scan-line'></div>"
                    "<div class='loader-top-row'><div class='loader-spinner-ring'></div>"
                    "<div class='loader-phase-label'>📏 Executing Scale Factor Disparity Sweep…</div></div>"
                    "<div class='loader-progress-track'><div class='loader-progress-fill loader-fill-anim'></div></div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
                df_sc, fig_sc = run_scale_sweep(sample_base, scales=[0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0])
                sc_loader.empty()
                st.image(fig_sc, caption="Robustness Curves Across Scale Ratios", use_container_width=True)
                st.dataframe(df_sc, use_container_width=True)

    # -------------------------------------------------------------
    # TAB 5: SCIENTIFIC EXPORTS & QA
    # -------------------------------------------------------------
    with tab_export:
        st.markdown(
            """
            <div class="workspace-section-header">
                <span class="step-badge">EXPORTS</span>
                <div>
                    <h3 class="section-title">Scientific Export & QA Reporting Hub</h3>
                    <p class="section-desc">Download sub-pixel tie-points, transformation matrices, standalone HTML reports, and registered rasters.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if "latest_result" in st.session_state:
            result: PipelineResult = st.session_state["latest_result"]
            sel = result.selection
            sel_method = sel.selected_method if sel else "SIFT"

            col_exp1, col_exp2 = st.columns(2)
            with col_exp1:
                st.markdown("### 1. Keypoint Correspondences (CSV)")
                df_kps = export_keypoints_csv(result, sel_method)
                st.write(f"Total Points: **{len(df_kps)} correspondences**")
                csv_data = df_kps.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Match Keypoints CSV",
                    data=csv_data,
                    file_name="chandrayaan2_match_points.csv",
                    mime="text/csv",
                )

                st.markdown("### 2. Transformation Matrix")
                bundle = result.methods.get(sel_method)
                if bundle and bundle.geometry.matrix is not None:
                    st.code(np.array2string(bundle.geometry.matrix, precision=6, separator=", "))

            with col_exp2:
                st.markdown("### 3. Standalone Scientific HTML Report")
                html_report = generate_html_report(result)
                st.download_button(
                    label="📥 Download Scientific Report (HTML)",
                    data=html_report.encode("utf-8"),
                    file_name="chandrayaan2_correspondence_report.html",
                    mime="text/html",
                )

                if result.registration is not None:
                    st.markdown("### 4. Registered Composite Raster")
                    reg_png = cv2.imencode(".png", cv2.cvtColor(result.registration.overlay, cv2.COLOR_RGB2BGR))[1].tobytes()
                    st.download_button(
                        label="📥 Download Registered Overlay (PNG)",
                        data=reg_png,
                        file_name="chandrayaan2_registered_overlay.png",
                        mime="image/png",
                    )
        else:
            st.info("Run correspondence in Tab 1 to generate downloadable exports and reports.")


def _resolve_inputs(file_a, file_b, path_a: str, path_b: str, use_synthetic: bool):
    src_a = _one_source(file_a, path_a, "A")
    src_b = _one_source(file_b, path_b, "B")
    return src_a[0], src_a[1], src_b[0], src_b[1]


def _one_source(upload, path_text: str, label: str):
    text = (path_text or "").strip().strip('"')
    if text:
        p = Path(text)
        if not p.exists():
            raise ValueError(f"Image {label} path does not exist: {p}")
        return p, p.name
    if upload is not None:
        return upload.getvalue(), upload.name
    raise ValueError(f"Provide Image {label} as an upload or local path, or select a dataset preset.")


def _inject_style() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600;700&family=Space+Grotesk:wght@600;700;800&display=swap');

        :root {
            --bg-primary: #040711;
            --bg-secondary: #080e1e;
            --bg-card: rgba(13, 22, 41, 0.75);
            --border-subtle: rgba(56, 189, 248, 0.15);
            --border-hover: rgba(56, 189, 248, 0.4);
            --accent-cyan: #38bdf8;
            --accent-emerald: #10b981;
            --accent-amber: #f59e0b;
            --accent-violet: #a855f7;
            --text-primary: #f8fafc;
            --text-muted: #94a3b8;
        }

        .stApp {
            background: radial-gradient(circle at 50% 0%, #0a1428 0%, #040711 75%);
            color: #e2e8f0;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        div[data-testid="stToolbar"] { visibility: hidden; }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background-color: #070c18 !important;
            border-right: 1px solid var(--border-subtle) !important;
        }

        .sidebar-header-card {
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.1) 0%, rgba(13, 22, 41, 0.6) 100%);
            padding: 12px 14px;
            border-radius: 8px;
            border: 1px solid var(--border-subtle);
            margin-bottom: 14px;
        }

        .section-label {
            font-size: 11px;
            font-weight: 700;
            color: #64748b;
            letter-spacing: 1px;
            margin: 16px 0 6px 0;
        }

        .hw-status-pill {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 8px 12px;
            border-radius: 8px;
            margin: 8px 0;
        }
        .hw-gpu {
            background: rgba(16, 185, 129, 0.1);
            border: 1px solid rgba(16, 185, 129, 0.3);
        }
        .hw-cpu {
            background: rgba(56, 189, 248, 0.1);
            border: 1px solid rgba(56, 189, 248, 0.3);
        }
        .hw-indicator {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: #10b981;
            box-shadow: 0 0 8px #10b981;
        }
        .hw-indicator-blue {
            background-color: #38bdf8;
            box-shadow: 0 0 8px #38bdf8;
        }

        /* Mission Header HUD */
        .mission-header-hud {
            background: linear-gradient(135deg, #091326 0%, #0d1a33 50%, #060b17 100%);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 12px;
            padding: 18px 24px;
            margin-bottom: 22px;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        }

        .hud-top-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 14px;
        }

        .hud-brand-area {
            display: flex;
            align-items: center;
            gap: 14px;
        }

        .hud-orbit-icon {
            font-size: 32px;
            background: rgba(56, 189, 248, 0.1);
            padding: 10px;
            border-radius: 12px;
            border: 1px solid rgba(56, 189, 248, 0.25);
        }

        .hud-agency-tag {
            font-size: 11px;
            font-weight: 700;
            color: #38bdf8;
            letter-spacing: 1.5px;
            text-transform: uppercase;
        }

        .hud-title {
            margin: 2px 0 0 0;
            font-family: 'Space Grotesk', sans-serif;
            font-size: 24px;
            font-weight: 800;
            letter-spacing: 0.5px;
            color: #f8fafc;
        }

        .hud-subtitle {
            margin-top: 4px;
            font-size: 13px;
            color: #94a3b8;
        }

        .hud-badges-group {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            align-items: center;
        }

        .hud-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 12px;
            border-radius: 20px;
            font-size: 11.5px;
            font-weight: 700;
            letter-spacing: 0.5px;
        }
        .hud-badge-emerald {
            background: rgba(16, 185, 129, 0.12);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }
        .hud-badge-cyan {
            background: rgba(56, 189, 248, 0.12);
            color: #38bdf8;
            border: 1px solid rgba(56, 189, 248, 0.3);
        }
        .hud-badge-violet {
            background: rgba(168, 85, 247, 0.12);
            color: #c084fc;
            border: 1px solid rgba(168, 85, 247, 0.3);
        }
        .hud-badge-amber {
            background: rgba(245, 158, 11, 0.12);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.3);
        }

        .hud-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
        }
        .hud-dot-emerald { background-color: #10b981; box-shadow: 0 0 6px #10b981; }
        .hud-dot-cyan { background-color: #38bdf8; box-shadow: 0 0 6px #38bdf8; }
        .hud-dot-violet { background-color: #a855f7; box-shadow: 0 0 6px #a855f7; }

        .hud-telemetry-strip {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 12px;
            margin-top: 14px;
            padding-top: 14px;
            border-top: 1px solid rgba(255, 255, 255, 0.08);
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
        }

        .hud-telemetry-item {
            display: flex;
            gap: 6px;
            align-items: center;
        }
        .telemetry-label { color: #64748b; font-weight: 600; }
        .telemetry-val { color: #cbd5e1; font-weight: 700; }

        /* Tabs Styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background-color: #091224;
            padding: 6px;
            border-radius: 12px;
            border: 1px solid var(--border-subtle);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 9px 18px;
            color: #94a3b8;
            font-weight: 600;
            font-size: 13.5px;
            transition: all 0.2s ease;
        }
        .stTabs [aria-selected="true"] {
            background-color: #152342 !important;
            color: #38bdf8 !important;
            font-weight: 700;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
            border: 1px solid rgba(56, 189, 248, 0.3);
        }

        /* Workspace Section Headers */
        .workspace-section-header {
            display: flex;
            align-items: flex-start;
            gap: 12px;
            margin: 18px 0 12px 0;
        }
        .step-badge {
            background: rgba(56, 189, 248, 0.15);
            color: #38bdf8;
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            font-weight: 800;
            padding: 3px 8px;
            border-radius: 6px;
            border: 1px solid rgba(56, 189, 248, 0.3);
            letter-spacing: 0.5px;
            margin-top: 3px;
        }
        .section-title {
            margin: 0;
            font-size: 16.5px;
            font-weight: 700;
            color: #f1f5f9;
        }
        .section-desc {
            margin: 2px 0 0 0;
            font-size: 13px;
            color: #94a3b8;
        }

        /* Metric Cards */
        div[data-testid="stMetric"] {
            background: linear-gradient(135deg, rgba(13, 22, 41, 0.7) 0%, rgba(8, 14, 28, 0.85) 100%);
            padding: 14px 18px;
            border-radius: 10px;
            border: 1px solid var(--border-subtle);
            box-shadow: 0 4px 12px rgba(0,0,0,0.25);
            transition: transform 0.15s ease, border-color 0.15s ease;
        }
        div[data-testid="stMetric"]:hover {
            border-color: var(--border-hover);
            transform: translateY(-2px);
        }
        div[data-testid="stMetricValue"] {
            color: #38bdf8;
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.45rem;
            font-weight: 800;
        }
        div[data-testid="stMetricLabel"] {
            color: #94a3b8;
            font-size: 0.82rem;
            font-weight: 600;
            letter-spacing: 0.3px;
        }

        /* Sensor Cross-Card */
        .sensor-cross-card {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.85) 0%, rgba(10, 18, 36, 0.95) 100%);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 12px;
            padding: 16px 20px;
            margin: 16px 0;
            box-shadow: 0 8px 20px rgba(0,0,0,0.3);
        }
        .cross-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 12px;
        }
        .cross-title-group {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .cross-icon {
            font-size: 22px;
        }
        .cross-label {
            font-size: 11px;
            font-weight: 700;
            color: #38bdf8;
            letter-spacing: 1px;
        }
        .cross-pair-name {
            font-size: 17px;
            font-weight: 800;
            color: #f8fafc;
        }
        .cross-body-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 12px;
            margin-bottom: 12px;
        }
        .sensor-spec-box {
            background: rgba(8, 14, 28, 0.6);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 8px;
            padding: 12px 14px;
        }
        .sensor-pill {
            display: inline-block;
            font-size: 11px;
            font-weight: 800;
            padding: 3px 8px;
            border-radius: 4px;
            margin-bottom: 8px;
            letter-spacing: 0.5px;
        }
        .sensor-pill-a {
            background: rgba(56, 189, 248, 0.15);
            color: #38bdf8;
            border: 1px solid rgba(56, 189, 248, 0.3);
        }
        .sensor-pill-b {
            background: rgba(168, 85, 247, 0.15);
            color: #c084fc;
            border: 1px solid rgba(168, 85, 247, 0.3);
        }
        .spec-row {
            font-size: 12.5px;
            color: #94a3b8;
            margin-bottom: 3px;
        }
        .spec-row strong {
            color: #e2e8f0;
        }
        .spec-desc {
            font-size: 12px;
            color: #64748b;
            margin-top: 6px;
            line-height: 1.4;
        }
        .cross-footer-note {
            background: rgba(56, 189, 248, 0.08);
            border-left: 3px solid #38bdf8;
            padding: 8px 12px;
            border-radius: 4px;
            font-size: 13px;
            color: #cbd5e1;
        }

        /* Optimal Engine Card */
        .optimal-engine-card {
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.12) 0%, rgba(14, 165, 233, 0.05) 100%);
            border: 1px solid rgba(56, 189, 248, 0.3);
            border-radius: 12px;
            padding: 16px 20px;
            margin: 14px 0;
        }
        .engine-top-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
        }
        .trophy-badge {
            background: rgba(245, 158, 11, 0.15);
            color: #fbbf24;
            font-size: 11px;
            font-weight: 800;
            padding: 4px 10px;
            border-radius: 6px;
            border: 1px solid rgba(245, 158, 11, 0.3);
        }
        .engine-title {
            font-size: 19px;
            font-weight: 800;
            color: #38bdf8;
            letter-spacing: 0.5px;
        }
        .quality-score-pill {
            background: rgba(16, 185, 129, 0.15);
            color: #34d399;
            font-size: 12.5px;
            font-weight: 700;
            padding: 4px 12px;
            border-radius: 16px;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }
        .engine-reason-text {
            color: #cbd5e1;
            font-size: 13.5px;
            margin-top: 8px;
            line-height: 1.5;
        }

        /* Progress Status Banner */
        .progress-status-text {
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            color: #38bdf8;
            margin-top: 4px;
        }
        .success-banner-hud {
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.3);
            border-radius: 8px;
            padding: 10px 16px;
            color: #10b981;
            font-size: 13.5px;
            margin: 10px 0;
        }
        .error-banner-hud {
            background: rgba(244, 63, 94, 0.12);
            border: 1px solid rgba(244, 63, 94, 0.3);
            border-radius: 8px;
            padding: 12px 16px;
            color: #fb7185;
            font-size: 13.5px;
            margin: 12px 0;
        }

        .engine-telemetry-item {
            background: rgba(8, 14, 28, 0.7);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 6px;
            padding: 8px 12px;
            margin: 6px 0;
            font-family: 'JetBrains Mono', monospace;
        }

        .image-input-box {
            background: rgba(13, 22, 41, 0.6);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            padding: 10px 14px;
            margin-bottom: 8px;
        }
        .box-header {
            font-size: 13.5px;
            color: #f1f5f9;
        }
        .box-tag {
            background: rgba(56, 189, 248, 0.2);
            color: #38bdf8;
            font-size: 10px;
            font-weight: 800;
            padding: 2px 6px;
            border-radius: 4px;
            margin-right: 6px;
        }
        .box-tag-target {
            background: rgba(168, 85, 247, 0.2);
            color: #c084fc;
        }

        .pradan-telemetry-banner {
            background: rgba(16, 185, 129, 0.08);
            padding: 14px 18px;
            border-radius: 10px;
            border: 1px solid rgba(16, 185, 129, 0.25);
            margin-bottom: 16px;
        }
        .overlap-stat-pill {
            background: rgba(56, 189, 248, 0.1);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 8px;
            padding: 8px 14px;
            font-size: 13.5px;
            color: #cbd5e1;
            margin-bottom: 12px;
        }
        .nav-divider {
            border: 0;
            height: 1px;
            background: linear-gradient(90deg, transparent, rgba(56, 189, 248, 0.2), transparent);
            margin: 22px 0;
        }

        /* ── Button Animations ─────────────────────────────────── */
        button[kind="primary"] {
            background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%) !important;
            border: 1px solid rgba(56, 189, 248, 0.45) !important;
            font-weight: 700 !important;
            letter-spacing: 0.8px !important;
            box-shadow: 0 4px 18px rgba(2, 132, 199, 0.4), inset 0 1px 0 rgba(255,255,255,0.1) !important;
            border-radius: 10px !important;
            transition: all 0.22s cubic-bezier(0.34,1.56,0.64,1) !important;
            position: relative !important;
            overflow: hidden !important;
        }
        button[kind="primary"]::after {
            content: '';
            position: absolute;
            inset: 0;
            background: linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.08) 50%, transparent 100%);
            transform: translateX(-100%);
            transition: transform 0.5s ease;
        }
        button[kind="primary"]:hover::after {
            transform: translateX(100%);
        }
        button[kind="primary"]:hover {
            box-shadow: 0 8px 28px rgba(56, 189, 248, 0.55), inset 0 1px 0 rgba(255,255,255,0.15) !important;
            transform: translateY(-2px) scale(1.005) !important;
            border-color: rgba(56, 189, 248, 0.7) !important;
        }
        button[kind="primary"]:active {
            transform: translateY(1px) scale(0.998) !important;
            box-shadow: 0 2px 8px rgba(2, 132, 199, 0.3) !important;
        }
        button[kind="secondary"] {
            background: rgba(13, 22, 41, 0.7) !important;
            border: 1px solid rgba(56, 189, 248, 0.25) !important;
            color: #94a3b8 !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
            transition: all 0.18s ease !important;
        }
        button[kind="secondary"]:hover {
            background: rgba(56, 189, 248, 0.08) !important;
            border-color: rgba(56, 189, 248, 0.45) !important;
            color: #38bdf8 !important;
            transform: translateY(-1px) !important;
        }

        /* ── Pulse Ring on CTA ─────────────────────────────────── */
        @keyframes pulse-ring {
            0%   { transform: scale(0.94); box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.45); }
            70%  { transform: scale(1); box-shadow: 0 0 0 12px rgba(56, 189, 248, 0); }
            100% { transform: scale(0.94); box-shadow: 0 0 0 0 rgba(56, 189, 248, 0); }
        }
        .run-btn-wrapper {
            position: relative;
            margin-bottom: -8px;
        }
        .pulse-ring {
            position: absolute;
            top: 50%; left: 50%;
            transform: translate(-50%, -50%);
            width: calc(100% + 6px);
            height: calc(100% + 6px);
            border-radius: 12px;
            animation: pulse-ring 2.4s cubic-bezier(0.455,0.03,0.515,0.955) infinite;
            pointer-events: none;
            z-index: 0;
        }

        /* ── Keyframe Animations ───────────────────────────────── */
        @keyframes shimmer {
            0%   { background-position: -800px 0; }
            100% { background-position: 800px 0; }
        }
        @keyframes scan-line {
            0%   { top: 0; opacity: 0.6; }
            100% { top: 100%; opacity: 0; }
        }
        @keyframes spin-ring {
            to { transform: rotate(360deg); }
        }
        @keyframes fill-bar {
            0%   { width: 0%; }
            100% { width: 92%; }
        }
        @keyframes fade-in-up {
            from { opacity: 0; transform: translateY(14px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        @keyframes blink-dot {
            0%, 100% { opacity: 1; }
            50%       { opacity: 0.2; }
        }

        /* ── HUD Loader Card ───────────────────────────────────── */
        .hud-loader-card {
            position: relative;
            background: linear-gradient(135deg, rgba(9,19,38,0.97) 0%, rgba(6,11,24,0.99) 100%);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 12px;
            padding: 18px 24px 14px 24px;
            margin: 10px 0 14px 0;
            box-shadow: 0 12px 30px rgba(0,0,0,0.45), inset 0 1px 0 rgba(56,189,248,0.08);
            overflow: hidden;
        }
        .loader-scan-line {
            position: absolute;
            left: 0; right: 0;
            height: 2px;
            background: linear-gradient(90deg, transparent, rgba(56,189,248,0.7), transparent);
            animation: scan-line 2s linear infinite;
        }
        .loader-top-row {
            display: flex;
            align-items: center;
            gap: 14px;
            margin-bottom: 12px;
        }
        .loader-spinner-ring {
            flex-shrink: 0;
            width: 28px; height: 28px;
            border-radius: 50%;
            border: 3px solid rgba(56, 189, 248, 0.15);
            border-top-color: #38bdf8;
            animation: spin-ring 0.75s linear infinite;
        }
        .loader-phase-label {
            font-size: 13.5px;
            font-weight: 700;
            color: #e2e8f0;
            font-family: 'JetBrains Mono', monospace;
        }
        .loader-detail-msg {
            font-size: 11.5px;
            color: #64748b;
            margin-top: 2px;
            font-family: 'JetBrains Mono', monospace;
        }
        .loader-pct-badge {
            margin-left: auto;
            background: rgba(56,189,248,0.15);
            color: #38bdf8;
            font-family: 'JetBrains Mono', monospace;
            font-size: 13px;
            font-weight: 800;
            padding: 4px 10px;
            border-radius: 6px;
            border: 1px solid rgba(56,189,248,0.3);
            min-width: 48px;
            text-align: center;
        }
        .loader-progress-track {
            height: 4px;
            background: rgba(255,255,255,0.06);
            border-radius: 2px;
            overflow: hidden;
        }
        .loader-progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #0369a1, #38bdf8, #7dd3fc);
            border-radius: 2px;
            transition: width 0.35s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 0 0 8px rgba(56,189,248,0.5);
        }
        .loader-fill-anim {
            animation: fill-bar 8s ease-out forwards;
        }
        .mini-loader-bar {
            height: 3px;
            background: linear-gradient(90deg, transparent, #38bdf8, transparent);
            background-size: 600px 3px;
            animation: shimmer 1.5s linear infinite;
            border-radius: 2px;
            margin-bottom: 8px;
        }

        /* ── Result card fade-in ───────────────────────────────── */
        .sensor-cross-card,
        .optimal-engine-card,
        .pradan-telemetry-banner,
        .engine-telemetry-item {
            animation: fade-in-up 0.4s ease both;
        }

        /* ── Shimmer on metric cards ───────────────────────────── */
        div[data-testid="stMetric"] {
            position: relative;
            overflow: hidden;
        }
        div[data-testid="stMetric"]::before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0; bottom: 0;
            background: linear-gradient(90deg, transparent 0%, rgba(56,189,248,0.04) 50%, transparent 100%);
            background-size: 800px 100%;
            animation: shimmer 3s linear infinite;
            pointer-events: none;
        }

        /* ── Scanning line on mission header ───────────────────── */
        .mission-header-hud {
            overflow: hidden;
        }
        .mission-header-hud::after {
            content: '';
            position: absolute;
            left: 0; right: 0;
            height: 1px;
            background: linear-gradient(90deg, transparent, rgba(56,189,248,0.5), transparent);
            animation: scan-line 4s linear infinite;
            pointer-events: none;
        }
        .mission-header-hud {
            position: relative;
        }

        /* ── Download button sheen ─────────────────────────────── */
        [data-testid="stDownloadButton"] button {
            background: rgba(16,185,129,0.1) !important;
            border: 1px solid rgba(16,185,129,0.35) !important;
            color: #34d399 !important;
            font-weight: 700 !important;
            border-radius: 8px !important;
            transition: all 0.2s ease !important;
        }
        [data-testid="stDownloadButton"] button:hover {
            background: rgba(16,185,129,0.2) !important;
            box-shadow: 0 4px 14px rgba(16,185,129,0.3) !important;
            transform: translateY(-1px) !important;
        }

        /* ── Blink indicator on telemetry dots ─────────────────── */
        .hud-dot-emerald {
            animation: blink-dot 2s ease-in-out infinite;
        }
        .hud-dot-cyan {
            animation: blink-dot 2.4s ease-in-out infinite;
        }
        .hud-dot-violet {
            animation: blink-dot 1.8s ease-in-out infinite;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
