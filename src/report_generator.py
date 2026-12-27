"""Scientific Report Generator and Keypoint Export Hub."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .pipeline import PipelineResult


def export_keypoints_csv(result: PipelineResult, method_name: str | None = None) -> pd.DataFrame:
    """Export all verified inlier and candidate keypoint correspondences as a structured DataFrame."""
    chosen_name = method_name or (result.selection.selected_method if result.selection else "SIFT")
    bundle = result.methods.get(chosen_name)
    if bundle is None:
        return pd.DataFrame()

    c_a = bundle.candidates_a
    c_b = bundle.candidates_b
    inlier_mask = bundle.geometry.inlier_mask

    rows = []
    for i in range(len(c_a)):
        is_inlier = bool(inlier_mask[i]) if i < len(inlier_mask) else False
        rows.append(
            {
                "point_idx": i,
                "x_image_a": round(float(c_a[i][0]), 3),
                "y_image_a": round(float(c_a[i][1]), 3),
                "x_image_b": round(float(c_b[i][0]), 3),
                "y_image_b": round(float(c_b[i][1]), 3),
                "is_inlier": is_inlier,
                "confidence": round(float(bundle.confidence[i]), 4) if bundle.confidence is not None and i < len(bundle.confidence) else None,
            }
        )

    return pd.DataFrame(rows)


def generate_html_report(result: PipelineResult) -> str:
    """Generate a clean, standalone scientific HTML report with embedded metrics and figures."""
    sel = result.selection
    sel_method = sel.selected_method if sel else "None"
    sel_score = sel.selected_score if sel else 0.0
    reason = sel.reason if sel else ""

    bundle = result.methods.get(sel_method)
    m = bundle.metrics if bundle else None
    g = bundle.geometry if bundle else None

    # Embed match visual
    match_img_b64 = ""
    if "selected" in result.figures:
        match_img_b64 = _img_to_b64(result.figures["selected"])

    # Embed overlay visual
    overlay_img_b64 = ""
    if "overlay" in result.figures:
        overlay_img_b64 = _img_to_b64(result.figures["overlay"])

    # Embed difference visual
    diff_img_b64 = ""
    if "difference" in result.figures:
        diff_img_b64 = _img_to_b64(result.figures["difference"])

    # Matrix string
    matrix_str = "None"
    if g and g.matrix is not None:
        matrix_str = np.array2string(g.matrix, precision=6, separator=", ", suppress_small=True)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Chandrayaan-2 Multi-Modal Correspondence Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; background: #0b0f19; color: #e2e8f0; margin: 0; padding: 24px; }}
  .container {{ max-width: 1000px; margin: 0 auto; background: #131b2e; padding: 32px; border-radius: 12px; box-shadow: 0 10px 30px rgba(0,0,0,0.5); }}
  h1 {{ color: #38bdf8; margin-top: 0; font-size: 26px; border-bottom: 2px solid #1e293b; padding-bottom: 12px; }}
  h2 {{ color: #94a3b8; font-size: 18px; margin-top: 28px; text-transform: uppercase; letter-spacing: 0.05em; }}
  .badge {{ display: inline-block; padding: 4px 12px; border-radius: 6px; font-weight: bold; background: #0284c7; color: white; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin: 20px 0; }}
  .card {{ background: #1e293b; padding: 16px; border-radius: 8px; text-align: center; }}
  .card .val {{ font-size: 22px; font-weight: bold; color: #38bdf8; }}
  .card .lbl {{ font-size: 12px; color: #94a3b8; margin-top: 4px; }}
  .img-container {{ margin: 20px 0; text-align: center; }}
  .img-container img {{ max-width: 100%; border-radius: 8px; border: 1px solid #334155; }}
  pre {{ background: #0f172a; padding: 16px; border-radius: 8px; overflow-x: auto; color: #a5f3fc; font-family: monospace; font-size: 13px; }}
  .note {{ background: #1e1b4b; border-left: 4px solid #818cf8; padding: 12px 16px; border-radius: 4px; margin: 16px 0; font-size: 14px; }}
</style>
</head>
<body>
<div class="container">
  <h1>🌑 Chandrayaan-2 Multi-Modal Correspondence Report</h1>
  <p><strong>SIH 2026 Problem Statement 26166</strong> · Multi-modal, Sun angle & scale invariant image correspondence (OHRC, TMC-2, IIRS)</p>
  
  <div class="note">
    <strong>Cross-Sensor Context:</strong> {result.cross_sensor_note}
  </div>

  <h2>Selected Algorithm & Performance</h2>
  <p>Winning Engine: <span class="badge">{sel_method}</span> (Quality Score: <strong>{sel_score:.4f}</strong>)</p>
  <p style="color: #cbd5e1; font-size: 14px;">{reason}</p>

  <div class="grid">
    <div class="card"><div class="val">{m.candidate_matches if m else 0}</div><div class="lbl">Candidates</div></div>
    <div class="card"><div class="val">{m.verified_inliers if m else 0}</div><div class="lbl">Verified Inliers</div></div>
    <div class="card"><div class="val">{f"{m.inlier_ratio*100:.1f}%" if m else "0%"}</div><div class="lbl">Inlier Ratio</div></div>
    <div class="card"><div class="val">{f"{m.rmse:.3f} px" if m and m.rmse==m.rmse else "N/A"}</div><div class="lbl">RMSE</div></div>
    <div class="card"><div class="val">{f"{m.spatial_coverage*100:.1f}%" if m else "0%"}</div><div class="lbl">Coverage</div></div>
    <div class="card"><div class="val">{f"{m.processing_time_sec:.2f} s" if m else "0.0s"}</div><div class="lbl">Runtime</div></div>
  </div>

  <h2>Geometric Transformation Matrix ({g.model.upper() if g else "NONE"})</h2>
  <pre>{matrix_str}</pre>

  <h2>Verified Matches</h2>
  <div class="img-container">
    <img src="data:image/png;base64,{match_img_b64}" alt="Verified Matches">
  </div>

  <h2>Registration Composite Overlay</h2>
  <div class="img-container">
    <img src="data:image/png;base64,{overlay_img_b64}" alt="Registration Overlay">
  </div>

  <h2>Absolute Difference Heatmap</h2>
  <div class="img-container">
    <img src="data:image/png;base64,{diff_img_b64}" alt="Difference Heatmap">
  </div>
</div>
</body>
</html>
"""
    return html


def _img_to_b64(img_rgb: np.ndarray) -> str:
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        return ""
    return base64.b64encode(buf).decode("utf-8")
