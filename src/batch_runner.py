"""Batch Processing Engine for High-Throughput Chandrayaan-2 Tile Registration."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import cv2
import pandas as pd

from .pipeline import PipelineConfig, PipelineResult, run_pipeline


@dataclass
class BatchPair:
    pair_id: str
    source_a: str | Path
    source_b: str | Path
    sensor_a: str = "Unknown"
    sensor_b: str = "Unknown"


def run_batch_pipeline(
    pairs: Sequence[BatchPair],
    output_dir: str | Path,
    config: PipelineConfig | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Execute correspondence and registration across multiple image pairs in batch mode.

    Saves registered image products and produces a comprehensive summary CSV and JSON report.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    reg_dir = out_path / "registered_rasters"
    reg_dir.mkdir(exist_ok=True)

    summary_rows = []
    total = len(pairs)
    cfg = config or PipelineConfig()

    for idx, pair in enumerate(pairs):
        if progress_cb:
            progress_cb(f"Processing Pair {idx+1}/{total}: {pair.pair_id}", (idx + 1) / total)

        start_time = time.perf_counter()
        cfg.sensor_a = pair.sensor_a
        cfg.sensor_b = pair.sensor_b

        try:
            result = run_pipeline(
                source_a=pair.source_a,
                source_b=pair.source_b,
                filename_a=f"{pair.pair_id}_A",
                filename_b=f"{pair.pair_id}_B",
                config=cfg,
            )
            elapsed = time.perf_counter() - start_time

            sel_method = result.selection.selected_method if result.selection else "None"
            sel_score = result.selection.selected_score if result.selection else 0.0

            chosen_bundle = result.methods.get(sel_method)
            inliers = chosen_bundle.geometry.n_inliers if chosen_bundle else 0
            inlier_ratio = chosen_bundle.metrics.inlier_ratio if chosen_bundle else 0.0
            rmse = chosen_bundle.geometry.rmse if chosen_bundle else float("nan")
            valid = chosen_bundle.geometry.valid if chosen_bundle else False

            # Save registered composite image if available
            reg_file = ""
            if result.registration is not None:
                reg_file_path = reg_dir / f"{pair.pair_id}_registered_overlay.png"
                cv2.imwrite(str(reg_file_path), cv2.cvtColor(result.registration.overlay, cv2.COLOR_RGB2BGR))
                reg_file = str(reg_file_path.name)

            summary_rows.append(
                {
                    "pair_id": str(pair.pair_id),
                    "sensor_a": str(pair.sensor_a),
                    "sensor_b": str(pair.sensor_b),
                    "selected_method": str(sel_method),
                    "quality_score": round(float(sel_score), 4),
                    "verified_inliers": int(inliers),
                    "inlier_ratio_pct": round(float(inlier_ratio) * 100.0, 2),
                    "rmse_px": round(float(rmse), 4) if np.isfinite(rmse) else None,
                    "valid": bool(valid),
                    "elapsed_sec": round(float(elapsed), 2),
                    "output_raster": str(reg_file),
                }
            )

        except Exception as exc:
            summary_rows.append(
                {
                    "pair_id": pair.pair_id,
                    "sensor_a": pair.sensor_a,
                    "sensor_b": pair.sensor_b,
                    "selected_method": "ERROR",
                    "quality_score": 0.0,
                    "verified_inliers": 0,
                    "inlier_ratio_pct": 0.0,
                    "rmse_px": None,
                    "valid": False,
                    "elapsed_sec": 0.0,
                    "output_raster": f"FAILED: {exc}",
                }
            )

    df_summary = pd.DataFrame(summary_rows)
    csv_path = out_path / "batch_correspondence_summary.csv"
    df_summary.to_csv(csv_path, index=False)

    json_path = out_path / "batch_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)

    return df_summary, csv_path
