"""Transparent multi-method selection & unified quality evaluation.

Algorithms (SIFT, LoFTR, ORB, AKAZE, MultiScale, etc.) are scored dynamically on the active image pair.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .geometric_verification import GeometricResult
from .metrics import CorrespondenceMetrics


@dataclass
class SelectionResult:
    selected_method: str
    selected_score: float
    reason: str
    comparison_table: pd.DataFrame
    scores: dict[str, float] = field(default_factory=dict)
    score_components: dict[str, dict[str, float]] = field(default_factory=dict)


def select_method(
    metrics: dict[str, CorrespondenceMetrics],
    geometries: dict[str, GeometricResult],
) -> SelectionResult:
    rows = []
    scores: dict[str, float] = {}
    parts: dict[str, dict[str, float]] = {}

    for name, metric in metrics.items():
        geom = geometries.get(name)
        if geom is None:
            continue
        component = _score_components(metric, geom)
        score = 0.0 if not metric.valid else _combine(component)
        scores[name] = score
        parts[name] = component
        rows.append(
            {
                "method": name,
                "candidate_matches": metric.candidate_matches,
                "verified_inliers": metric.verified_inliers,
                "inlier_ratio": metric.inlier_ratio,
                "rmse_px": metric.rmse,
                "spatial_coverage": metric.spatial_coverage,
                "mean_confidence": metric.mean_confidence,
                "processing_time_sec": metric.processing_time_sec,
                "valid": metric.valid,
                "quality_score": score,
            }
        )

    table = pd.DataFrame(rows)
    valid_names = [n for n, m in metrics.items() if m.valid]
    if not valid_names:
        reason = "None of the active methods produced a valid geometric model with sufficient inliers."
        fallback = max(scores, key=scores.get) if scores else "None"
        return SelectionResult(
            selected_method=fallback,
            selected_score=float(scores.get(fallback, 0.0)),
            reason=reason,
            comparison_table=table,
            scores=scores,
            score_components=parts,
        )

    selected = max(valid_names, key=lambda n: scores[n])
    reason = _explain(selected, valid_names, metrics, parts, scores)
    return SelectionResult(
        selected_method=selected,
        selected_score=float(scores[selected]),
        reason=reason,
        comparison_table=table,
        scores=scores,
        score_components=parts,
    )


def _score_components(metric: CorrespondenceMetrics, geom: GeometricResult) -> dict[str, float]:
    inlier_count = _sat_log(metric.verified_inliers, midpoint=40.0, cap=300.0)
    inlier_ratio = float(np.clip(metric.inlier_ratio, 0.0, 1.0))
    rmse = metric.rmse if np.isfinite(metric.rmse) else 99.0
    rmse_score = float(1.0 / (1.0 + rmse / 3.0))
    coverage = float(np.clip(metric.spatial_coverage, 0.0, 1.0))
    if metric.mean_confidence is None:
        confidence = 0.60 if geom.valid else 0.0
    else:
        confidence = float(np.clip(metric.mean_confidence, 0.0, 1.0))
    return {
        "inliers": inlier_count,
        "ratio": inlier_ratio,
        "rmse": rmse_score,
        "coverage": coverage,
        "confidence": confidence,
    }


def _combine(c: dict[str, float]) -> float:
    return (
        0.25 * c["inliers"]
        + 0.25 * c["ratio"]
        + 0.20 * c["rmse"]
        + 0.20 * c["coverage"]
        + 0.10 * c["confidence"]
    )


def _sat_log(value: int, midpoint: float, cap: float) -> float:
    x = min(max(float(value), 0.0), cap)
    return float(np.log1p(x) / np.log1p(midpoint * 4.0))


def _explain(
    selected: str,
    names: list[str],
    metrics: dict[str, CorrespondenceMetrics],
    parts: dict[str, dict[str, float]],
    scores: dict[str, float],
) -> str:
    bullets = [f"Selected method: **{selected}** (Quality Score: **{scores[selected]:.3f}**)."]
    others = [n for n in names if n != selected]
    if not others:
        m = metrics[selected]
        bullets.append(f"- {m.verified_inliers} verified inliers, inlier ratio {m.inlier_ratio:.1%}, RMSE {m.rmse:.3f} px")
        return "\n".join(bullets)

    # Sort runner-ups by quality score
    runner_ups = sorted(others, key=lambda n: scores.get(n, 0.0), reverse=True)
    runner_up = runner_ups[0]

    labels = {
        "ratio": "higher inlier ratio",
        "rmse": "lower reprojection error (higher geometric accuracy)",
        "coverage": "superior spatial inlier coverage",
        "inliers": "higher number of verified inliers",
        "confidence": "higher match confidence",
    }
    for key, phrase in labels.items():
        if parts[selected][key] > parts[runner_up][key] + 0.02:
            bullets.append(f"- {phrase} compared to runner-up ({runner_up})")

    if len(bullets) == 1:
        bullets.append(f"- Overall quality score higher than runner-up {runner_up} ({scores[selected]:.3f} vs {scores[runner_up]:.3f})")

    bullets.append(f"Evaluated across all {len(names)} methods on this specific image pair.")
    return "\n".join(bullets)
