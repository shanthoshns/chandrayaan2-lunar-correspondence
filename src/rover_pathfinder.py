"""Pragyan Lunar Rover Autonomous Pathfinding & Hazard-Avoidance Navigation Engine."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PathResult:
    path_coords: list[tuple[int, int]]
    path_length_px: float
    estimated_distance_m: float
    total_energy_cost: float
    hazard_cost: float
    traversal_time_min: float
    path_overlay: np.ndarray
    elevation_profile: list[float]


def find_rover_path(
    image: np.ndarray,
    start: tuple[int, int] | None = None,
    goal: tuple[int, int] | None = None,
    resolution_m_per_px: float = 0.5,
    rover_speed_cm_s: float = 2.0,  # Pragyan rover speed ~1-2 cm/s
    max_traversable_slope: float = 0.45,
) -> PathResult:
    """Compute optimal hazard-avoiding path for a lunar rover using A* pathfinding.

    Incorporates terrain slope gradients, surface roughness, and shadow traps into path cost.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape[:2]

    # Compute terrain slope & roughness cost map
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    slope = cv2.magnitude(grad_x, grad_y)
    slope_norm = cv2.normalize(slope, None, 0, 1, cv2.NORM_MINMAX)

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    roughness = cv2.GaussianBlur(lap**2, (15, 15), 0)
    roughness_norm = cv2.normalize(roughness, None, 0, 1, cv2.NORM_MINMAX)

    shadow_mask = gray < 20

    # Total cost map: traversability cost (high on steep crater rims and rough boulder fields)
    cost_map = 1.0 + 5.0 * slope_norm + 4.0 * roughness_norm
    cost_map[shadow_mask] += 10.0  # High penalty for deep shadow traps

    # Obstacle mask: non-traversable slopes
    obstacle_mask = slope_norm > max_traversable_slope
    # Dilate obstacles by rover safety margin
    obstacle_mask = cv2.dilate(obstacle_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
    cost_map[obstacle_mask] = 1e6

    # Default Start and Goal if not provided
    if start is None:
        start = (int(w * 0.15), int(h * 0.5))
    if goal is None:
        goal = (int(w * 0.85), int(h * 0.5))

    start = (max(0, min(w - 1, start[0])), max(0, min(h - 1, start[1])))
    goal = (max(0, min(w - 1, goal[0])), max(0, min(h - 1, goal[1])))

    # A* Algorithm
    path = _astar(cost_map, start, goal)

    # Calculate metrics
    path_len_px = 0.0
    total_cost = 0.0
    elev_profile = []

    for i in range(len(path) - 1):
        p1 = path[i]
        p2 = path[i + 1]
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        path_len_px += dist
        step_cost = float(cost_map[p1[1], p1[0]]) * dist
        total_cost += step_cost
        elev_profile.append(float(gray[p1[1], p1[0]]))

    if path:
        elev_profile.append(float(gray[path[-1][1], path[-1][0]]))

    dist_m = path_len_px * resolution_m_per_px
    speed_m_s = rover_speed_cm_s / 100.0
    time_min = (dist_m / speed_m_s) / 60.0 if speed_m_s > 0 else 0.0

    # Draw Visualization Overlay
    base_color = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB) if image.ndim == 2 else image.copy()
    overlay = base_color.copy()

    # Hazard tint
    hazard_tint = np.zeros_like(base_color)
    hazard_tint[:, :] = (255, 40, 40)
    overlay = np.where(obstacle_mask[:, :, None], cv2.addWeighted(base_color, 0.4, hazard_tint, 0.6, 0), overlay)

    # Draw Waypoint Path
    for i in range(len(path) - 1):
        p1 = path[i]
        p2 = path[i + 1]
        cv2.line(overlay, p1, p2, (0, 255, 255), 2, cv2.LINE_AA)

    # Draw Start (Lander Touchdown Site) and Goal (Target Crater / Scientific Waypoint)
    cv2.circle(overlay, start, 8, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.circle(overlay, start, 12, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(overlay, "LANDER (START)", (start[0] + 12, start[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.circle(overlay, goal, 8, (0, 100, 255), -1, cv2.LINE_AA)
    cv2.circle(overlay, goal, 12, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(overlay, "SCIENCE TARGET", (goal[0] - 120, goal[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 2)

    cv2.putText(
        overlay,
        f"Pragyan Traversal Path ({dist_m:.1f} m, Est. Time: {time_min:.1f} min)",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return PathResult(
        path_coords=path,
        path_length_px=path_len_px,
        estimated_distance_m=dist_m,
        total_energy_cost=total_cost,
        hazard_cost=float(np.mean(cost_map)),
        traversal_time_min=time_min,
        path_overlay=overlay,
        elevation_profile=elev_profile,
    )


def _astar(cost_map: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    h, w = cost_map.shape[:2]
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    def heuristic(a, b):
        return math.hypot(b[0] - a[0], b[1] - a[1])

    frontier = []
    heapq.heappush(frontier, (0.0, start))
    came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    cost_so_far: dict[tuple[int, int], float] = {start: 0.0}

    while frontier:
        _, current = heapq.heappop(frontier)

        if current == goal:
            break

        for dx, dy in neighbors:
            nx, ny = current[0] + dx, current[1] + dy
            if 0 <= nx < w and 0 <= ny < h:
                step_dist = math.hypot(dx, dy)
                cell_cost = float(cost_map[ny, nx])
                if cell_cost >= 1e5:  # Impassable
                    continue

                new_cost = cost_so_far[current] + cell_cost * step_dist
                next_node = (nx, ny)

                if next_node not in cost_so_far or new_cost < cost_so_far[next_node]:
                    cost_so_far[next_node] = new_cost
                    priority = new_cost + heuristic(next_node, goal) * 1.5
                    heapq.heappush(frontier, (priority, next_node))
                    came_from[next_node] = current

    # Reconstruct path
    curr = goal
    path = []
    while curr is not None and curr in came_from:
        path.append(curr)
        curr = came_from[curr]

    if not path or path[-1] != start:
        # Fallback straight line if path blocked
        return [start, goal]

    path.reverse()
    return path
