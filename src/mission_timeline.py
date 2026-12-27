"""Chandrayaan-2 Mission Timeline & Orbit Visualization."""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

MISSION_EVENTS = [
    {"date": "2019-07-22", "event": "GSLV Mk III-M1 Launch", "desc": "Chandrayaan-2 launches from Satish Dhawan Space Centre, SDSC SHAR.", "phase": "launch"},
    {"date": "2019-07-24", "event": "1st Earth-Bound Maneuver", "desc": "Orbit raised to 230 × 45,163 km.", "phase": "earth"},
    {"date": "2019-07-29", "event": "2nd Earth-Bound Maneuver", "desc": "Orbit raised to 251 × 54,829 km.", "phase": "earth"},
    {"date": "2019-08-02", "event": "3rd-4th Orbit Raising", "desc": "Apogee progressively raised toward lunar transfer.", "phase": "earth"},
    {"date": "2019-08-06", "event": "5th Orbit Raising", "desc": "Apogee reaches 142,975 km.", "phase": "earth"},
    {"date": "2019-08-14", "event": "Trans-Lunar Injection (TLI)", "desc": "Spacecraft enters lunar transfer trajectory.", "phase": "transfer"},
    {"date": "2019-08-20", "event": "Lunar Orbit Insertion (LOI)", "desc": "Captured in 114 × 18,072 km lunar orbit.", "phase": "lunar"},
    {"date": "2019-08-21", "event": "2nd Lunar Orbit Maneuver", "desc": "Orbit lowered to 4,375 × 118 km.", "phase": "lunar"},
    {"date": "2019-09-01", "event": "Vikram Lander Separation", "desc": "Vikram separates from Orbiter at 119 × 127 km orbit.", "phase": "descent"},
    {"date": "2019-09-02", "event": "Vikram De-Boost #1", "desc": "Lander orbit lowered to 35 × 101 km.", "phase": "descent"},
    {"date": "2019-09-07", "event": "Vikram Powered Descent", "desc": "15-minute powered descent begins. Communication lost at 2.1 km altitude.", "phase": "descent"},
    {"date": "2019-09-07", "event": "Orbiter Continues Mission", "desc": "Orbiter begins 7+ year science mission in 100 × 100 km polar orbit.", "phase": "science"},
    {"date": "2020-06-01", "event": "OHRC Imaging Campaign", "desc": "High-resolution imaging of landing site candidates and south polar region.", "phase": "science"},
    {"date": "2021-01-01", "event": "TMC-2 & IIRS Operations", "desc": "Continuous terrain mapping and hyperspectral mineralogical surveys.", "phase": "science"},
]


def generate_mission_timeline() -> np.ndarray:
    """Generate a vertical mission timeline infographic."""
    fig, ax = plt.subplots(figsize=(10, 14), dpi=130, facecolor="#070b14")
    ax.set_facecolor("#070b14")

    phase_colors = {
        "launch": "#f59e0b",
        "earth": "#3b82f6",
        "transfer": "#8b5cf6",
        "lunar": "#06b6d4",
        "descent": "#ef4444",
        "science": "#10b981",
    }

    n = len(MISSION_EVENTS)
    y_positions = np.linspace(0.95, 0.05, n)

    # Central timeline spine
    ax.plot([0.5, 0.5], [0.02, 0.98], color="#1e293b", linewidth=3, zorder=1)

    for i, (event, y) in enumerate(zip(MISSION_EVENTS, y_positions)):
        color = phase_colors.get(event["phase"], "#94a3b8")
        side = -1 if i % 2 == 0 else 1
        x_text = 0.5 + side * 0.18

        # Node on spine
        ax.plot(0.5, y, "o", color=color, markersize=12, markeredgecolor="white", markeredgewidth=1.5, zorder=3)

        # Connector line
        ax.plot([0.5, x_text - side * 0.01], [y, y], color=color, linewidth=1.5, alpha=0.6, zorder=2)

        # Event card
        ha = "left" if side > 0 else "right"
        ax.text(
            x_text, y + 0.008,
            event["date"],
            fontsize=7, color="#64748b", ha=ha, va="bottom", fontweight="bold",
            transform=ax.transAxes,
        )
        ax.text(
            x_text, y - 0.005,
            event["event"],
            fontsize=8.5, color=color, ha=ha, va="top", fontweight="bold",
            transform=ax.transAxes,
        )
        ax.text(
            x_text, y - 0.018,
            event["desc"][:65],
            fontsize=6.5, color="#94a3b8", ha=ha, va="top",
            transform=ax.transAxes,
        )

    # Title
    ax.text(
        0.5, 0.99,
        "CHANDRAYAAN-2 MISSION TIMELINE",
        fontsize=16, color="#38bdf8", ha="center", va="top",
        fontweight="bold", transform=ax.transAxes,
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def generate_orbit_diagram() -> np.ndarray:
    """Generate a schematic showing Earth orbit raising → TLI → Lunar orbit → Descent."""
    fig, ax = plt.subplots(figsize=(10, 8), dpi=130, facecolor="#070b14")
    ax.set_facecolor("#070b14")
    ax.set_aspect("equal")

    # Earth
    earth = plt.Circle((0.25, 0.5), 0.06, color="#3b82f6", zorder=5)
    ax.add_patch(earth)
    ax.text(0.25, 0.5, "E", fontsize=18, ha="center", va="center", zorder=6, color="white", fontweight="bold")
    ax.text(0.25, 0.41, "Earth", fontsize=9, color="#3b82f6", ha="center", va="top", fontweight="bold")

    # Earth orbits (progressively larger ellipses)
    for i, (a, b, alpha) in enumerate([
        (0.08, 0.06, 0.5),
        (0.11, 0.08, 0.4),
        (0.15, 0.10, 0.3),
        (0.19, 0.13, 0.25),
        (0.23, 0.17, 0.2),
    ]):
        ellipse = plt.matplotlib.patches.Ellipse(
            (0.25, 0.5), a*2, b*2,
            angle=-15, fill=False, edgecolor="#f59e0b", linewidth=1.2, alpha=alpha, linestyle="--",
        )
        ax.add_patch(ellipse)

    # Transfer trajectory (curved arrow)
    transfer_x = np.linspace(0.42, 0.65, 50)
    transfer_y = 0.5 + 0.15 * np.sin(np.linspace(0, np.pi, 50))
    ax.plot(transfer_x, transfer_y, color="#8b5cf6", linewidth=2, alpha=0.7)
    ax.annotate("", xy=(0.65, 0.5), xytext=(0.63, 0.55),
                arrowprops=dict(arrowstyle="->", color="#8b5cf6", lw=2))
    ax.text(0.53, 0.69, "Trans-Lunar\nInjection (TLI)", fontsize=8, color="#8b5cf6",
            ha="center", va="center", fontweight="bold")

    # Moon
    moon = plt.Circle((0.75, 0.5), 0.045, color="#374151", zorder=5)
    ax.add_patch(moon)
    ax.text(0.75, 0.5, "M", fontsize=16, ha="center", va="center", zorder=6, color="white", fontweight="bold")
    ax.text(0.75, 0.435, "Moon", fontsize=9, color="#94a3b8", ha="center", va="top", fontweight="bold")

    # Lunar orbits
    for i, (a, b, alpha) in enumerate([
        (0.10, 0.08, 0.3),
        (0.075, 0.06, 0.4),
        (0.055, 0.05, 0.6),
    ]):
        ellipse = plt.matplotlib.patches.Ellipse(
            (0.75, 0.5), a*2, b*2,
            angle=10, fill=False, edgecolor="#06b6d4", linewidth=1.2, alpha=alpha, linestyle="--",
        )
        ax.add_patch(ellipse)

    # Descent arrow
    ax.annotate("", xy=(0.75, 0.455), xytext=(0.72, 0.42),
                arrowprops=dict(arrowstyle="->", color="#ef4444", lw=2.5))
    ax.text(0.70, 0.38, "Vikram\nDescent", fontsize=8, color="#ef4444",
            ha="center", va="center", fontweight="bold")

    # Orbiter in 100km polar orbit
    orbit_100 = plt.matplotlib.patches.Ellipse(
        (0.75, 0.5), 0.11, 0.11,
        fill=False, edgecolor="#10b981", linewidth=1.8, alpha=0.8,
    )
    ax.add_patch(orbit_100)
    ax.text(0.82, 0.57, "100 km Polar\nScience Orbit", fontsize=7, color="#10b981",
            ha="left", va="center", fontweight="bold")

    # Title
    ax.text(0.5, 0.95, "CHANDRAYAAN-2 ORBITAL TRAJECTORY", fontsize=14, color="#38bdf8",
            ha="center", va="center", fontweight="bold", transform=ax.transAxes)

    # Legend
    legend_items = [
        ("#f59e0b", "Earth Orbit Raising"),
        ("#8b5cf6", "Trans-Lunar Injection"),
        ("#06b6d4", "Lunar Orbit Lowering"),
        ("#ef4444", "Vikram Lander Descent"),
        ("#10b981", "Orbiter Science Orbit"),
    ]
    for i, (c, label) in enumerate(legend_items):
        ax.plot(0.05, 0.15 - i * 0.04, "o", color=c, markersize=8, transform=ax.transAxes)
        ax.text(0.07, 0.15 - i * 0.04, label, fontsize=8, color=c, va="center", transform=ax.transAxes)

    ax.set_xlim(0, 1)
    ax.set_ylim(0.2, 0.85)
    ax.axis("off")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
