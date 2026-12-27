"""Extract overlapping tiles from a large OHRC IMG without modifying the original."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.image_loader import parse_pds4_label


def extract_overlapping_tiles(
    img_path: Path,
    xml_path: Path,
    out_dir: Path,
    y0: int = 40000,
    x0: int = 3000,
    tile: int = 1400,
    overlap: int = 900,
) -> tuple[Path, Path]:
    label = parse_pds4_label(xml_path)
    lines, samples = int(label["lines"]), int(label["samples"])
    mm = np.memmap(img_path, dtype=np.uint8, mode="r", shape=(lines, samples))
    y0 = min(max(0, y0), lines - tile - 50)
    x0 = min(max(0, x0), samples - tile - 50)
    a = np.array(mm[y0 : y0 + tile, x0 : x0 + tile])
    shift = tile - overlap
    b = np.array(mm[y0 : y0 + tile, x0 + shift : x0 + shift + tile])
    out_dir.mkdir(parents=True, exist_ok=True)
    pa = out_dir / "ohrc_tile_A.png"
    pb = out_dir / "ohrc_tile_B.png"
    cv2.imwrite(str(pa), a)
    cv2.imwrite(str(pb), b)
    np.save(out_dir / "ohrc_tile_A.npy", a)
    np.save(out_dir / "ohrc_tile_B.npy", b)
    return pa, pb
