"""Load ordinary photographs and Chandrayaan-2 scientific rasters."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

RASTER_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".img",
    ".jp2",
    ".bmp",
    ".gif",
    ".npy",
}
LABEL_EXTENSIONS = {".xml", ".lbl", ".pds"}
DATA_DIR_NAMES = {"data", "Data", "DATA"}
MAX_LOAD_SIDE = 4096


class ImageLoadError(RuntimeError):
    """Raised when an image cannot be loaded or interpreted."""


@dataclass
class LoadedImage:
    array: np.ndarray
    valid_mask: np.ndarray
    path: str
    metadata: dict[str, Any] = field(default_factory=dict)
    display: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.array.shape


def load_image(
    source: str | Path | bytes | np.ndarray,
    filename: str | None = None,
    max_side: int = MAX_LOAD_SIDE,
) -> LoadedImage:
    """Load PNG/JPG/TIFF/GeoTIFF/IMG/PDS4 products or in-memory uploads."""
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            gray = arr.astype(np.uint8) if arr.dtype != np.uint8 else arr
            disp = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        else:
            disp = arr[:, :, :3].astype(np.uint8)
        return LoadedImage(
            array=arr,
            valid_mask=np.ones(arr.shape[:2], dtype=bool),
            path=filename or "in_memory_array",
            metadata={"shape": arr.shape, "dtype": str(arr.dtype)},
            display=disp,
        )

    if isinstance(source, (bytes, bytearray)):
        return _load_bytes(bytes(source), filename or "upload.bin", max_side)

    path = Path(source)
    if not path.exists():
        raise ImageLoadError(f"Missing file: {path}")

    if path.is_dir():
        raster = _discover_scientific_raster(path)
        return _load_path(raster, max_side, product_root=path)

    if path.suffix.lower() in LABEL_EXTENSIONS:
        raster = _raster_from_label(path)
        return _load_path(raster, max_side, product_root=path.parent, label_path=path)

    return _load_path(path, max_side)


def _load_bytes(data: bytes, filename: str, max_side: int) -> LoadedImage:
    suffix = Path(filename).suffix.lower()
    tmp_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / f"_upload_{abs(hash(filename + str(len(data))))}{suffix or '.bin'}"
    tmp.write_bytes(data)
    try:
        if suffix in LABEL_EXTENSIONS:
            raise ImageLoadError(
                "XML/PDS labels need the scientific raster beside them. "
                "Upload the file from the product data/ folder, or a PNG/JPG/TIFF."
            )
        return _load_path(tmp, max_side)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _discover_scientific_raster(root: Path) -> Path:
    for name in DATA_DIR_NAMES:
        data_dir = root / name
        if data_dir.is_dir():
            candidates = _raster_candidates(data_dir)
            if candidates:
                return _prefer_scientific(candidates)
    candidates = _raster_candidates(root)
    if not candidates:
        raise ImageLoadError(
            f"No scientific raster found under {root}. Expected GeoTIFF/IMG/TIFF in data/."
        )
    return _prefer_scientific(candidates)


def _raster_candidates(folder: Path) -> list[Path]:
    files: list[Path] = []
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in RASTER_EXTENSIONS:
            if "browse" in path.parts:
                continue
            files.append(path)
    return files


def _prefer_scientific(candidates: list[Path]) -> Path:
    ranked = sorted(
        candidates,
        key=lambda p: (
            0 if p.suffix.lower() in {".img", ".tif", ".tiff"} else 1,
            0 if "browse" not in p.name.lower() else 1,
            -p.stat().st_size,
        ),
    )
    return ranked[0]


def _raster_from_label(label_path: Path) -> Path:
    try:
        tree = ET.parse(label_path)
        root = tree.getroot()
    except ET.ParseError as exc:
        raise ImageLoadError(f"Could not parse label {label_path}: {exc}") from exc

    names: list[str] = []
    for tag in ("File_Name", "file_name", "file_name"):
        for node in root.iter():
            local = node.tag.split("}")[-1]
            if local in {"File_Name", "file_name"} and node.text:
                names.append(node.text.strip())

    search_roots = [label_path.parent, label_path.parent / "data"]
    product_root = label_path.parent
    for _ in range(4):
        if product_root.name.lower() in {"data", "browse", "geometry", "miscellaneous", "calibrated"}:
            product_root = product_root.parent
    search_roots.append(product_root)
    search_roots.append(product_root / "data")

    for name in names:
        candidate = Path(name)
        if candidate.is_file():
            return candidate
        for root in search_roots:
            direct = root / name
            if direct.is_file():
                return direct
            nested = list(root.rglob(Path(name).name)) if root.is_dir() else []
            if nested:
                return nested[0]

    for root in search_roots:
        if root.is_dir():
            rasters = _raster_candidates(root)
            if rasters:
                return _prefer_scientific(rasters)

    raise ImageLoadError(
        f"Label {label_path.name} did not point to a readable scientific raster in data/."
    )


def _load_path(
    path: Path,
    max_side: int,
    product_root: Path | None = None,
    label_path: Path | None = None,
) -> LoadedImage:
    metadata: dict[str, Any] = {
        "source_path": str(path),
        "filename": path.name,
        "product_root": str(product_root) if product_root else None,
        "label_path": str(label_path) if label_path else None,
    }
    array = None
    nodata = None
    label = label_path or _nearby_label(path)

    huge = False
    try:
        huge = path.stat().st_size > 80_000_000
    except OSError:
        huge = False

    if path.suffix.lower() == ".img" or label is not None:
        array, extra, nodata = _try_pds_raw(path, label, max_side)
        metadata.update(extra)

    if array is None and not huge:
        array, extra, nodata_r = _try_rasterio(path, max_side)
        metadata.update(extra)
        if nodata is None:
            nodata = nodata_r

    if array is None and not huge:
        array, extra = _try_cv2_or_tifffile(path, max_side)
        metadata.update(extra)

    if array is None and huge:
        array, extra, nodata_r = _try_rasterio(path, max_side)
        metadata.update(extra)
        if nodata is None:
            nodata = nodata_r

    if array is None:
        raise ImageLoadError(
            f"Unsupported or corrupted image: {path.name}. "
            "Use PNG/JPG/TIFF/GeoTIFF/IMG, or a Chandrayaan-2 data/ raster."
        )

    array = np.ascontiguousarray(array)
    if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))

    valid_mask = _build_valid_mask(array, nodata)
    display = _to_display_uint8(array, valid_mask)
    metadata["dtype"] = str(array.dtype)
    metadata["shape"] = tuple(int(x) for x in array.shape)
    metadata["nodata"] = nodata
    metadata["valid_fraction"] = float(valid_mask.mean()) if valid_mask.size else 0.0
    return LoadedImage(array=array, valid_mask=valid_mask, path=str(path), metadata=metadata, display=display)


def _try_rasterio(path: Path, max_side: int) -> tuple[np.ndarray | None, dict[str, Any], Any]:
    extra: dict[str, Any] = {}
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".gif"}:
        extra["rasterio_skipped"] = "photo format"
        return None, extra, None
    try:
        import rasterio
        from rasterio.enums import Resampling
    except ImportError:
        return None, extra, None

    try:
        with rasterio.open(path) as src:
            extra["driver"] = src.driver
            extra["crs"] = str(src.crs) if src.crs else None
            extra["transform"] = str(src.transform)
            extra["width"] = src.width
            extra["height"] = src.height
            extra["count"] = src.count
            extra["original_dtype"] = str(src.dtypes[0]) if src.dtypes else None
            nodata = src.nodata
            extra["nodata"] = nodata
            h, w = src.height, src.width
            scale = max(h, w) / float(max_side) if max(h, w) > max_side else 1.0
            out_h, out_w = int(round(h / scale)), int(round(w / scale))
            extra["load_scale"] = scale
            extra["loaded_size"] = (out_h, out_w)
            indexes = 1 if src.count >= 1 else None
            if src.count >= 3:
                data = src.read(
                    [1, 2, 3],
                    out_shape=(3, out_h, out_w),
                    resampling=Resampling.bilinear,
                )
                array = np.transpose(data, (1, 2, 0))
            else:
                data = src.read(
                    indexes,
                    out_shape=(out_h, out_w),
                    resampling=Resampling.bilinear,
                )
                array = np.squeeze(data)
            return array, extra, nodata
    except Exception as exc:
        extra["rasterio_error"] = str(exc)
        return None, extra, None


def _try_cv2_or_tifffile(path: Path, max_side: int) -> tuple[np.ndarray | None, dict[str, Any]]:
    extra: dict[str, Any] = {}
    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if array is None:
        try:
            import tifffile

            array = tifffile.imread(str(path))
            extra["loader"] = "tifffile"
        except Exception as exc:
            extra["tifffile_error"] = str(exc)
            return None, extra
    else:
        extra["loader"] = "opencv"
        if array.ndim == 3:
            array = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)

    extra["original_shape"] = tuple(int(x) for x in array.shape)
    extra["original_dtype"] = str(array.dtype)
    array = _maybe_resize(array, max_side)
    extra["loaded_size"] = tuple(int(x) for x in array.shape[:2])
    return array, extra


def _nearby_label(path: Path) -> Path | None:
    same = path.with_suffix(".xml")
    if same.is_file():
        return same
    xmls = sorted(path.parent.glob("*.xml"))
    if xmls:
        return xmls[0]
    if path.parent.name.lower() not in {"data", "calibrated"}:
        return None
    parent_xml = sorted(path.parent.parent.glob("*.xml"))
    return parent_xml[0] if parent_xml else None


def _try_pds_raw(
    path: Path,
    label_path: Path | None,
    max_side: int,
) -> tuple[np.ndarray | None, dict[str, Any], Any]:
    extra: dict[str, Any] = {"loader": "pds_raw"}
    if label_path is None or not label_path.exists():
        return None, extra, None
    try:
        text = label_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None, extra, None

    dims = _parse_axes(text)
    dtype = _parse_dtype(text)
    nodata = _parse_nodata(text)
    extra["pds_axes"] = dims
    extra["pds_dtype"] = str(dtype) if dtype else None
    if not dims or dtype is None:
        return None, extra, nodata

    lines, samples = dims
    expected = lines * samples * np.dtype(dtype).itemsize
    try:
        actual = path.stat().st_size
    except OSError as exc:
        extra["pds_error"] = str(exc)
        return None, extra, nodata
    extra["file_bytes"] = actual
    extra["expected_bytes"] = expected
    extra["original_shape"] = (lines, samples)
    if actual < expected * 0.95:
        extra["pds_error"] = (
            f"IMG file too small for label dimensions {lines}x{samples} ({dtype}). "
            f"File has {actual} bytes, expected {expected}."
        )
        return None, extra, nodata

    extra["loader"] = "pds_memmap"
    try:
        mm = np.memmap(path, dtype=dtype, mode="r", shape=(lines, samples))
        array = _downsample_memmap(mm, max_side)
        extra["loaded_size"] = tuple(int(x) for x in array.shape[:2])
        extra["load_scale"] = max(lines, samples) / float(max(array.shape[:2]))
        return np.ascontiguousarray(array), extra, nodata
    except Exception as exc:
        extra["pds_error"] = f"Could not memory-map scientific raster: {exc}"
        return None, extra, nodata


def _parse_axes(text: str) -> tuple[int, int] | None:
    import re

    lines = samples = None
    for match in re.finditer(
        r"<axis_name>\s*(Line|Sample)\s*</axis_name>.*?<elements>\s*(\d+)\s*</elements>",
        text,
        flags=re.I | re.S,
    ):
        name, value = match.group(1).lower(), int(match.group(2))
        if name == "line":
            lines = value
        else:
            samples = value
    if lines and samples:
        return lines, samples
    return None


def _parse_dtype(text: str) -> np.dtype | None:
    import re

    match = re.search(r"<data_type>\s*([^<\s]+)\s*</data_type>", text, flags=re.I)
    if not match:
        return None
    token = match.group(1).strip().lower()
    mapping = {
        "unsignedbyte": np.uint8,
        "signedbyte": np.int8,
        "unsignedmsb2": np.dtype(">u2"),
        "unsignedlsb2": np.dtype("<u2"),
        "signedmsb2": np.dtype(">i2"),
        "signedlsb2": np.dtype("<i2"),
        "ieee754msbsingle": np.dtype(">f4"),
        "ieee754lsbsingle": np.dtype("<f4"),
        "ieee754msbinfinite": np.dtype(">f8"),
        "ieee754lsbinfinite": np.dtype("<f8"),
        "unsignedmsb4": np.dtype(">u4"),
        "unsignedlsb4": np.dtype("<u4"),
    }
    return mapping.get(token)


def _parse_nodata(text: str) -> float | None:
    import re

    match = re.search(
        r"<(missing_constant|special_constants|null_value)>\s*([-\d.eE]+)\s*</",
        text,
        flags=re.I,
    )
    if match:
        try:
            return float(match.group(2))
        except ValueError:
            return None
    return None


def _downsample_memmap(mm: np.ndarray, max_side: int) -> np.ndarray:
    """Downsample a PDS raster without loading the full strip.

    Very tall/wide Chandrayaan swaths are scaled using the *short* side so the
    12k-sample OHRC width is not crushed to a few dozen pixels. A center window
    is then taken along the long axis.
    """
    h, w = mm.shape[:2]
    short, long = min(h, w), max(h, w)
    if long / max(short, 1) > 3:
        target_short = min(short, max_side)
        scale = short / float(target_short)
        out_h = max(1, int(round(h / scale)))
        out_w = max(1, int(round(w / scale)))
        max_long = max_side * 3
        ys = np.linspace(0, h - 1, out_h).astype(np.int64)
        xs = np.linspace(0, w - 1, out_w).astype(np.int64)
        if h >= w and len(ys) > max_long:
            start = (len(ys) - max_long) // 2
            ys = ys[start : start + max_long]
        elif w > h and len(xs) > max_long:
            start = (len(xs) - max_long) // 2
            xs = xs[start : start + max_long]
        return np.ascontiguousarray(mm[ys][:, xs])
    if max(h, w) <= max_side:
        return np.array(mm)
    scale = max(h, w) / float(max_side)
    out_h = max(1, int(round(h / scale)))
    out_w = max(1, int(round(w / scale)))
    ys = np.linspace(0, h - 1, out_h).astype(np.int64)
    xs = np.linspace(0, w - 1, out_w).astype(np.int64)
    return np.ascontiguousarray(mm[ys][:, xs])


def _maybe_resize(array: np.ndarray, max_side: int) -> np.ndarray:
    h, w = array.shape[:2]
    if max(h, w) <= max_side:
        return array
    scale = max_side / float(max(h, w))
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(array, (new_w, new_h), interpolation=interpolation)


def _build_valid_mask(array: np.ndarray, nodata: Any) -> np.ndarray:
    if array.ndim == 3:
        finite = np.isfinite(array).all(axis=2)
        work = array.mean(axis=2)
    else:
        work = array
        finite = np.isfinite(work.astype(np.float64, copy=False))
    mask = finite
    if nodata is not None and work.size:
        try:
            mask = np.logical_and(mask, work != float(nodata))
        except (TypeError, ValueError):
            mask = np.logical_and(mask, work != nodata)
    return mask.astype(bool)


def _to_display_uint8(array: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    if array.ndim == 3:
        channels = []
        for c in range(min(array.shape[2], 3)):
            channels.append(_stretch_band(array[:, :, c], valid_mask))
        while len(channels) < 3:
            channels.append(channels[0])
        return np.stack(channels[:3], axis=2)
    gray = _stretch_band(array, valid_mask)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _stretch_band(band: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    values = band[valid_mask] if valid_mask.any() else band.reshape(-1)
    values = values[np.isfinite(values.astype(np.float64))]
    if values.size == 0:
        return np.zeros(band.shape[:2], dtype=np.uint8)
    lo, hi = np.percentile(values.astype(np.float64), (1.0, 99.0))
    if hi <= lo:
        lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return np.zeros(band.shape[:2], dtype=np.uint8)
    scaled = (band.astype(np.float64) - lo) / (hi - lo)
    scaled = np.clip(scaled, 0.0, 1.0)
    scaled[~valid_mask] = 0.0
    return (scaled * 255.0).astype(np.uint8)


def to_grayscale_uint8(image: LoadedImage | np.ndarray) -> np.ndarray:
    if isinstance(image, LoadedImage):
        display = image.display if image.display is not None else _to_display_uint8(image.array, image.valid_mask)
        if display.ndim == 3:
            return cv2.cvtColor(display, cv2.COLOR_RGB2GRAY)
        return display
    array = image
    if array.ndim == 3:
        if array.dtype != np.uint8:
            array = _to_display_uint8(array, np.ones(array.shape[:2], dtype=bool))
        return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    if array.dtype == np.uint8:
        return array
    mask = np.isfinite(array)
    return _stretch_band(array, mask)
