"""Pretrained LoFTR matching via Kornia (outdoor weights)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .preprocessing import prepare_loftr_pair


class LoFTRMatchError(RuntimeError):
    """Raised when LoFTR inference cannot complete."""


@dataclass
class LoFTRResult:
    pts_a: np.ndarray
    pts_b: np.ndarray
    confidence: np.ndarray
    elapsed_sec: float
    device: str
    image_size_a: tuple[int, int]
    image_size_b: tuple[int, int]
    n_candidates: int
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


_MODEL = None
_DEVICE = None

OUTDOOR_URLS = [
    "http://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt",
    "https://github.com/zju3dv/LoFTR/releases/download/v1.0/outdoor_ds.ckpt",
]


def get_device(device_hint: str = "auto") -> torch.device:
    hint = (device_hint or "auto").lower().strip()
    if hint == "cpu":
        return torch.device("cpu")
    if hint == "cuda" or hint == "gpu":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _weight_path() -> Path:
    cache = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    local = Path(__file__).resolve().parents[1] / "models" / "loftr_outdoor.ckpt"
    local.parent.mkdir(parents=True, exist_ok=True)
    if local.is_file() and local.stat().st_size > 1_000_000:
        return local
    hub = cache / "loftr_outdoor.ckpt"
    if hub.is_file() and hub.stat().st_size > 1_000_000:
        return hub
    return local


def _download_weights(dest: Path) -> Path:
    import ssl
    import urllib.request

    last_error: Exception | None = None
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    for url in OUTDOOR_URLS:
        for unverified in (False, True):
            try:
                context = ssl._create_unverified_context() if unverified else ssl.create_default_context()
                req = urllib.request.Request(url, headers={"User-Agent": "Chandrayaan26166-LoFTR"})
                with urllib.request.urlopen(req, context=context, timeout=120) as src, tmp.open("wb") as out:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                if tmp.stat().st_size < 1_000_000:
                    raise RuntimeError(f"Downloaded file too small from {url}")
                tmp.replace(dest)
                return dest
            except Exception as exc:
                last_error = exc
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
    raise LoFTRMatchError(
        "LoFTR model download failed. Place outdoor weights at models/loftr_outdoor.ckpt. "
        f"Last error: {last_error}"
    )


def _load_model(device: torch.device):
    global _MODEL, _DEVICE
    if _MODEL is not None and _DEVICE == device:
        return _MODEL
    try:
        from kornia.feature import LoFTR
    except Exception as exc:
        raise LoFTRMatchError(f"Kornia LoFTR is unavailable: {exc}") from exc
    try:
        weight = _weight_path()
        if not weight.is_file() or weight.stat().st_size < 1_000_000:
            weight = _download_weights(weight)
        model = LoFTR(pretrained=None)
        payload = torch.load(weight, map_location="cpu", weights_only=False)
        state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
        model.load_state_dict(state)
        model = model.to(device).eval()
    except LoFTRMatchError:
        raise
    except Exception as exc:
        raise LoFTRMatchError(
            "Failed to load pretrained LoFTR outdoor weights. "
            f"Check the network connection and Kornia install. Details: {exc}"
        ) from exc
    _MODEL = model
    _DEVICE = device
    return model


def match_loftr(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    max_side: int = 1024,
    confidence_threshold: float = 0.2,
    device: str = "auto",
) -> LoFTRResult:
    warnings: list[str] = []
    target_device = get_device(device)
    if target_device.type != "cuda":
        warnings.append(f"LoFTR is operating on CPU ({target_device}).")
        # Keep CPU resolution responsive
        max_side = min(max_side, 640)

    sides = [max_side, 512, 384] if target_device.type != "cuda" else [max_side, 768, 512, 384]
    last_error: Exception | None = None
    for side in sides:
        try:
            return _infer(gray_a, gray_b, side, confidence_threshold, target_device, warnings)
        except LoFTRMatchError:
            raise
        except RuntimeError as exc:
            last_error = exc
            msg = str(exc).lower()
            if "out of memory" in msg or "cuda" in msg:
                warnings.append(f"LoFTR memory issue at max_side={side}; retrying smaller.")
                if target_device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            raise LoFTRMatchError(f"LoFTR inference failed: {exc}") from exc
        except Exception as exc:
            last_error = exc
            raise LoFTRMatchError(f"LoFTR inference failed: {exc}") from exc
    raise LoFTRMatchError(
        f"LoFTR ran out of memory even after resizing. Last error: {last_error}"
    )


@torch.inference_mode()
def _infer(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    max_side: int,
    confidence_threshold: float,
    device: torch.device,
    warnings: list[str],
) -> LoFTRResult:
    start = time.perf_counter()
    a, b, scale_a, scale_b = prepare_loftr_pair(gray_a, gray_b, max_side)
    model = _load_model(device)

    t0 = _to_tensor(a, device)
    t1 = _to_tensor(b, device)
    try:
        out = model({"image0": t0, "image1": t1})
    except Exception:
        # Some Kornia versions use slightly different keys / module call.
        if hasattr(model, "forward"):
            out = model.forward({"image0": t0, "image1": t1})
        else:
            raise

    mk0 = _as_numpy(out["keypoints0"])
    mk1 = _as_numpy(out["keypoints1"])
    conf = _as_numpy(out["confidence"]).reshape(-1)
    if mk0.size == 0:
        pts_a = np.zeros((0, 2), dtype=np.float64)
        pts_b = np.zeros((0, 2), dtype=np.float64)
        conf = np.zeros((0,), dtype=np.float64)
        warnings.append("LoFTR returned no correspondences.")
    else:
        mk0 = mk0.reshape(-1, 2)
        mk1 = mk1.reshape(-1, 2)
        keep = conf >= confidence_threshold
        mk0, mk1, conf = mk0[keep], mk1[keep], conf[keep]
        pts_a = mk0 / max(scale_a, 1e-9)
        pts_b = mk1 / max(scale_b, 1e-9)

    elapsed = time.perf_counter() - start
    return LoFTRResult(
        pts_a=pts_a.astype(np.float64),
        pts_b=pts_b.astype(np.float64),
        confidence=conf.astype(np.float64),
        elapsed_sec=elapsed,
        device=str(device),
        image_size_a=(a.shape[0], a.shape[1]),
        image_size_b=(b.shape[0], b.shape[1]),
        n_candidates=int(len(pts_a)),
        warnings=warnings,
    )


def _to_tensor(gray: np.ndarray, device: torch.device) -> torch.Tensor:
    arr = gray.astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr)[None, None]
    return tensor.to(device)


def _as_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)
