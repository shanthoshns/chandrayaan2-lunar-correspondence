# Chandrayaan-2 Multi-Modal Image Correspondence

SIH 2026 Problem Statement **26166**: *Multi-modal, Sun angle and scale invariant image correspondence using Chandrayaan-2 optical images (OHRC, TMC and IIRS)*.

This repository is a **working prototype** for robust multi-modal lunar image correspondence using **SIFT**, pretrained **LoFTR**, and **RANSAC** geometric verification. It is not a claim of mathematically perfect scale invariance, sun-angle invariance, or success on every Chandrayaan-2 product.

## 1. Objective

Given two lunar images (same sensor or, when overlapping data exist, different Chandrayaan-2 optical sensors), the application:

1. Loads and preprocesses the pair  
2. Computes SIFT correspondences  
3. Computes LoFTR correspondences  
4. Verifies both with RANSAC (affine by default, homography optional)  
5. Scores both methods with the same metrics  
6. Selects the better result for **this pair only**  
7. Registers Image B to Image A and shows overlay / difference  

## 2. Architecture

```
app.py                    Streamlit UI
src/image_loader.py       PNG/JPG/TIFF/GeoTIFF/IMG/PDS4-aware loading
src/preprocessing.py      mask, normalize, optional CLAHE/denoise, resize
src/sift_matcher.py       OpenCV SIFT + Lowe ratio
src/loftr_matcher.py      Kornia pretrained outdoor LoFTR
src/geometric_verification.py   RANSAC affine / homography
src/metrics.py            inliers, ratio, RMSE, coverage, time
src/method_selector.py    transparent quality score
src/registration.py       warp B → A
src/visualization.py      match drawings (subsampled for display)
src/pipeline.py           orchestration
```

Large scientific rasters are downsampled on load (default max side 4096). Matching uses a further cap so a laptop can finish a demo. Displayed match lines are limited; **reported metrics use all inliers**.

## 3. Installation

Python 3.11 is preferred. This project was also verified on **Python 3.13** with CUDA.

CPU-only:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**GPU (RTX 50-series / Blackwell, including RTX 5050)** — use Python 3.13 and CUDA 12.8 PyTorch (`sm_120`):

```bash
py -3.13 -m venv venv-cuda
venv-cuda\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Install `torch` from the `cu128` index **after** `requirements.txt` so pip does not replace it with a CPU wheel. Confirm:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected on this laptop: `2.11.0+cu128 True NVIDIA GeForce RTX 5050 Laptop GPU`.

LoFTR uses CUDA automatically when `torch.cuda.is_available()` is true; otherwise it runs on CPU.

## 4. Running the application

GPU environment (RTX 5050):

```bash
venv-cuda\Scripts\activate
streamlit run app.py
```

Or double-click `run_gpu.bat`. The sidebar shows **LoFTR device: CUDA GPU** when the GPU is active.

Sidebar: upload Image A / Image B, set sensor labels (OHRC / TMC-2 / IIRS / Unknown), preprocessing, RANSAC model, then **Run correspondence**. Enable **Use built-in synthetic lunar pair** for a quick demo without flight data.

## 5. Dataset placement

Put official PRADAN products under `data/raw/` without modifying them.

Typical layout:

```
data/raw/<product>/
  data/           ← scientific raster (IMG / GeoTIFF / TIFF)
  browse/         ← preview PNG, not the primary science product
  geometry/
  miscellaneous/
  *.xml
```

The loader prefers files in `data/`, not browse images. You can also upload ordinary PNG/JPG/TIFF from the UI.

Cross-sensor tests (OHRC ↔ TMC-2, OHRC ↔ IIRS) need **overlapping** scenes. If those pairs are not present, the app still runs on whatever images you upload and states that limitation in the UI.

## 6. Algorithms

- **SIFT**: scale-space keypoints and descriptors, brute-force matching, Lowe ratio test.  
- **LoFTR**: pretrained outdoor detector-free matcher (Kornia). Not trained in this project. Images are resized/padded for memory.  
- **RANSAC**: affine transform by default (reasonable for map-projected or similarly viewed patches). Homography is available when a projective model is more appropriate. Degenerate warps are rejected.

Illumination/contrast robustness in the prototype comes from CLAHE, descriptor matching, and dense LoFTR — it is **experimental**, not a physical BRDF correction.

## 7. Metrics

Computed independently for SIFT and LoFTR from the actual run:

| Metric | Meaning |
| --- | --- |
| Candidate matches | Correspondences before RANSAC |
| Verified inliers | RANSAC inliers |
| Inlier ratio | inliers / candidates |
| RMSE | RMS reprojection error of inliers (pixels) |
| Spatial coverage | Convex-hull area of inliers / image area |
| Mean confidence | LoFTR inlier confidence when present |
| Time | Matcher runtime (seconds) |

No metric is invented for display.

## 8. How SIFT and LoFTR are compared

Neither method is hard-coded as the winner. A quality score combines (capped/log) inlier count, inlier ratio, RMSE, spatial coverage, and confidence. The UI prints the selected method and a short reason (for example higher inlier ratio, lower RMSE, better coverage). If LoFTR fails (download, CUDA, memory) and SIFT succeeds, SIFT is used.

## 9. Limitations

- Not 100% scale-invariant or sun-angle-invariant.  
- Not guaranteed on every Chandrayaan-2 strip, especially huge OHRC frames, weak overlap, or extreme illumination.  
- Cross-modal IIRS vs OHRC/TMC is harder (spectral/resolution differences); this prototype still runs the same pipeline.  
- Loader downsamples very large rasters; coordinates refer to the processed working images.  
- Browse PNGs are previews, not calibrated science products.

## 10. SIH demo procedure

1. `pip install -r requirements.txt` then `streamlit run app.py`.  
2. Enable the synthetic pair: show SIFT vs LoFTR, metrics, selected method, overlay.  
3. Upload two overlapping OHRC crops or products from `data/raw/`.  
4. Optionally change CLAHE / RANSAC model and re-run.  
5. If a TMC-2 or IIRS overlapping pair is available, label the sensors and run again; otherwise explain that cross-sensor evaluation needs those datasets.  
6. State clearly: this is a prototype that **demonstrates** correspondence under scale, contrast, noise, and illumination changes on the tested pairs.

## Tests

```bash
python -m pytest tests/test_pipeline.py -q
```
