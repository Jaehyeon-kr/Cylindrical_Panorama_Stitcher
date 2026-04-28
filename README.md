# Cylindrical Panorama Stitcher

Automatically stitches multiple overlapping images into a wide-angle panorama using cylindrical projection.

---

## Input Images

30 overlapping frames captured at the same location.

<table>
  <tr>
    <td><img src="data/image_0001.jpg" width="150"/></td>
    <td><img src="data/image_0002.jpg" width="150"/></td>
    <td><img src="data/image_0003.jpg" width="150"/></td>
    <td><img src="data/image_0004.jpg" width="150"/></td>
    <td><img src="data/image_0005.jpg" width="150"/></td>
    <td><img src="data/image_0006.jpg" width="150"/></td>
  </tr>
  <tr>
    <td><img src="data/image_0007.jpg" width="150"/></td>
    <td><img src="data/image_0008.jpg" width="150"/></td>
    <td><img src="data/image_0009.jpg" width="150"/></td>
    <td><img src="data/image_0010.jpg" width="150"/></td>
    <td><img src="data/image_0011.jpg" width="150"/></td>
    <td><img src="data/image_0012.jpg" width="150"/></td>
  </tr>
  <tr>
    <td><img src="data/image_0013.jpg" width="150"/></td>
    <td><img src="data/image_0014.jpg" width="150"/></td>
    <td><img src="data/image_0015.jpg" width="150"/></td>
    <td><img src="data/image_0016.jpg" width="150"/></td>
    <td><img src="data/image_0017.jpg" width="150"/></td>
    <td><img src="data/image_0018.jpg" width="150"/></td>
  </tr>
  <tr>
    <td><img src="data/image_0019.jpg" width="150"/></td>
    <td><img src="data/image_0020.jpg" width="150"/></td>
    <td><img src="data/image_0021.jpg" width="150"/></td>
    <td><img src="data/image_0022.jpg" width="150"/></td>
    <td><img src="data/image_0023.jpg" width="150"/></td>
    <td><img src="data/image_0024.jpg" width="150"/></td>
  </tr>
  <tr>
    <td><img src="data/image_0025.jpg" width="150"/></td>
    <td><img src="data/image_0026.jpg" width="150"/></td>
    <td><img src="data/image_0027.jpg" width="150"/></td>
    <td><img src="data/image_0028.jpg" width="150"/></td>
    <td><img src="data/image_0029.jpg" width="150"/></td>
    <td><img src="data/image_0030.jpg" width="150"/></td>
  </tr>
</table>

## Result

![Panorama Result](result.jpg)

---

## Features

### Core — Image Stitching Pipeline

1. **EXIF-aware loading** — Reads EXIF orientation tag and corrects rotation before processing, so images taken in portrait mode are handled correctly regardless of how the camera held.

2. **Cylindrical Projection** — Projects each image onto a virtual cylinder surface before matching. Unlike planar (homography-only) stitching, this prevents perspective distortion from accumulating across many images, making it suitable for wide-angle panoramas.

   ```
   x' = f · atan((x − cx) / f)
   y' = f · (y − cy) / √((x − cx)² + f²)
   ```

   Implemented via inverse mapping with `cv2.remap` for efficient per-pixel interpolation.

3. **SIFT Feature Detection** — Scale-Invariant Feature Transform detects and describes keypoints that are robust to scale, rotation, and lighting changes.

4. **FLANN Matching + Lowe's Ratio Test** — Fast Library for Approximate Nearest Neighbors matches descriptors between adjacent image pairs. Lowe's ratio test (threshold 0.75) filters out ambiguous matches.

5. **RANSAC-based Translation Estimation** — After cylindrical projection, inter-image motion is almost purely translational. Outlier-robust median estimation with RANSAC finds the dominant shift between each adjacent pair.

6. **Distance-weighted Alpha Blending** — In overlap regions, each pixel is weighted by its distance from the image boundary (pixels near the center contribute more, pixels near the edge contribute less). This smooths seams without hard cuts.

### Additional Feature — Cylindrical View

Standard planar stitching uses homography chaining, which causes increasing perspective distortion and warping as more images are added. This implementation replaces that with **cylindrical projection**:

- Each image is warped onto a cylinder of radius `f` (focal length in pixels)
- After projection, relative motion between adjacent views collapses to a 2D translation
- The result is a panorama with uniform distortion characteristics regardless of how many images are stitched

Focal length is estimated from the assumed horizontal field of view (default 30°):

```
f = width / (2 · tan(FOV / 2))
```

---

## How to Run

**Requirements**

```
Python 3.12+
opencv-python >= 4.4
numpy
Pillow
```

**Install**

```bash
pip install opencv-python numpy Pillow
```

**Run**

```bash
python image_stitching.py
```

Place input images (`.jpg`) in `./data/`. The result is saved as `result.jpg` and displayed in a window.

**Tuning**

| Parameter | Location in code | Effect |
|-----------|-----------------|--------|
| `FOV_DEG` | `main()` | Adjust if panorama is warped (try 60–80°) |
| `MAX_DIM` | `main()` | Resize limit — lower = faster, less detail |
| `ratio` | `match_features()` | Ratio test threshold (lower = stricter) |

---

## Pipeline Overview

```
Load images + EXIF rotation fix
        ↓
Cylindrical projection (cv2.remap)
        ↓
SIFT keypoint detection
        ↓
FLANN matching + Lowe's ratio test
        ↓
RANSAC translation estimation (per adjacent pair)
        ↓
Cumulative offset from center reference image
        ↓
Distance-weighted alpha blending on canvas
        ↓
Auto-crop black borders → result.jpg
```
