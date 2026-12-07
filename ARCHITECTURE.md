# Problem Statement 2: High-Level Architecture for Part Location & Dimension Verification

## 1. Goal & Key Shift from Problem Statement 1
In Problem Statement 1, checking **presence vs. absence** only requires verifying whether a part's edge structure exists inside its expected CAD mask region.

Verifying **correct location** and **correct dimensions** is a stricter metrology problem:
1. **Pixels are not millimeters:** A part looks larger if the camera is closer and smaller if tilted. We must map image pixels to real-world metric units (mm).
2. **Exact alignment is mandatory:** Even a 5-pixel camera shift looks like a "misplaced part" unless the CAD model and real assembly are aligned in 3D space.
3. **Independent real-world localization:** We cannot just look inside the CAD mask; we must independently segment where each physical part *actually* is in the real image and measure its deviation from the CAD blueprint.

---

## 2. End-to-End System Architecture

```text
+-----------------------+      +----------------------------------+
|  Inputs               |      |  Offline CAD Preparation         |
|  - Real RGB(+D) Image |      |  - 3D CAD Model (.step / .obj)   |
|  - Camera Intrinsics  |      |  - Part Metadata & Tolerances    |
|    (K, distortion)    |      |    (nominal dims, ±mm limits)    |
+-----------+-----------+      +----------------+-----------------+
            |                                   |
            v                                   v
+-----------------------------------------------------------------+
|  Stage 1: Camera Calibration & Metric Scale Recovery            |
|  - Undistort real image using camera matrix K                   |
|  - Establish pixel-to-mm scale via RGB-D depth, stereo camera,  |
|    or calibrated reference (e.g., AprilTag / known box width)   |
+-------------------------------+---------------------------------+
                                |
                                v
+-----------------------------------------------------------------+
|  Stage 2: 6-DoF Object Pose Estimation & CAD-to-Real Alignment  |
|  - Coarse alignment: Feature matching (SuperPoint/LightGlue)    |
|    or FoundationPose on the main assembly (e.g., the metal box) |
|  - Fine alignment: PnP + RANSAC (2D-3D) or ICP (if depth avail) |
|  - Render aligned CAD projection + per-part expected masks      |
+-------------------------------+---------------------------------+
                                |
                                v
+-----------------------------------------------------------------+
|  Stage 3: Independent Real-Image Part Localization              |
|  - Use aligned CAD bounding boxes (expanded as search ROIs) to  |
|    prompt a segmentation model (SAM 2 / fine-tuned Mask R-CNN)  |
|  - Extract actual mask, contour, and fitted geometry (circle,   |
|    hexagon, oriented bounding box) for each detected part       |
+-------------------------------+---------------------------------+
                                |
                                v
+-----------------------------------------------------------------+
|  Stage 4: Metrology & Verification Engine                       |
|  [A] Presence Check   : IoU / edge similarity > threshold       |
|  [B] Location Check   : Δx, Δy (and Δz) centroid offset in mm   |
|                         + angular orientation error (Δθ)        |
|  [C] Dimension Check  : Major/minor axes, outer diameter, and   |
|                         projected area vs. CAD nominal ± tol    |
+-------------------------------+---------------------------------+
                                |
                                v
+-----------------------------------------------------------------+
|  Stage 5: Decision Logic, Visual Overlay & Inspection Report    |
|  - Classify each part: PASS | MISSING | MISPLACED | WRONG_SIZE  |
|  - Export color-coded CAD/Real overlays + structured JSON/CSV   |
+-----------------------------------------------------------------+

## 3. Module-by-Module Breakdown

### Stage 1: Camera Calibration & Metric Scale
* **Intrinsic Calibration:** Undistort lens curvature using a standard checkerboard calibration matrix ($K$, distortion coefficients).
* **Scale Recovery (Pixels $\rightarrow$ Millimeters):**
  * *Preferred (Industrial Setup):* Use a calibrated **RGB-D / structured-light depth camera** (e.g., Intel RealSense, Photoneo) so every pixel has a known 3D coordinate $(X, Y, Z)$ in millimeters.
  * *Monocular Fallback (Single RGB Camera):* Place a fiducial marker (AprilTag/ArUco) on the inspection fixture, or anchor scale to a known rigid reference dimension of the main housing (`box` width/height from the CAD file).

### Stage 2: 6-DoF Pose Estimation & Assembly Alignment
* Instead of assuming the camera never moves, we align the **main rigid body** (the `box`) between the 3D CAD model and the real photo.
* **Coarse-to-Fine Alignment:**
  1. Estimate the 6-DoF pose $(R, t)$ of the base assembly using a pose estimator (e.g., **FoundationPose** or keypoint matching with **SuperPoint + LightGlue** + **PnP-RANSAC**).
  2. Refine alignment using edge-based optimization or **ICP (Iterative Closest Point)** if depth data is available.
* **Output:** Exact expected 2D masks and 3D reference coordinates for every part in the JSON list from the exact camera viewpoint.

### Stage 3: Independent Part Segmentation in the Real Image
* Problem Statement 1 only scores pixels *inside* the CAD mask. If a bolt is shifted 8 mm to the left, we need to find where it *actually* sits.
* **ROI-Guided Segmentation:** Expand each expected CAD bounding box into a local search region and run a segmentation model (**SAM 2** with box/point prompts, or a **Mask R-CNN / YOLOv8-Seg** model trained on synthetic CAD renders + domain randomization).
* **Geometric Fitting:** Fit sub-pixel geometric primitives to each segmented part (e.g., ellipse/circle fitting for washers, minimum-area oriented bounding box for plates and hex nuts) to suppress pixel-level noise.

### Stage 4: Location & Dimension Verification
For every visible part $i$:
1. **Location Error:**
   * Compute centroid displacement between the detected real part and the aligned CAD reference:
     $$\Delta d = \sqrt{(X_{\text{real}} - X_{\text{CAD}})^2 + (Y_{\text{real}} - Y_{\text{CAD}})^2 + (Z_{\text{real}} - Z_{\text{CAD}})^2}$$
   * Flag as **`MISPLACED`** if $\Delta d > \tau_{\text{loc}}$ (e.g., $\pm 1.5\text{ mm}$) or if rotation error $\Delta \theta > \tau_{\text{rot}}$ (for non-circular parts like plates/brackets).
2. **Dimension Error:**
   * Back-project the detected part's contour/diameter into 3D metric coordinates using the camera intrinsics and surface plane/depth.
   * Compare measured width, height, and outer diameter against CAD nominal dimensions:
     $$\epsilon_{\text{dim}} = \frac{|D_{\text{real}} - D_{\text{CAD}}|}{D_{\text{CAD}}}$$
   * Flag as **`WRONG_DIMENSION`** if the error exceeds the part's engineering tolerance (e.g., an M8 washer mistakenly installed in an M10 slot).

### Stage 5: Reporting & Multi-View Extension
* **Status Taxonomy:** Every part in the JSON manifest receives a clear status: `PASS`, `MISSING`, `MISPLACED`, `WRONG_DIMENSION`, or `OCCLUDED_IN_VIEW`.
* **Handling Hidden/Occluded Parts:** A single camera cannot inspect parts on the rear face (as seen with the 17–20 occluded parts in our dataset). In production, a **multi-camera rig** or **turntable/robotic arm** captures 3–4 calibrated viewpoints and fuses per-part verdicts into a single assembly-level pass/fail report.

---

## 4. Key Production Challenges & Mitigations
| Challenge | Mitigation |
| :--- | :--- |
| **Metallic glare & specular reflections** | Use diffused dome/ring lighting + polarized lenses; rely on gradient/depth features rather than raw RGB color. |
| **Perspective foreshortening on angled surfaces** | Back-project 2D measurements onto the CAD part's known 3D surface normal plane before computing dimensions. |
| **Tightly nested parts (bolt on top of washer)** | Use hierarchical inspection: verify the base plate first, then outer washer ring, then inner hex bolt head. |
| **Sim-to-Real gap for ML detectors** | Train detectors on photorealistic CAD renders with domain randomization (lighting, textures, metallic shaders) + a small set of real fine-tuning images. |

---

## 5. Evaluation Strategy & Failure Modes

### How to Benchmark Accuracy
* **Ground-Truth Annotation:** Create a per-part manifest `(part_name, ground_truth_status, offset_mm, dim_error_pct)` across baseline assemblies and defect test images (missing fasteners, shifted plates, swapped M8/M10 washers).
* **Metrics:** Track **Precision, Recall, and F1** for presence/absence, **Mean Absolute Error (MAE in mm)** for position, and **tolerance pass/fail agreement** against engineering specs.
* **Synthetic + Real Validation:** Use CAD renders with randomized lighting/pose jitter to stress-test thresholds, and validate on real physical photos to catch specular glare and surface wear.

### Edge Cases & Failure Modes
* **Heavy Occlusion:** A fastener hidden behind another bracket or on an unseen face should be marked `OCCLUDED_IN_VIEW` rather than falsely flagged as `MISSING`.
* **Severe Glare or Low Light:** Overexposed metallic highlights can wash out edges; combining gradient maps with local contrast or depth/normal cues improves stability.
* **Small Parts & Downscaling:** High-resolution images contain small washers/nuts that lose detail under aggressive resizing; keeping full or higher resolution around candidate ROIs preserves sub-pixel boundary accuracy.