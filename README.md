# CAD-to-Real Part Inspection (AI Developer Intern Assignment)

Solution for **Problem Statement 1** (working presence/absence detection pipeline) and **Problem Statement 2** (high-level system architecture for verifying part location and dimensions).

## Problem Statement 1: Part Presence / Absence Detection

### How It Works
1. **Manifest & Stencil Parsing:** Loads part names and `StencilValue` IDs from `0000.json` and extracts per-part masks from the Red channel of `Mask_00_00.bmp`. Parts with fewer than `min_visible_pixels` (`120` by default) in the current viewpoint are labeled `NOT_VISIBLE`.
2. **Background Suppression & Gradient Representation:** Converts both CAD and Real images to Sobel edge-magnitude maps (reducing sensitivity to color and lighting differences) and masks out background clutter outside a dilated CAD silhouette.
3. **Structural & Edge Verification:**
   - **Small hardware (nuts, bolts, washers):** Evaluates normalized edge-template correlation over a local shift window (`±15 px`) along with boundary/interior edge strength and CAD-relative edge ratios.
   - **Large structural parts (box, side cover):** Evaluates outer boundary edges and correlation so large flat interior faces do not dilute scores.
4. **Outputs:** Saves `*_CAD_highlighted.png`, `*_Real_highlighted.png`, `*_comparison.png` (Green = Present, Red = Absent), and `*_report.json` inside `outputs/`.

### Verified Results
| Case | Visible Parts | Present | Absent (Detected) |
| :--- | :---: | :---: | :--- |
| `TC1_BG_00` | 15 | 15 | None |
| `TC1_TestImage1` | 15 | 13 | `large_washer_1`, `hex nut ... 1.021` |
| `TC1_TestImage2` | 15 | 14 | `large_washer_1` |
| `TC1_TestImage3` | 15 | 14 | `hex nut ... 1.017` |
| `TC2_BG_00` | 12 | 10 | `Bolts_M8_1`, `Bolts_M8_2` |

### Usage
Run all provided test cases:
```bash
pip install -r requirements.txt
python part_detector.py