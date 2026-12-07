import argparse
import json
import os
import cv2
import numpy as np


def load_part_map(json_path):
    """Reads the JSON part manifest and returns a list of {Name, StencilValue} dicts."""
    with open(json_path, "r") as f:
        data = json.load(f)
    first_key = list(data.keys())[0]
    return data[first_key]


def compute_gradient_mag(bgr_img):
    """Converts a BGR image into a color- and brightness-resilient edge magnitude map."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def evaluate_part(cad_grad, real_grad, part_mask, pad=12, search_shift=15):
    """
    Compares a single part between CAD and Real using:
      1. Best edge-shape correlation over a small local shift window
      2. Real boundary edge strength & CAD-relative boundary ratio
      3. Real interior edge strength & CAD-relative interior ratio
    """
    h, w = part_mask.shape
    mask_u8 = part_mask.astype(np.uint8)
    px_count = int(np.sum(mask_u8))
    is_large = px_count > 10000

    # Outer & inner boundary ring so structural edges are captured cleanly
    k = np.ones((7, 7), np.uint8)
    dilated = cv2.dilate(mask_u8, k, iterations=1)
    eroded = cv2.erode(mask_u8, k, iterations=1)
    boundary_ring = (dilated - eroded) > 0

    ys, xs = np.where(mask_u8 > 0)
    y1 = max(0, ys.min() - pad)
    y2 = min(h, ys.max() + pad + 1)
    x1 = max(0, xs.min() - pad)
    x2 = min(w, xs.max() + pad + 1)

    cad_patch = cad_grad[y1:y2, x1:x2]
    sy1 = max(0, y1 - search_shift)
    sy2 = min(h, y2 + search_shift)
    sx1 = max(0, x1 - search_shift)
    sx2 = min(w, x2 + search_shift)
    real_search = real_grad[sy1:sy2, sx1:sx2]

    if (
        real_search.shape[0] >= cad_patch.shape[0]
        and real_search.shape[1] >= cad_patch.shape[1]
        and np.std(cad_patch) > 1e-3
    ):
        res = cv2.matchTemplate(real_search, cad_patch, cv2.TM_CCOEFF_NORMED)
        corr = float(np.max(res))
    else:
        corr = 0.0

    real_bnd = float(np.mean(real_grad[boundary_ring])) if np.any(boundary_ring) else 0.0
    cad_bnd = float(np.mean(cad_grad[boundary_ring])) if np.any(boundary_ring) else 1e-5
    bnd_ratio = real_bnd / max(cad_bnd, 1e-5)

    real_in = float(np.mean(real_grad[part_mask]))
    cad_in = float(np.mean(cad_grad[part_mask]))
    in_ratio = real_in / max(cad_in, 1e-5)

    return {
        "corr": corr,
        "bnd_edge": real_bnd,
        "in_edge": real_in,
        "bnd_ratio": bnd_ratio,
        "in_ratio": in_ratio,
        "is_large": is_large,
    }


def classify_part(metrics):
    """Determines PRESENT vs ABSENT from structural correlation and edge presence."""
    corr = metrics["corr"]
    bnd_edge = metrics["bnd_edge"]
    in_edge = metrics["in_edge"]
    bnd_ratio = metrics["bnd_ratio"]
    in_ratio = metrics["in_ratio"]

    if metrics["is_large"]:
        return "PRESENT" if (bnd_edge >= 25.0 and corr >= 0.20 and bnd_ratio >= 0.35) else "ABSENT"

    return (
        "PRESENT"
        if (
            corr >= 0.24
            and bnd_edge >= 25.0
            and in_edge >= 20.0
            and bnd_ratio >= 0.30
            and in_ratio >= 0.25
        )
        else "ABSENT"
    )


def highlight_parts(base_img, red_mask, results):
    """Renders semi-transparent green (PRESENT) and red (ABSENT) overlays with labels."""
    overlay = base_img.copy()
    output = base_img.copy()

    for r in results:
        if r["status"] == "NOT_VISIBLE":
            continue
        if r["pixels"] > 10000 and r["status"] == "PRESENT":
            continue
        pmask = red_mask == r["stencil"]
        color = (0, 220, 0) if r["status"] == "PRESENT" else (0, 0, 255)
        overlay[pmask] = color

    cv2.addWeighted(overlay, 0.38, output, 0.62, 0, output)

    for r in results:
        if r["status"] == "NOT_VISIBLE":
            continue
        pmask = (red_mask == r["stencil"]).astype(np.uint8)
        contours, _ = cv2.findContours(pmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = (0, 255, 0) if r["status"] == "PRESENT" else (0, 0, 255)
        thickness = 3 if r["status"] == "ABSENT" else 2
        cv2.drawContours(output, contours, -1, color, thickness)

        if r["status"] == "ABSENT" or r["pixels"] < 5000:
            ys, xs = np.where(pmask > 0)
            cx, cy = int(np.mean(xs)), int(np.mean(ys))
            short_name = r["name"].replace("hex nut style 1 gradeab_iso-7_BRep_", "hex_nut_")
            tag_txt = "OK" if r["status"] == "PRESENT" else "MISSING"
            label = f"{short_name} [{tag_txt}]"
            tx, ty = max(5, cx - 50), max(20, cy)
            cv2.putText(output, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(output, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)

    return output


def run_inspection(cad_path, real_path, mask_path, json_path, out_dir, tag, target_w=1000, min_visible_pixels=120):
    os.makedirs(out_dir, exist_ok=True)

    cad = cv2.imread(cad_path, cv2.IMREAD_COLOR)
    real = cv2.imread(real_path, cv2.IMREAD_COLOR)
    mask_bgr = cv2.imread(mask_path, cv2.IMREAD_COLOR)
    if cad is None or real is None or mask_bgr is None:
        raise FileNotFoundError(f"Could not load one or more input images for '{tag}'.")

    parts = load_part_map(json_path)

    scale = target_w / cad.shape[1]
    target_h = int(cad.shape[0] * scale)

    cad_s = cv2.resize(cad, (target_w, target_h), interpolation=cv2.INTER_AREA)
    real_s = cv2.resize(real, (target_w, target_h), interpolation=cv2.INTER_AREA)
    mask_s = cv2.resize(mask_bgr, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    red_mask = mask_s[:, :, 2]

    cad_grad = compute_gradient_mag(cad_s)
    real_grad = compute_gradient_mag(real_s)

    # Mask out background clutter outside the dilated CAD silhouette
    fg_region = cv2.dilate((red_mask > 0).astype(np.uint8), np.ones((25, 25), np.uint8), iterations=1)
    real_grad_clean = real_grad * fg_region

    results = []
    print(f"\n==================== {tag} ====================")
    print(f"{'ID':>3s} | {'Part Name':40s} | {'Pixels':>7s} | {'Corr':>5s} | {'BndEdg':>6s} | {'InEdg':>5s} | {'Status'}")
    print("-" * 92)

    for p in parts:
        sid = p["StencilValue"]
        name = p["Name"]
        pmask = red_mask == sid
        px = int(np.sum(pmask))

        if px < min_visible_pixels:
            results.append({"stencil": sid, "name": name, "pixels": px, "status": "NOT_VISIBLE"})
            continue

        metrics = evaluate_part(cad_grad, real_grad_clean, pmask)
        status = classify_part(metrics)

        entry = {
            "stencil": sid,
            "name": name,
            "pixels": px,
            "corr": round(metrics["corr"], 3),
            "bnd_edge": round(metrics["bnd_edge"], 1),
            "in_edge": round(metrics["in_edge"], 1),
            "bnd_ratio": round(metrics["bnd_ratio"], 2),
            "in_ratio": round(metrics["in_ratio"], 2),
            "status": status,
        }
        results.append(entry)
        print(
            f"{sid:3d} | {name:40s} | {px:7d} | {metrics['corr']:5.2f} | "
            f"{metrics['bnd_edge']:6.1f} | {metrics['in_edge']:5.1f} | {status}"
        )

    present_list = [r["name"] for r in results if r["status"] == "PRESENT"]
    absent_list = [r["name"] for r in results if r["status"] == "ABSENT"]
    hidden_list = [r["name"] for r in results if r["status"] == "NOT_VISIBLE"]

    print(f"\nSummary for {tag}:")
    print(f"  PRESENT ({len(present_list)}): {present_list}")
    print(f"  ABSENT  ({len(absent_list)}): {absent_list}")
    print(f"  HIDDEN IN CAD VIEW ({len(hidden_list)} parts)")

    cad_vis = highlight_parts(cad_s, red_mask, results)
    real_vis = highlight_parts(real_s, red_mask, results)
    combined = np.hstack([cad_vis, real_vis])

    cv2.putText(combined, "CAD (Green=Present, Red=Absent)", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(combined, f"REAL: {tag}", (target_w + 20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imwrite(os.path.join(out_dir, f"{tag}_CAD_highlighted.png"), cad_vis)
    cv2.imwrite(os.path.join(out_dir, f"{tag}_Real_highlighted.png"), real_vis)
    cv2.imwrite(os.path.join(out_dir, f"{tag}_comparison.png"), combined)

    report_path = os.path.join(out_dir, f"{tag}_report.json")
    with open(report_path, "w") as f:
        json.dump(
            {
                "tag": tag,
                "present_count": len(present_list),
                "absent_count": len(absent_list),
                "hidden_count": len(hidden_list),
                "present": present_list,
                "absent": absent_list,
                "hidden_in_cad_view": hidden_list,
                "details": results,
            },
            f,
            indent=2,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="CAD-to-Real Part Presence/Absence Inspector")
    parser.add_argument("--cad", help="Path to CAD image (FG)")
    parser.add_argument("--real", help="Path to Real image (BG)")
    parser.add_argument("--mask", help="Path to stencil mask image")
    parser.add_argument("--json", dest="json_path", help="Path to part-to-stencil JSON mapping")
    parser.add_argument("--out", default="outputs", help="Output directory (default: outputs)")
    parser.add_argument("--tag", default="custom_run", help="Output filename prefix for CLI mode")
    parser.add_argument("--width", type=int, default=1000, help="Normalized processing width in px")
    parser.add_argument("--min-pixels", type=int, default=120, help="Minimum visible mask pixels")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.cad and args.real and args.mask and args.json_path:
        run_inspection(
            cad_path=args.cad,
            real_path=args.real,
            mask_path=args.mask,
            json_path=args.json_path,
            out_dir=args.out,
            tag=args.tag,
            target_w=args.width,
            min_visible_pixels=args.min_pixels,
        )
    else:
        tc1_images = [
            ("TC1_BG_00", "data/BG_00.png"),
            ("TC1_TestImage1", "data/BG_00_TestImage.png"),
            ("TC1_TestImage2", "data/BG_00_TestImage2.png"),
            ("TC1_TestImage3", "data/BG_00_TestImage3.png"),
        ]
        for tag, real_img in tc1_images:
            if os.path.exists(real_img):
                run_inspection(
                    cad_path="data/FG_00.png",
                    real_path=real_img,
                    mask_path="data/Mask_00_00.bmp",
                    json_path="data/0000.json",
                    out_dir=args.out,
                    tag=tag,
                    target_w=args.width,
                    min_visible_pixels=args.min_pixels,
                )

        if os.path.exists("data/TestCase2/BG_00.png"):
            run_inspection(
                cad_path="data/TestCase2/FG_00.png",
                real_path="data/TestCase2/BG_00.png",
                mask_path="data/TestCase2/Mask_00_00.bmp",
                json_path="data/TestCase2/0000.json",
                out_dir=args.out,
                tag="TC2_BG_00",
                target_w=args.width,
                min_visible_pixels=args.min_pixels,
            )

    print("\nDone! Check the output folder for highlighted images and JSON reports.")