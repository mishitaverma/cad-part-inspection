import cv2
import numpy as np
import json
import os

def inspect_folder(folder_path, label):
    print(f"\n================ {label} ================")
    for fname in sorted(os.listdir(folder_path)):
        fpath = os.path.join(folder_path, fname)
        if os.path.isdir(fpath):
            continue
        if fname.endswith((".png", ".jpg", ".jpeg", ".bmp")):
            img = cv2.imread(fpath, cv2.IMREAD_UNCHANGED)
            if img is None:
                print(f"{fname:25s} -> FAILED TO LOAD")
                continue
            print(f"{fname:25s} -> shape={img.shape}, dtype={img.dtype}")
            if "Mask" in fname or fname.endswith(".bmp"):
                if img.ndim == 2:
                    vals = np.unique(img)
                    print(f"   Mask grayscale unique ({len(vals)}): {vals}")
                else:
                    # OpenCV loads images in B, G, R order (0=Blue, 1=Green, 2=Red)
                    names = ["Blue(0)", "Green(1)", "Red(2)", "Alpha(3)"]
                    for c in range(img.shape[2]):
                        vals = np.unique(img[:, :, c])
                        print(f"   Channel {names[c]} unique ({len(vals)}): {vals[:40]}")
        elif fname.endswith(".json"):
            with open(fpath, "r") as f:
                data = json.load(f)
            key = list(data.keys())[0]
            print(f"{fname:25s} -> key='{key}', total parts={len(data[key])}")

inspect_folder("data", "TEST CASE 1 (Main Folder)")
if os.path.exists("data/TestCase2"):
    inspect_folder("data/TestCase2", "TEST CASE 2")