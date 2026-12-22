"""prep_p3kdet.py - KITTI_5k detection subset -> data/kdet.npz (semi- / weakly supervised detection). CPU, minutes.

    python p3/prep_p3kdet.py
KITTI object training images (image_2) of the KITTI_5k train / val lists, resized to 160 x 512 RGB; boxes of the
classes Car, Pedestrian, Cyclist (others and DontCare dropped), scaled to the resized frame, padded to 40 per
image as [cls, x1, y1, x2, y2] (cls -1 = padding).
"""
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, Run  # noqa: E402

DS = Path(os.environ.get("P3_DS", "<data_root>/Physical_AI/datasets"))
CLASSES = ["Car", "Pedestrian", "Cyclist"]
H, W, MAXB = 160, 512, 40


def load(ids, root):
    X, B = [], []
    for i in ids:
        ip, lp = root / "image_2" / f"{i}.png", root / "label_2" / f"{i}.txt"
        if not (ip.exists() and lp.exists()):
            continue
        im = Image.open(ip).convert("RGB")
        w0, h0 = im.size
        b = np.full((MAXB, 5), -1, np.float32)
        k = 0
        for line in lp.read_text().splitlines():
            p = line.split()
            if not p or p[0] not in CLASSES or k >= MAXB:
                continue
            x1, y1, x2, y2 = (float(v) for v in p[4:8])
            b[k] = [CLASSES.index(p[0]), x1 * W / w0, y1 * H / h0, x2 * W / w0, y2 * H / h0]
            k += 1
        X.append(np.asarray(im.resize((W, H), Image.BILINEAR)))
        B.append(b)
    return np.stack(X), np.stack(B)


def main():
    root = DS / "KITTI_Object" / "training"
    sets = DS / "KITTI_5k" / "ImageSets"
    out = {}
    for split in ("train", "val"):
        f = sets / f"{split}.txt"
        if not f.exists():
            sys.exit(f"STOP: {f} not found")
        out[f"x_{split}"], out[f"b_{split}"] = load(f.read_text().split(), root)
    np.savez_compressed(DATA / "kdet.npz", classes=np.array(CLASSES), **out)
    nb = int((out["b_train"][:, :, 0] >= 0).sum())
    Run("prep_p3kdet", "PREP", "prep", 60).finish("pass", "frames written", "frames",
                                                  len(out["x_train"]) + len(out["x_val"]), notes=f"{nb} train boxes")
    print(f"PREP: OK train {len(out['x_train'])} val {len(out['x_val'])} ({nb} train boxes) -> {DATA / 'kdet.npz'}")


if __name__ == "__main__":
    main()
