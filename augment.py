"""
Offline augmentation for a YOLO detection dataset.

Reads images + YOLO-format labels (class cx cy w h, normalized) and writes
N augmented copies per image, keeping bounding boxes in sync with the image.

Usage:
    python augment.py --src "cars cars cars.yolo26/train" --n 3
    python augment.py --src "cars cars cars.yolo26/train" --n 3 --inplace

By default new files are written next to the originals with an "_augK" suffix,
so your original images/labels are never touched.
"""

import argparse
import os
import random
from glob import glob

import cv2
import albumentations as A

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def build_pipeline():
    """Augmentations that are safe/realistic for traffic/vehicle photos."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=15, p=0.4),
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.06, 0.06), rotate=(-7, 7), p=0.6),
            A.MotionBlur(blur_limit=5, p=0.2),
            A.GaussNoise(p=0.2),
            A.RandomShadow(p=0.2),
            A.ImageCompression(quality_range=(60, 95), p=0.2),
        ],
        bbox_params=A.BboxParams(
            format="yolo",            # boxes are class cx cy w h, normalized
            label_fields=["class_ids"],
            min_visibility=0.3,       # drop boxes mostly cropped/rotated out
        ),
    )


def read_label(path):
    boxes, class_ids = [], []
    if not os.path.exists(path):
        return boxes, class_ids
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 5:
                continue
            cls, cx, cy, w, h = parts
            class_ids.append(int(float(cls)))
            boxes.append([float(cx), float(cy), float(w), float(h)])
    return boxes, class_ids


def write_label(path, boxes, class_ids):
    with open(path, "w") as f:
        for cls, (cx, cy, w, h) in zip(class_ids, boxes):
            f.write(f"{int(cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="split folder containing images/ and labels/")
    ap.add_argument("--n", type=int, default=3, help="augmented copies per image")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--inplace", action="store_true",
                    help="write into the same images/ and labels/ folders (default). "
                         "Originals are always kept.")
    args = ap.parse_args()

    random.seed(args.seed)

    img_dir = os.path.join(args.src, "images")
    lbl_dir = os.path.join(args.src, "labels")
    assert os.path.isdir(img_dir), f"missing {img_dir}"
    assert os.path.isdir(lbl_dir), f"missing {lbl_dir}"

    pipeline = build_pipeline()

    img_paths = []
    for ext in IMG_EXTS:
        img_paths += glob(os.path.join(img_dir, f"*{ext}"))
        img_paths += glob(os.path.join(img_dir, f"*{ext.upper()}"))
    img_paths = sorted(set(img_paths))

    print(f"Found {len(img_paths)} images. Making {args.n} aug(s) each...")
    made = 0
    for img_path in img_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        ext = os.path.splitext(img_path)[1]
        lbl_path = os.path.join(lbl_dir, stem + ".txt")

        image = cv2.imread(img_path)
        if image is None:
            print(f"  skip unreadable: {img_path}")
            continue
        boxes, class_ids = read_label(lbl_path)

        for k in range(args.n):
            try:
                out = pipeline(image=image, bboxes=boxes, class_ids=class_ids)
            except Exception as e:
                print(f"  skip {stem} aug{k}: {e}")
                continue

            new_stem = f"{stem}_aug{k}"
            cv2.imwrite(os.path.join(img_dir, new_stem + ext), out["image"])
            write_label(os.path.join(lbl_dir, new_stem + ".txt"),
                        out["bboxes"], out["class_ids"])
            made += 1

    print(f"Done. Wrote {made} new image/label pairs into {img_dir} and {lbl_dir}.")


if __name__ == "__main__":
    main()
