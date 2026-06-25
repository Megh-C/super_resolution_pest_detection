"""
Goal:
Build YOLO dataset from ip102_filtered with a stratified 80/20 train/val split.
Converts Pascal VOC XML annotations to YOLO format.
Also generates dataset/yolo_dataset/dataset.yaml.

Input:
    dataset/ip102_filtered/images/
    dataset/ip102_filtered/annotations/
    scripts/useful/valid_classes.txt

Output:
    dataset/yolo_dataset/
        images/train/
        images/val/
        labels/train/
        labels/val/
        dataset.yaml
"""

import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from tqdm import tqdm

random.seed(42)

# ----------------------------
IMAGE_DIR          = "dataset/ip102_filtered/images"
ANNOTATION_DIR     = "dataset/ip102_filtered/annotations"
VALID_CLASSES_FILE = "scripts/useful/valid_classes.txt"
OUTPUT_DIR         = "dataset/yolo_dataset"
TRAIN_RATIO        = 0.8
# ----------------------------


# Create output folders
for p in [
    f"{OUTPUT_DIR}/images/train",
    f"{OUTPUT_DIR}/images/val",
    f"{OUTPUT_DIR}/labels/train",
    f"{OUTPUT_DIR}/labels/val",
]:
    os.makedirs(p, exist_ok=True)


# Load valid classes and build class index map
valid_classes = []

with open(VALID_CLASSES_FILE) as f:
    for line in f:
        valid_classes.append(line.strip())

valid_classes.sort()
class_map = {cls: i for i, cls in enumerate(valid_classes)}

print("\nClass mapping:\n")
for k, v in class_map.items():
    print(f"  {k} -> {v}")


# Collect images per class
class_images = defaultdict(list)

for img in os.listdir(IMAGE_DIR):
    if not img.endswith(".jpg") or not img.startswith("IP"):
        continue
    class_id = img[2:5]
    if class_id in class_map:
        class_images[class_id].append(img)


# Stratified 80/20 split per class
train_images = []
val_images   = []

print("\nSplit summary:\n")

for cls in sorted(class_images.keys()):
    imgs = class_images[cls]
    random.shuffle(imgs)
    split = int(len(imgs) * TRAIN_RATIO)
    train_images.extend(imgs[:split])
    val_images.extend(imgs[split:])
    print(f"  Class {cls}: {split} train | {len(imgs) - split} val")


def convert_xml(xml_file, class_id):
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()

        size = root.find("size")
        if size is None:
            return []

        width  = float(size.find("width").text)
        height = float(size.find("height").text)

        labels = []

        for obj in root.findall("object"):
            bbox = obj.find("bndbox")
            if bbox is None:
                continue

            xmin = float(bbox.find("xmin").text)
            ymin = float(bbox.find("ymin").text)
            xmax = float(bbox.find("xmax").text)
            ymax = float(bbox.find("ymax").text)

            x_center = ((xmin + xmax) / 2) / width
            y_center = ((ymin + ymax) / 2) / height
            w        = (xmax - xmin) / width
            h        = (ymax - ymin) / height

            labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")

        return labels

    except Exception as e:
        print(f"  Warning: could not parse {xml_file}: {e}")
        return []


def process(images, img_out, label_out, split_name):
    saved   = 0
    skipped = 0

    for img in tqdm(images, desc=f"Processing {split_name}"):
        xml_name = img.replace(".jpg", ".xml")
        img_path = os.path.join(IMAGE_DIR, img)
        xml_path = os.path.join(ANNOTATION_DIR, xml_name)

        if not os.path.exists(xml_path):
            skipped += 1
            continue

        class_code = img[2:5]
        if class_code not in class_map:
            skipped += 1
            continue

        labels = convert_xml(xml_path, class_map[class_code])

        if not labels:
            skipped += 1
            continue

        shutil.copy(img_path, os.path.join(img_out, img))

        with open(os.path.join(label_out, img.replace(".jpg", ".txt")), "w") as f:
            for label in labels:
                f.write(label + "\n")

        saved += 1

    print(f"  Saved: {saved} | Skipped: {skipped}\n")


print("\nProcessing train set...")
process(train_images,
        f"{OUTPUT_DIR}/images/train",
        f"{OUTPUT_DIR}/labels/train",
        "train")

print("Processing val set...")
process(val_images,
        f"{OUTPUT_DIR}/images/val",
        f"{OUTPUT_DIR}/labels/val",
        "val")


# Auto-generate dataset.yaml
yaml_lines = [
    f"path: dataset/yolo_dataset",
    f"",
    f"train: images/train",
    f"val:   images/val",
    f"",
    f"nc: {len(valid_classes)}",
    f"",
    f"names:",
]
for cls in valid_classes:
    yaml_lines.append(f"  - class_{cls}")

yaml_path = f"{OUTPUT_DIR}/dataset.yaml"
with open(yaml_path, "w") as f:
    f.write("\n".join(yaml_lines) + "\n")

print(f"dataset.yaml written to {yaml_path}")
print("\nYOLO dataset creation complete.")
print(f"Saved at: {OUTPUT_DIR}/")
