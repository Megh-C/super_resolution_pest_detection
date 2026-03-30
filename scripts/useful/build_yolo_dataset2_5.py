"""
Build YOLO dataset using filtered IP102 classes
with stratified class split.
"""

import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict

# ----------------------------

IMAGE_DIR = "dataset/ip102_detection/images"
ANNOTATION_DIR = "dataset/ip102_detection/annotations"

VALID_CLASSES_FILE = "scripts/useful/valid_classes.txt"

OUTPUT_DIR = "dataset/yolo_dataset2"

TRAIN_RATIO = 0.8

# ----------------------------


# Create folders
for p in [
    f"{OUTPUT_DIR}/images/train",
    f"{OUTPUT_DIR}/images/val",
    f"{OUTPUT_DIR}/labels/train",
    f"{OUTPUT_DIR}/labels/val",
]:
    os.makedirs(p, exist_ok=True)


# Load valid classes
valid_classes = []

with open(VALID_CLASSES_FILE) as f:
    for line in f:
        valid_classes.append(line.strip())

valid_classes.sort()

# Map class → YOLO index
class_map = {cls: i for i, cls in enumerate(valid_classes)}

print("\nClass mapping:\n")

for k, v in class_map.items():
    print(k, "→", v)


# Collect images per class
class_images = defaultdict(list)

for img in os.listdir(IMAGE_DIR):

    if not img.endswith(".jpg"):
        continue

    if not img.startswith("IP"):
        continue

    class_id = img[2:5]

    if class_id in class_map:
        class_images[class_id].append(img)


# Stratified split
train_images = []
val_images = []

for cls, imgs in class_images.items():

    random.shuffle(imgs)

    split = int(len(imgs) * TRAIN_RATIO)

    train_images.extend(imgs[:split])
    val_images.extend(imgs[split:])


print("\nSplit summary\n")

for cls, imgs in class_images.items():

    total = len(imgs)
    train_count = int(total * TRAIN_RATIO)
    val_count = total - train_count

    print(f"Class {cls}: {train_count} train | {val_count} val")


def convert_xml(xml_file, class_id):

    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()

        size = root.find("size")

        if size is None:
            return []

        width = float(size.find("width").text)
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

            w = (xmax - xmin) / width
            h = (ymax - ymin) / height

            labels.append(f"{class_id} {x_center} {y_center} {w} {h}")

        return labels

    except Exception:
        return []


def process(images, img_out, label_out):

    saved = 0
    skipped = 0

    for img in images:

        xml_name = img.replace(".jpg", ".xml")

        img_path = os.path.join(IMAGE_DIR, img)
        xml_path = os.path.join(ANNOTATION_DIR, xml_name)

        if not os.path.exists(xml_path):
            skipped += 1
            continue

        # get class from filename
        class_code = img[2:5]

        if class_code not in class_map:
            skipped += 1
            continue

        class_id = class_map[class_code]

        labels = convert_xml(xml_path, class_id)

        if not labels:
            skipped += 1
            continue

        shutil.copy(img_path, os.path.join(img_out, img))

        label_file = os.path.join(label_out, img.replace(".jpg", ".txt"))

        with open(label_file, "w") as f:
            for l in labels:
                f.write(l + "\n")

        saved += 1

    print("\nSaved images:", saved)
    print("Skipped images:", skipped)


print("\nProcessing training images...")
process(train_images,
        f"{OUTPUT_DIR}/images/train",
        f"{OUTPUT_DIR}/labels/train")

print("Processing validation images...")
process(val_images,
        f"{OUTPUT_DIR}/images/val",
        f"{OUTPUT_DIR}/labels/val")

print("\nDataset creation complete.")
print("\nSaved at: dataset/yolo_dataset2/")