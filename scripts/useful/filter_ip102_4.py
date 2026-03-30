"""
Goal:
Filter the IP102 dataset to keep only images belonging to valid classes.

Input:
valid_classes.txt

Output:
dataset/ip102_filtered/
    images/
    annotations/
"""

import os
import shutil

# =========================
IMAGE_DIR = "dataset/ip102_detection/images"
ANNOTATION_DIR = "dataset/ip102_detection/annotations"

VALID_CLASSES_FILE = "scripts/useful/valid_classes.txt"

OUTPUT_IMAGE_DIR = "dataset/ip102_filtered/images"
OUTPUT_ANNOTATION_DIR = "dataset/ip102_filtered/annotations"
# =========================


# Create output folders
os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)
os.makedirs(OUTPUT_ANNOTATION_DIR, exist_ok=True)


# Load valid classes
valid_classes = set()

with open(VALID_CLASSES_FILE, "r") as f:
    for line in f:
        valid_classes.add(line.strip())

print(f"\nLoaded {len(valid_classes)} valid classes\n")


total_images = 0
copied_images = 0


for filename in os.listdir(IMAGE_DIR):

    if not filename.lower().endswith(".jpg"):
        continue

    if not filename.startswith("IP"):
        continue

    total_images += 1

    class_id = filename[2:5]

    # keep only valid classes
    if class_id not in valid_classes:
        continue


    # image path
    src_image = os.path.join(IMAGE_DIR, filename)
    dst_image = os.path.join(OUTPUT_IMAGE_DIR, filename)

    shutil.copy(src_image, dst_image)


    # corresponding XML
    xml_name = filename.replace(".jpg", ".xml")

    src_xml = os.path.join(ANNOTATION_DIR, xml_name)
    dst_xml = os.path.join(OUTPUT_ANNOTATION_DIR, xml_name)

    if os.path.exists(src_xml):
        shutil.copy(src_xml, dst_xml)

    copied_images += 1


print("\n========== FILTERING COMPLETE ==========\n")

print(f"Total images scanned: {total_images}")
print(f"Images kept: {copied_images}")
print(f"Images removed: {total_images - copied_images}")

print("\nFiltered dataset saved to:")
print("dataset/ip102_filtered/")