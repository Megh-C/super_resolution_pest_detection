"""
Goal:
Filter the IP102 dataset to keep only images belonging to valid classes.
Only copies an image if its XML annotation also exists — no orphan images.
After this step the original ip102_detection dataset is no longer needed.

Input:
valid_classes.txt

Output:
dataset/ip102_filtered/
    images/
    annotations/
"""

import os
import shutil
from tqdm import tqdm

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
missing_xml = 0

all_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(".jpg") and f.startswith("IP")]

for filename in tqdm(all_files, desc="Filtering"):

    class_id = filename[2:5]
    total_images += 1

    if class_id not in valid_classes:
        continue

    xml_name = filename.replace(".jpg", ".xml")
    src_xml = os.path.join(ANNOTATION_DIR, xml_name)

    if not os.path.exists(src_xml):
        missing_xml += 1
        continue

    shutil.copy(os.path.join(IMAGE_DIR, filename), os.path.join(OUTPUT_IMAGE_DIR, filename))
    shutil.copy(src_xml, os.path.join(OUTPUT_ANNOTATION_DIR, xml_name))

    copied_images += 1


print("\n========== FILTERING COMPLETE ==========\n")

print(f"Total images scanned:      {total_images}")
print(f"Images kept (image + XML): {copied_images}")
print(f"Skipped (wrong class):     {total_images - copied_images - missing_xml}")
print(f"Skipped (missing XML):     {missing_xml}")

print("\nFiltered dataset saved to:")
print("dataset/ip102_filtered/")