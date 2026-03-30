"""
Goal:
Count number of images per class in the IP102 test images folder.

Filename format:
IPxxxYYYYYYY.jpg

Where:
xxx = class ID (first 3 digits after 'IP')

Example:
IP001000123.jpg -> class 001
"""

import os
from collections import defaultdict
import csv

# ===== CHANGE THIS PATH =====
IMAGE_DIR = "dataset/ip102_detection/images"

# ============================

class_counts = defaultdict(int)

for filename in os.listdir(IMAGE_DIR):

    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    if not filename.startswith("IP"):
        continue

    class_id = filename[2:5]  # first 3 digits after IP

    class_counts[class_id] += 1


# Sort classes numerically
sorted_classes = sorted(class_counts.items(), key=lambda x: int(x[0]))

print("\nClass Distribution:\n")

for class_id, count in sorted_classes:
    print(f"Class {class_id} : {count} images")


# Save CSV for later analysis
csv_path = "scripts/useful/ip102_class_distribution.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["class_id", "num_images"])

    for class_id, count in sorted_classes:
        writer.writerow([class_id, count])

print(f"\nCSV saved to: {csv_path}")