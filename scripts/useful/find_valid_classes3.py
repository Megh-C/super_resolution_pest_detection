"""
Goal:
Find classes with >= threshold images and save them.

Filename format:
IPxxxYYYYYYY.jpg

xxx = class ID
"""

import os
from collections import defaultdict

# ======================
IMAGE_DIR = "dataset/ip102_detection/images"
THRESHOLD = 200
OUTPUT_FILE = "scripts/useful/valid_classes.txt"
# ======================

class_counts = defaultdict(int)

# Count images per class
for filename in os.listdir(IMAGE_DIR):

    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    if not filename.startswith("IP"):
        continue

    class_id = filename[2:5]

    class_counts[class_id] += 1


# Find valid classes
valid_classes = []

for class_id, count in class_counts.items():

    if count >= THRESHOLD:
        valid_classes.append(class_id)


valid_classes.sort(key=int)


# Save valid classes
with open(OUTPUT_FILE, "w") as f:

    for c in valid_classes:
        f.write(c + "\n")


print("\n========== RESULTS ==========\n")

print(f"Total classes found: {len(class_counts)}")
print(f"Classes >= {THRESHOLD}: {len(valid_classes)}")

print("\nValid Classes:\n")

for c in valid_classes:
    print(c)

print(f"\nSaved to: {OUTPUT_FILE}")