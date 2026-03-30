"""
Goal:
Determine how many classes have >= threshold number of images.

Filename format:
IPxxxYYYYYYY.jpg

xxx = class ID
"""

import os
from collections import defaultdict

# =============================
IMAGE_DIR = "dataset/ip102_detection/images"
THRESHOLD = 200
# =============================

class_counts = defaultdict(int)

# Count images per class
for filename in os.listdir(IMAGE_DIR):

    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    if not filename.startswith("IP"):
        continue

    class_id = filename[2:5]

    class_counts[class_id] += 1


# Split classes by threshold
above_threshold = []
below_threshold = []

for class_id, count in class_counts.items():

    if count >= THRESHOLD:
        above_threshold.append((class_id, count))
    else:
        below_threshold.append((class_id, count))


# Sort for readability
above_threshold.sort(key=lambda x: int(x[0]))
below_threshold.sort(key=lambda x: int(x[0]))


print("\n========= DATASET ANALYSIS =========\n")

print(f"Total Classes Found: {len(class_counts)}")
print(f"Classes >= {THRESHOLD}: {len(above_threshold)}")
print(f"Classes < {THRESHOLD}: {len(below_threshold)}\n")

print("Classes ABOVE threshold:\n")

for c, count in above_threshold:
    print(f"Class {c} : {count} images")

print("\nClasses BELOW threshold:\n")

for c, count in below_threshold:
    print(f"Class {c} : {count} images")
