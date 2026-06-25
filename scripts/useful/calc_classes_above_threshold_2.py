"""
Goal:
Determine how many classes have >= threshold number of images.
Reads from the CSV produced by count_image_per_class1.py.
"""

import csv

# =============================
CSV_PATH = "scripts/useful/ip102_class_distribution.csv"
THRESHOLD = 200
# =============================

class_counts = {}

with open(CSV_PATH, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        class_counts[row["class_id"]] = int(row["num_images"])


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
