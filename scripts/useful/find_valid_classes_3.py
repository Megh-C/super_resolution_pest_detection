"""
Goal:
Find classes with >= threshold images and save them to valid_classes.txt.
Reads from the CSV produced by count_image_per_class1.py.
"""

import csv

# ======================
CSV_PATH = "scripts/useful/ip102_class_distribution.csv"
THRESHOLD = 200
OUTPUT_FILE = "scripts/useful/valid_classes.txt"
# ======================

class_counts = {}

with open(CSV_PATH, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        class_counts[row["class_id"]] = int(row["num_images"])


# Find valid classes
valid_classes = [c for c, count in class_counts.items() if count >= THRESHOLD]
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