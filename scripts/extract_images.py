import os
import shutil

SOURCE_DIR = "pest_dataset/classification"
TARGET_DIR = "dataset/raw_hr"

os.makedirs(TARGET_DIR, exist_ok=True)

count = 0

for split in ["train", "test", "val"]:

    split_path = os.path.join(SOURCE_DIR, split)

    for pest_class in os.listdir(split_path):

        class_path = os.path.join(split_path, pest_class)

        if not os.path.isdir(class_path):
            continue

        for img in os.listdir(class_path):

            src = os.path.join(class_path, img)

            new_name = f"{pest_class}_{count}.jpg"
            dst = os.path.join(TARGET_DIR, new_name)

            shutil.copy(src, dst)

            count += 1

print("Images extracted:", count)