import os
import random
import shutil

SOURCE = "dataset/raw_hr"
TRAIN_DIR = "dataset/train_hr"
TEST_DIR = "dataset/test_hr"

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)

images = os.listdir(SOURCE)

random.seed(42)
random.shuffle(images)

split_index = int(0.8 * len(images))

train_images = images[:split_index]
test_images = images[split_index:]

for img in train_images:
    src = os.path.join(SOURCE, img)
    dst = os.path.join(TRAIN_DIR, img)
    shutil.copy(src, dst)

for img in test_images:
    src = os.path.join(SOURCE, img)
    dst = os.path.join(TEST_DIR, img)
    shutil.copy(src, dst)

print("Train images:", len(train_images))
print("Test images:", len(test_images))