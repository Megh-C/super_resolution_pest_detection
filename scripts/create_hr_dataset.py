import os
import shutil

SRC = "dataset/yolo_dataset/images/val"
DST = "dataset/experiment/HR"

os.makedirs(DST, exist_ok=True)

for img in os.listdir(SRC):
    shutil.copy(os.path.join(SRC, img), os.path.join(DST, img))

print("HR dataset created")