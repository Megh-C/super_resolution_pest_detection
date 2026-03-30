import os
import shutil

VAL_DIR = "dataset/yolo_dataset2/images/val"

LR_SRC = "dataset/experiment2/lr"
SR_SRC = "dataset/experiment2/sr"

LR_DST = "dataset/experiment2/lr_val"
SR_DST = "dataset/experiment2/sr_val"

os.makedirs(LR_DST, exist_ok=True)
os.makedirs(SR_DST, exist_ok=True)

val_images = os.listdir(VAL_DIR)

for img in val_images:

    lr_img = os.path.join(LR_SRC, img)
    sr_img = os.path.join(SR_SRC, img)

    if os.path.exists(lr_img):
        shutil.copy(lr_img, os.path.join(LR_DST, img))

    if os.path.exists(sr_img):
        shutil.copy(sr_img, os.path.join(SR_DST, img))

print("LR_val and SR_val created successfully.")