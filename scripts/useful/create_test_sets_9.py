import os
import shutil

VAL_IMAGES = "dataset/yolo_dataset/images/val"
VAL_LABELS = "dataset/yolo_dataset/labels/val"

LR_SRC = "dataset/experiment/lr"
SR_SRC = "dataset/experiment/sr"

LR_IMG_DST = "dataset/test_sets/lr/images"
LR_LBL_DST = "dataset/test_sets/lr/labels"
SR_IMG_DST = "dataset/test_sets/sr/images"
SR_LBL_DST = "dataset/test_sets/sr/labels"

for d in [LR_IMG_DST, LR_LBL_DST, SR_IMG_DST, SR_LBL_DST]:
    os.makedirs(d, exist_ok=True)

val_images = os.listdir(VAL_IMAGES)
print(f"Val images found: {len(val_images)}")

lr_found = lr_labels = sr_found = sr_labels = 0

for img in val_images:
    stem = os.path.splitext(img)[0]
    label_file = stem + ".txt"
    label_src = os.path.join(VAL_LABELS, label_file)

    lr_img_src = os.path.join(LR_SRC, img)
    if os.path.exists(lr_img_src):
        shutil.copy(lr_img_src, os.path.join(LR_IMG_DST, img))
        lr_found += 1
        if os.path.exists(label_src):
            shutil.copy(label_src, os.path.join(LR_LBL_DST, label_file))
            lr_labels += 1

    sr_img_src = os.path.join(SR_SRC, img)
    if os.path.exists(sr_img_src):
        shutil.copy(sr_img_src, os.path.join(SR_IMG_DST, img))
        sr_found += 1
        if os.path.exists(label_src):
            shutil.copy(label_src, os.path.join(SR_LBL_DST, label_file))
            sr_labels += 1

print(f"LR test set: {lr_found} images, {lr_labels} labels")
print(f"SR test set: {sr_found} images, {sr_labels} labels")
print("HR test set: uses dataset/yolo_dataset/images/val directly (no copy needed)")
print("Done.")
