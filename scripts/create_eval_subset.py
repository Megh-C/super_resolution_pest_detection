import os
import shutil

SR_DIR = "dataset/experiment/SR"
HR_DIR = "dataset/experiment/HR"
LR_DIR = "dataset/experiment/LR"

OUT_DIR = "dataset/experiment/eval"

HR_OUT = os.path.join(OUT_DIR, "HR")
LR_OUT = os.path.join(OUT_DIR, "LR")
SR_OUT = os.path.join(OUT_DIR, "SR")

os.makedirs(HR_OUT, exist_ok=True)
os.makedirs(LR_OUT, exist_ok=True)
os.makedirs(SR_OUT, exist_ok=True)

sr_images = sorted(os.listdir(SR_DIR))

count = 0

for img in sr_images:

    # SR filenames sometimes contain suffix like _out
    base = img.replace("_out", "")

    sr_path = os.path.join(SR_DIR, img)
    hr_path = os.path.join(HR_DIR, base)
    lr_path = os.path.join(LR_DIR, base)

    if os.path.exists(hr_path) and os.path.exists(lr_path):

        shutil.copy(hr_path, os.path.join(HR_OUT, base))
        shutil.copy(lr_path, os.path.join(LR_OUT, base))
        shutil.copy(sr_path, os.path.join(SR_OUT, base))

        count += 1

print("Copied images:", count)