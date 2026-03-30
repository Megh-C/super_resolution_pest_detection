import os
import cv2

HR_DIR = "dataset/experiment2/hr"
LR_DIR = "dataset/experiment2/lr"
SR_DIR = "dataset/experiment2/sr"

images = os.listdir(HR_DIR)[:10]  # check first 10 images

for img in images:
    hr = cv2.imread(os.path.join(HR_DIR, img))
    lr = cv2.imread(os.path.join(LR_DIR, img))
    sr = cv2.imread(os.path.join(SR_DIR, img))

    print(f"\nImage: {img}")
    print("HR:", hr.shape[:2])
    print("LR:", lr.shape[:2])
    print("SR:", sr.shape[:2])