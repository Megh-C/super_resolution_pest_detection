import os
import cv2
import random
import albumentations as A
from tqdm import tqdm

INPUT_DIR = "dataset/experiment2/hr"
OUTPUT_DIR = "dataset/experiment2/lr"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------- Degradation Pipelines -------- #

pipeline1 = A.Compose([
    A.GaussianBlur(blur_limit=(3,5), p=1),
    A.Downscale(scale_min=0.4, scale_max=0.6, p=1)
])

pipeline2 = A.Compose([
    A.GaussianBlur(blur_limit=(3,7), p=1),
    A.GaussNoise(var_limit=(10,50), p=1),
    A.Downscale(scale_min=0.3, scale_max=0.5, p=1)
])

pipeline3 = A.Compose([
    A.Downscale(scale_min=0.3, scale_max=0.5, p=1),
    A.ImageCompression(quality_lower=30, quality_upper=70, p=1)
])

pipeline4 = A.Compose([
    A.MotionBlur(blur_limit=7, p=1),
    A.GaussNoise(var_limit=(20,70), p=1),
    A.ImageCompression(quality_lower=20, quality_upper=60, p=1),
    A.Downscale(scale_min=0.25, scale_max=0.4, p=1)
])

pipelines = [pipeline1, pipeline2, pipeline3, pipeline4]

# -------- Degradation Function -------- #

def degrade_images():

    images = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith((".jpg",".png",".jpeg"))]

    for img in tqdm(images):

        path = os.path.join(INPUT_DIR, img)

        image = cv2.imread(path)

        if image is None:
            continue

        pipeline = random.choice(pipelines)

        degraded = pipeline(image=image)["image"]

        save_path = os.path.join(OUTPUT_DIR, img)

        cv2.imwrite(save_path, degraded)

    print("LR images generated successfully")


if __name__ == "__main__":
    degrade_images()