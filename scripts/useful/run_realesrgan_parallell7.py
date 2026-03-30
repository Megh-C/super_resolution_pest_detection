import os
import cv2
import torch
from tqdm import tqdm
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

# -------- Paths -------- #

INPUT_DIR = "dataset/experiment2/remaining_lr"
OUTPUT_DIR = "dataset/experiment2/remaining_sr"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------- Load Model -------- #

model = RRDBNet(
    num_in_ch=3,
    num_out_ch=3,
    num_feat=64,
    num_block=23,
    num_grow_ch=32,
    scale=4
)

upsampler = RealESRGANer(
    scale=4,
    model_path="models/Real-ESRGAN/weights/RealESRGAN_x4plus.pth",
    model=model,
    tile=512,           # important for large images
    tile_pad=10,
    pre_pad=0,
    half=True,          # FP16 for faster GPU
    gpu_id=0
)

# -------- Process Images -------- #

images = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith((".jpg", ".png", ".jpeg"))]

for img_name in tqdm(images):

    input_path = os.path.join(INPUT_DIR, img_name)
    output_path = os.path.join(OUTPUT_DIR, img_name)

    try:
        img = cv2.imread(input_path)

        if img is None:
            print("Skipping corrupt:", img_name)
            continue

        output, _ = upsampler.enhance(img, outscale=4)

        cv2.imwrite(output_path, output)

    except Exception as e:
        print(f"Failed {img_name}: {e}")
        continue

print("Super resolution generation complete.")