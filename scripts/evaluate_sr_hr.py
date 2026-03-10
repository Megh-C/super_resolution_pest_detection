import os
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

HR_FOLDER = "dataset/test_hr"
SR_FOLDER = "dataset/test_sr"

psnr_scores = []
ssim_scores = []

sr_images = os.listdir(SR_FOLDER)

print("Evaluating", len(sr_images), "images")

for img_name in tqdm(sr_images):

    # remove ESRGAN suffix "_out"
    base_name = img_name.replace("_out", "")
    base_name = os.path.splitext(base_name)[0] + ".jpg"

    hr_path = os.path.join(HR_FOLDER, base_name)
    sr_path = os.path.join(SR_FOLDER, img_name)

    if not os.path.exists(hr_path):
        continue

    hr = cv2.imread(hr_path)
    sr = cv2.imread(sr_path)

    if hr is None or sr is None:
        continue

    # resize HR to match SR resolution
    hr = cv2.resize(hr, (sr.shape[1], sr.shape[0]))

    psnr_val = psnr(hr, sr)
    ssim_val = ssim(hr, sr, channel_axis=2)

    psnr_scores.append(psnr_val)
    ssim_scores.append(ssim_val)

avg_psnr = np.mean(psnr_scores)
avg_ssim = np.mean(ssim_scores)

print("\nResults")
print("Images evaluated:", len(psnr_scores))
print("Average PSNR:", avg_psnr)
print("Average SSIM:", avg_ssim)