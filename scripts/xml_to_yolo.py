import os
import xml.etree.ElementTree as ET
import random
import shutil

IMAGE_DIR = "dataset/yolo_dataset/images"
ANNOT_DIR = "dataset/yolo_dataset/annotations"

YOLO_ROOT = "dataset/yolo_dataset"

TRAIN_IMG = f"{YOLO_ROOT}/images/train"
VAL_IMG = f"{YOLO_ROOT}/images/val"

TRAIN_LBL = f"{YOLO_ROOT}/labels/train"
VAL_LBL = f"{YOLO_ROOT}/labels/val"

split_ratio = 0.8

os.makedirs(TRAIN_IMG, exist_ok=True)
os.makedirs(VAL_IMG, exist_ok=True)
os.makedirs(TRAIN_LBL, exist_ok=True)
os.makedirs(VAL_LBL, exist_ok=True)

images = [f for f in os.listdir(IMAGE_DIR) if f.endswith(".jpg")]

random.shuffle(images)

split_index = int(len(images) * split_ratio)

train_images = images[:split_index]
val_images = images[split_index:]


def convert_annotation(img_name, label_folder):

    xml_file = os.path.join(ANNOT_DIR, img_name.replace(".jpg", ".xml"))

    if not os.path.exists(xml_file):
        return

    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
    except:
        return

    size = root.find("size")

    w = int(size.find("width").text)
    h = int(size.find("height").text)

    label_path = os.path.join(label_folder, img_name.replace(".jpg", ".txt"))

    with open(label_path, "w") as f:

        for obj in root.findall("object"):

            # class from filename (IPCCCxxxxx.jpg)
            cls = int(img_name[2:5])

            xmlbox = obj.find("bndbox")

            xmin = float(xmlbox.find("xmin").text)
            ymin = float(xmlbox.find("ymin").text)
            xmax = float(xmlbox.find("xmax").text)
            ymax = float(xmlbox.find("ymax").text)

            x_center = ((xmin + xmax) / 2) / w
            y_center = ((ymin + ymax) / 2) / h

            box_w = (xmax - xmin) / w
            box_h = (ymax - ymin) / h

            f.write(f"{cls} {x_center} {y_center} {box_w} {box_h}\n")


for img in train_images:

    xml_file = os.path.join(ANNOT_DIR, img.replace(".jpg", ".xml"))

    if not os.path.exists(xml_file):
        continue

    shutil.copy(os.path.join(IMAGE_DIR, img), os.path.join(TRAIN_IMG, img))

    convert_annotation(img, TRAIN_LBL)


for img in val_images:

    xml_file = os.path.join(ANNOT_DIR, img.replace(".jpg", ".xml"))

    if not os.path.exists(xml_file):
        continue

    shutil.copy(os.path.join(IMAGE_DIR, img), os.path.join(VAL_IMG, img))

    convert_annotation(img, VAL_LBL)

print("Dataset conversion complete")