import os
import numpy as np

GT_DIR = "dataset/yolo_dataset/labels/val"

HR_PRED = "runs/detect/runs/eval/hr/labels"
LR_PRED = "runs/detect/runs/eval/lr/labels"
SR_PRED = "runs/detect/runs/eval/sr/labels"


def load_labels(folder):
    data = {}

    for file in os.listdir(folder):
        if not file.endswith(".txt"):
            continue

        path = os.path.join(folder, file)

        boxes = []

        with open(path) as f:
            for line in f:
                vals = list(map(float, line.strip().split()))
                cls = int(vals[0])
                x,y,w,h = vals[1:5]
                boxes.append([cls,x,y,w,h])

        data[file] = boxes

    return data


def iou(box1, box2):

    x1,y1,w1,h1 = box1
    x2,y2,w2,h2 = box2

    x1_min = x1 - w1/2
    x1_max = x1 + w1/2
    y1_min = y1 - h1/2
    y1_max = y1 + h1/2

    x2_min = x2 - w2/2
    x2_max = x2 + w2/2
    y2_min = y2 - h2/2
    y2_max = y2 + h2/2

    inter_x1 = max(x1_min, x2_min)
    inter_y1 = max(y1_min, y2_min)
    inter_x2 = min(x1_max, x2_max)
    inter_y2 = min(y1_max, y2_max)

    if inter_x2 < inter_x1 or inter_y2 < inter_y1:
        return 0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)

    area1 = w1*h1
    area2 = w2*h2

    union = area1 + area2 - inter_area

    return inter_area / union


def evaluate(pred_dir):

    gt = load_labels(GT_DIR)
    pred = load_labels(pred_dir)

    TP = 0
    FP = 0
    FN = 0

    for img in gt:

        gt_boxes = gt.get(img, [])
        pred_boxes = pred.get(img, [])

        matched = set()

        for p in pred_boxes:

            found = False

            for i,g in enumerate(gt_boxes):

                if i in matched:
                    continue

                if p[0] == g[0] and iou(p[1:], g[1:]) > 0.5:

                    TP += 1
                    matched.add(i)
                    found = True
                    break

            if not found:
                FP += 1

        FN += len(gt_boxes) - len(matched)

    precision = TP/(TP+FP+1e-6)
    recall = TP/(TP+FN+1e-6)

    return precision, recall


hr_p, hr_r = evaluate(HR_PRED)
lr_p, lr_r = evaluate(LR_PRED)
sr_p, sr_r = evaluate(SR_PRED)

print("\nRESULTS\n")

print("HR")
print("Precision:",hr_p)
print("Recall:",hr_r)

print("\nLR")
print("Precision:",lr_p)
print("Recall:",lr_r)

print("\nSR")
print("Precision:",sr_p)
print("Recall:",sr_r)