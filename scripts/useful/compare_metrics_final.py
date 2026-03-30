import matplotlib.pyplot as plt
from ultralytics import YOLO


MODEL_PATH = "runs/detect/train5/weights/best.pt"

HR_DATA = "dataset/hr_eval.yaml"
LR_DATA = "dataset/lr_eval.yaml"
SR_DATA = "dataset/sr_eval.yaml"


def evaluate(name, data_path):

    model = YOLO(MODEL_PATH)

    results = model.val(
        data=data_path,
        imgsz=640,
        batch=16,
        device=0
    )

    metrics = results.box

    return {
    "dataset": name,
    "precision": metrics.p.mean(),
    "recall": metrics.r.mean(),
    "map50": metrics.map50,
    "map95": metrics.map
}


if __name__ == "__main__":

    hr = evaluate("HR", HR_DATA)
    lr = evaluate("LR", LR_DATA)
    sr = evaluate("SR", SR_DATA)

    datasets = [hr, lr, sr]

    print("\n===== Evaluation Results =====\n")

    for d in datasets:
        print(
            d["dataset"],
            "Precision:", round(float(d["precision"]), 3),
            "Recall:", round(float(d["recall"]), 3),
            "mAP50:", round(float(d["map50"]), 3),
            "mAP50-95:", round(float(d["map95"]), 3),
        )


    labels = ["HR", "LR", "SR"]

    precision = [hr["precision"], lr["precision"], sr["precision"]]
    recall = [hr["recall"], lr["recall"], sr["recall"]]
    map50 = [hr["map50"], lr["map50"], sr["map50"]]
    map95 = [hr["map95"], lr["map95"], sr["map95"]]


    def plot(values, title):

        plt.figure()
        plt.bar(labels, values)
        plt.title(title)
        plt.ylim(0, 1)
        plt.ylabel("Score")
        plt.savefig(f"{title}.png")


    plot(precision, "Precision_Comparison")
    plot(recall, "Recall_Comparison")
    plot(map50, "mAP50_Comparison")
    plot(map95, "mAP50-95_Comparison")

    print("\nGraphs saved in project directory.")