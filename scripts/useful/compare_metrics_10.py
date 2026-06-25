import os
import matplotlib.pyplot as plt
from ultralytics import YOLO

MODEL_PATH = "runs/detect/train_final-5/weights/best.pt"

HR_DATA = "dataset/hr_eval.yaml"
LR_DATA = "dataset/lr_eval.yaml"
SR_DATA = "dataset/sr_eval.yaml"

SAVE_DIR = "new_comparison_final"
os.makedirs(SAVE_DIR, exist_ok=True)

COLORS = ["#2196F3", "#FF9800", "#4CAF50"]


def evaluate(name, data_path, run_name):
    model = YOLO(MODEL_PATH)
    results = model.val(
        data=data_path,
        imgsz=640,
        batch=16,
        device=0,
        project="runs/detect",
        name=run_name,
        exist_ok=True,
    )
    metrics = results.box
    return {
        "dataset":   name,
        "precision": float(metrics.p.mean()),
        "recall":    float(metrics.r.mean()),
        "map50":     float(metrics.map50),
        "map95":     float(metrics.map),
    }


def plot_metric(values, labels, title):
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=COLORS, width=0.5)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_xlabel("Image Type", fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"{title}.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    print("Evaluating HR...")
    hr = evaluate("HR", HR_DATA, "test_hr")

    print("Evaluating LR...")
    lr = evaluate("LR", LR_DATA, "test_lr")

    print("Evaluating SR...")
    sr = evaluate("SR", SR_DATA, "test_sr")

    labels = ["HR", "LR", "SR"]

    print("\n===== Evaluation Results =====")
    print(f"{'Dataset':<10} {'Precision':>10} {'Recall':>10} {'mAP50':>10} {'mAP50-95':>10}")
    for d in [hr, lr, sr]:
        print(
            f"{d['dataset']:<10} {d['precision']:>10.3f} {d['recall']:>10.3f}"
            f" {d['map50']:>10.3f} {d['map95']:>10.3f}"
        )

    metrics_to_plot = [
        ("precision", "Precision_Comparison"),
        ("recall",    "Recall_Comparison"),
        ("map50",     "mAP50_Comparison"),
        ("map95",     "mAP50-95_Comparison"),
    ]

    for key, title in metrics_to_plot:
        plot_metric([hr[key], lr[key], sr[key]], labels, title)

    # Combined 4-panel figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("HR vs LR vs SR  —  Detection Performance", fontsize=15, fontweight="bold")

    for ax, (key, title) in zip(axes.flatten(), metrics_to_plot):
        values = [hr[key], lr[key], sr[key]]
        bars = ax.bar(labels, values, color=COLORS, width=0.5)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold",
            )
        ax.set_title(title.replace("_", " "), fontsize=12, fontweight="bold")
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Score")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "Combined_Comparison.png"), dpi=150)
    plt.close()

    print(f"\nGraphs saved to {SAVE_DIR}/")
