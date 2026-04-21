import json
import re
import argparse
from pathlib import Path

import matplotlib.pyplot as plt


def load_summary(summary_path: Path) -> dict:
    with summary_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_epoch_series(eval_dir: Path, split: str, epoch_subdir: str, metric: str):
    """Load epoch->metric mapping from summary files."""
    source_dir = eval_dir / epoch_subdir
    pattern = re.compile(rf"^epoch_(\d+)_{split}_summary\.json$")

    records = []
    thresholds = []
    for path in sorted(source_dir.glob(f"epoch_*_{split}_summary.json")):
        match = pattern.match(path.name)
        if not match:
            continue
        epoch = int(match.group(1))
        payload = load_summary(path)
        value = payload.get(metric)
        if value is None:
            raise KeyError(f"Metric '{metric}' not found in {path}")
        records.append((epoch, float(value) * 100.0))
        thr = payload.get("correct_threshold")
        if thr is not None:
            thresholds.append(float(thr))

    if not records:
        raise FileNotFoundError(
            f"No summary files found for split '{split}' under {source_dir}"
        )

    records.sort(key=lambda item: item[0])
    epochs = [epoch for epoch, _ in records]
    values = [acc for _, acc in records]
    threshold = thresholds[0] if thresholds and all(t == thresholds[0] for t in thresholds) else None
    return epochs, values, threshold


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot epoch-wise train/test accuracies")
    parser.add_argument(
        "--epoch-subdir",
        default="epoch_eval_5",
        help="Subdirectory under evaluation_results containing epoch summary JSON files",
    )
    parser.add_argument(
        "--output-prefix",
        default="",
        help="Prefix for output plot filenames (e.g., model_only_)",
    )
    parser.add_argument(
        "--metric",
        choices=["accuracy", "avg_jaccard_similarity", "both"],
        default="both",
        help="Metric to plot from summary files (default: both)",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    eval_dir = root / "evaluation_results"

    metrics = ["accuracy", "avg_jaccard_similarity"] if args.metric == "both" else [args.metric]

    for metric in metrics:
        train_epochs, train_values, train_threshold = load_epoch_series(eval_dir, "train", args.epoch_subdir, metric)
        test_epochs, test_values, test_threshold = load_epoch_series(eval_dir, "test", args.epoch_subdir, metric)

        train_map = dict(zip(train_epochs, train_values))
        test_map = dict(zip(test_epochs, test_values))
        common_epochs = sorted(set(train_epochs) & set(test_epochs))
        if not common_epochs:
            raise ValueError(
                f"No overlapping epochs between train ({train_epochs}) and test ({test_epochs}) summaries"
            )
        if train_epochs != test_epochs:
            print(
                "Warning: epoch mismatch detected; plotting only common epochs: "
                f"{common_epochs}"
            )

        epochs = common_epochs
        train_values = [train_map[e] for e in epochs]
        test_values = [test_map[e] for e in epochs]
        metric_label = "Accuracy" if metric == "accuracy" else "Average Jaccard Similarity"
        suffix = "accuracy" if metric == "accuracy" else "avg_jaccard"
        threshold_text = ""
        if metric == "accuracy":
            threshold = train_threshold if train_threshold is not None else test_threshold
            threshold_text = f" (Threshold={threshold:.2f})" if threshold is not None else ""

        # Training metric vs epochs
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, train_values, marker="o", linewidth=2, color="#1f77b4")
        plt.title(f"Training {metric_label} vs Epochs{threshold_text}")
        plt.xlabel("Epoch")
        plt.ylabel(f"Training {metric_label} (%)")
        plt.xticks(epochs)
        plt.grid(True, linestyle="--", alpha=0.4)
        for x, y in zip(epochs, train_values):
            plt.text(x, y + 0.05, f"{y:.2f}%", ha="center", fontsize=9)
        train_plot = eval_dir / f"{args.output_prefix}epoch_vs_training_{suffix}.png"
        plt.tight_layout()
        plt.savefig(train_plot, dpi=200)
        plt.close()

        # Testing metric vs epochs
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, test_values, marker="o", linewidth=2, color="#d62728")
        plt.title(f"Testing {metric_label} vs Epochs{threshold_text}")
        plt.xlabel("Epoch")
        plt.ylabel(f"Testing {metric_label} (%)")
        plt.xticks(epochs)
        plt.grid(True, linestyle="--", alpha=0.4)
        for x, y in zip(epochs, test_values):
            plt.text(x, y + 0.05, f"{y:.2f}%", ha="center", fontsize=9)
        test_plot = eval_dir / f"{args.output_prefix}epoch_vs_testing_{suffix}.png"
        plt.tight_layout()
        plt.savefig(test_plot, dpi=200)
        plt.close()

        # Combined plot for quick comparison
        plt.figure(figsize=(9, 5))
        plt.plot(epochs, train_values, marker="o", linewidth=2, label=f"Training {metric_label}", color="#1f77b4")
        plt.plot(epochs, test_values, marker="o", linewidth=2, label=f"Testing {metric_label}", color="#d62728")
        plt.title(f"Epoch-wise {metric_label} Comparison{threshold_text}")
        plt.xlabel("Epoch")
        plt.ylabel(f"{metric_label} (%)")
        plt.xticks(epochs)
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.legend()
        combined_plot = eval_dir / f"{args.output_prefix}epoch_vs_{suffix}_comparison.png"
        plt.tight_layout()
        plt.savefig(combined_plot, dpi=200)
        plt.close()

        print(f"\nSaved {metric} plots:")
        print(f" - {train_plot}")
        print(f" - {test_plot}")
        print(f" - {combined_plot}")
        print("Data points used:")
        for ep, tr, te in zip(epochs, train_values, test_values):
            print(f" Epoch {ep}: train={tr:.2f}% | test={te:.2f}%")


if __name__ == "__main__":
    main()
