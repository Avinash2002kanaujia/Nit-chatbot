import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def read_summary(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_lang_breakdown(detailed_csv: Path):
    if not detailed_csv.exists():
        return {"all": {"correct": 0, "total": 0, "accuracy": 0.0}}

    with detailed_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return {"all": {"correct": 0, "total": 0, "accuracy": 0.0}}

    has_language = "Language" in rows[0]
    buckets = {}

    for row in rows:
        lang = row.get("Language", "all") if has_language else "all"
        buckets.setdefault(lang, {"correct": 0, "total": 0})
        buckets[lang]["total"] += 1
        buckets[lang]["correct"] += int(row.get("Correct", 0) or 0)

    for lang, stats in buckets.items():
        total = stats["total"]
        stats["accuracy"] = (stats["correct"] / total) if total else 0.0

    return buckets


def main():
    parser = argparse.ArgumentParser(description="Generate performance graphs for chatbot evaluation")
    parser.add_argument("--baseline-summary", required=True)
    parser.add_argument("--phase1-summary", required=True)
    parser.add_argument("--phase2-summary", required=True)
    parser.add_argument("--phase2-multilingual-summary", default="")
    parser.add_argument("--phase3-summary", default="")
    parser.add_argument("--phase3-multilingual-summary", default="")
    parser.add_argument("--out-dir", default="../evaluation_results/graphs")
    args = parser.parse_args()

    baseline = read_summary(Path(args.baseline_summary))
    phase1 = read_summary(Path(args.phase1_summary))
    phase2 = read_summary(Path(args.phase2_summary))
    phase3 = read_summary(Path(args.phase3_summary)) if args.phase3_summary else None

    multi_summary = None
    if args.phase3_multilingual_summary:
        multi_summary = read_summary(Path(args.phase3_multilingual_summary))
    elif args.phase2_multilingual_summary:
        multi_summary = read_summary(Path(args.phase2_multilingual_summary))

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Graph 1: overall accuracy progression.
    stages = [
        ("Baseline", baseline),
        ("Phase-1", phase1),
        ("Phase-2", phase2),
    ]
    if phase3 is not None:
        stages.append(("Phase-3", phase3))

    stage_names = [name for name, _ in stages]
    stage_acc = [float(payload.get("accuracy", 0.0)) * 100.0 for _, payload in stages]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(stage_names, stage_acc, color=["#c0392b", "#2980b9", "#27ae60"])
    plt.axhline(92, color="#8e44ad", linestyle="--", linewidth=1.5, label="Target Lower (92%)")
    plt.axhline(94, color="#8e44ad", linestyle=":", linewidth=1.5, label="Target Upper (94%)")
    plt.ylim(0, 100)
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy Progression Across Improvement Phases")
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.legend(loc="lower right")
    for bar, val in zip(bars, stage_acc):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.2f}%", ha="center", fontsize=10)
    progression_path = out_dir / "accuracy_progression.png"
    plt.tight_layout()
    plt.savefig(progression_path, dpi=220)
    plt.close()

    lang_path = None
    lang_breakdown = {}
    if multi_summary is not None:
        # Graph 2: multilingual language breakdown.
        multi_details = Path(multi_summary.get("detailed_csv", ""))
        lang_breakdown = compute_lang_breakdown(multi_details)
        langs = sorted(lang_breakdown.keys())
        lang_acc = [lang_breakdown[lang]["accuracy"] * 100.0 for lang in langs]

        plt.figure(figsize=(9, 5))
        bars = plt.bar(langs, lang_acc, color="#16a085")
        plt.ylim(0, 100)
        plt.ylabel("Accuracy (%)")
        plt.title("Multilingual Accuracy by Language")
        plt.grid(axis="y", linestyle="--", alpha=0.3)
        for bar, val in zip(bars, lang_acc):
            plt.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.2f}%", ha="center", fontsize=10)
        lang_path = out_dir / "multilingual_language_breakdown.png"
        plt.tight_layout()
        plt.savefig(lang_path, dpi=220)
        plt.close()

    # Graph 3: runtime comparison.
    runtime_entries = [(name, payload) for name, payload in stages]
    if multi_summary is not None:
        runtime_entries.append(("Multilingual", multi_summary))

    runtime_names = [name for name, _ in runtime_entries]
    runtime_vals = [float(payload.get("runtime_seconds", 0.0)) for _, payload in runtime_entries]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(runtime_names, runtime_vals, color=["#7f8c8d", "#3498db", "#2ecc71", "#f39c12"])
    plt.ylabel("Runtime (seconds)")
    plt.title("Evaluation Runtime Comparison")
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    for bar, val in zip(bars, runtime_vals):
        plt.text(bar.get_x() + bar.get_width() / 2, val + max(runtime_vals) * 0.015, f"{val:.1f}s", ha="center", fontsize=10)
    runtime_path = out_dir / "runtime_comparison.png"
    plt.tight_layout()
    plt.savefig(runtime_path, dpi=220)
    plt.close()

    report = {
        "progression_graph": str(progression_path),
        "language_breakdown_graph": str(lang_path) if lang_path else "",
        "runtime_graph": str(runtime_path),
        "stages": {name.lower().replace("-", "_"): round(val, 3) for name, val in zip(stage_names, stage_acc)},
        "multilingual_languages": {k: round(v["accuracy"] * 100.0, 3) for k, v in lang_breakdown.items()},
    }

    report_path = out_dir / "performance_graph_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Saved graphs:")
    print(f" - {progression_path}")
    if lang_path:
        print(f" - {lang_path}")
    print(f" - {runtime_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
