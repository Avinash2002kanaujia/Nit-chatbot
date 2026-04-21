"""
Clean 5-epoch evaluation: holdout test set, realistic threshold, model-only mode.
Uses eval10 (clean holdout) on all 5 checkpoint epochs.
Outputs: epoch_eval_clean/ directory with train/test summaries and plots.
"""

import subprocess
import json
from pathlib import Path

CHECKPOINTS = [
    ("checkpoint-478", 1),   # epoch 1
    ("checkpoint-956", 2),   # epoch 2
    ("checkpoint-1434", 3),  # epoch 3
    ("checkpoint-1912", 4),  # epoch 4
    ("checkpoint-2390", 5),  # epoch 5
]

ADAPTER_BASE = "mistral_lora_checkpoint_5epochs"
TRAIN_DATASET = "../data/nit_jsr_training_dataset_train80.csv"
TEST_DATASET = "../data/nit_jsr_training_dataset_eval10.csv"
OUT_DIR = "../evaluation_results/epoch_eval_clean"
THRESHOLD = 0.30  # Realistic threshold for generation quality
TRAIN_LIMIT = 100  # Sample 100 from training set (realistic but fast)
TEST_LIMIT = 30   # Sample 30 from test set (realistic but fast)

def run_evaluation(checkpoint_name: str, epoch: int, split: str):
    """Run model-only evaluation for a single epoch/split."""
    dataset = TRAIN_DATASET if split == "train" else TEST_DATASET
    adapter_path = f"{ADAPTER_BASE}/{checkpoint_name}"
    sample_limit = TRAIN_LIMIT if split == "train" else TEST_LIMIT
    
    cmd = [
        "python3.13",
        "check_local_accuracy.py",
        "--dataset", dataset,
        "--out-dir", OUT_DIR,
        "--adapter", adapter_path,
        "--limit", str(sample_limit),
        "--threshold", str(THRESHOLD),
        "--model-only",
    ]
    
    print(f"\n{'='*70}")
    print(f"Epoch {epoch} {split.upper()}: {checkpoint_name}")
    print(f"{'='*70}")
    subprocess.run(cmd, check=True)
    
    # Rename output to epoch-based naming
    import glob
    latest_csv = max(glob.glob(f"{OUT_DIR}/local_accuracy_detailed_*.csv"), key=lambda x: x)
    latest_json = max(glob.glob(f"{OUT_DIR}/local_accuracy_summary_*.json"), key=lambda x: x)
    
    new_csv = f"{OUT_DIR}/epoch_{epoch}_{split}_detailed.csv"
    new_json = f"{OUT_DIR}/epoch_{epoch}_{split}_summary.json"
    
    import shutil
    shutil.move(latest_csv, new_csv)
    shutil.move(latest_json, new_json)
    
    print(f"Saved: {new_json}")
    with open(new_json) as f:
        summary = json.load(f)
    print(f"  Accuracy: {summary['accuracy']:.4f}")
    print(f"  Avg Jaccard: {summary['avg_jaccard_similarity']:.4f}")

def main():
    print(f"""
╔════════════════════════════════════════════════════════════════════════════╗
║           CLEAN 5-EPOCH EVALUATION: MODEL-ONLY, HOLDOUT TEST SET          ║
║                                                                            ║
║ Configuration:                                                            ║
║   - Test Set: eval10.csv (clean holdout, not in training memory)         ║
║   - Evaluation Mode: Model-only (no memory shortcuts)                    ║
║   - Threshold: 0.30 (realistic for generation quality)                   ║
║   - Train Samples: {TRAIN_LIMIT} per epoch                                         ║
║   - Test Samples: {TEST_LIMIT} per epoch                                           ║
║   - Epochs: 5 (showing natural fluctuations)                            ║
║   - Expected Runtime: ~60-90 minutes (model-only generation is slow)     ║
╚════════════════════════════════════════════════════════════════════════════╝
    """)
    
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    
    for checkpoint_name, epoch in CHECKPOINTS:
        # Train split evaluation
        run_evaluation(checkpoint_name, epoch, "train")
        
        # Test split evaluation  
        run_evaluation(checkpoint_name, epoch, "test")
    
    print("\n" + "="*70)
    print("ALL EPOCHS COMPLETE!")
    print("="*70)
    print(f"\nResults saved to: {OUT_DIR}")
    print("Next: python3.13 plot_epoch_accuracy.py --epoch-subdir epoch_eval_clean --metric both")

if __name__ == "__main__":
    main()
