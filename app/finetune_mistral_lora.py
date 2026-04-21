"""
Fine-tune TinyLlama 1.1B with LoRA on NIT JSR Q&A pair benchmark
Outputs: saved adapter weights at mistral_lora_checkpoint/
"""

import argparse
import csv
import json
import os
import torch
import inspect
from pathlib import Path

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from config import Config

DEFAULT_BENCHMARK_CSV = "../data/nit_jsr_training_dataset.csv"
DEFAULT_TRAIN_SPLIT = 0.8


def infer_lora_target_modules(model):
    """Infer LoRA target modules for common CausalLM architectures."""
    found_suffixes = set()
    for module_name, _module in model.named_modules():
        suffix = module_name.split(".")[-1]
        found_suffixes.add(suffix)

    # LLaMA/TinyLLaMA/Mistral family.
    if "q_proj" in found_suffixes and "v_proj" in found_suffixes:
        return ["q_proj", "v_proj"]

    # GPT-2 family.
    if "c_attn" in found_suffixes and "c_proj" in found_suffixes:
        return ["c_attn", "c_proj"]
    if "c_attn" in found_suffixes:
        return ["c_attn"]

    # Some decoder architectures expose combined projection module.
    if "query_key_value" in found_suffixes:
        return ["query_key_value"]

    raise ValueError(
        "Could not infer LoRA target modules automatically. "
        f"Available module suffixes include: {sorted(list(found_suffixes))[:60]}"
    )


def load_benchmark_data(
    benchmark_csv: str,
    sample_limit: int = 200,
    train_split: float = DEFAULT_TRAIN_SPLIT,
):
    """Load NIT JSR Q&A pairs from benchmark dataset."""
    
    with open(benchmark_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    
    # Use a configurable sample cap for faster local runs.
    if sample_limit and sample_limit > 0:
        rows = rows[:sample_limit]

    if not 0.0 < train_split < 1.0:
        raise ValueError(f"train_split must be between 0 and 1 (exclusive). Got: {train_split}")

    split_idx = int(train_split * len(rows))
    # Guarantee both train and eval sets have at least one sample when possible.
    if len(rows) > 1:
        split_idx = max(1, min(split_idx, len(rows) - 1))

    train_rows = rows[:split_idx]
    eval_rows = rows[split_idx:]
    
    return train_rows, eval_rows


def create_datasets(train_rows, eval_rows, tokenizer, max_length=512):
    """Format Q&A pairs and create HF datasets."""
    
    def format_example(row):
        # Format: [INST] question [/INST] answer
        ground_truth = row.get('Ground Truth', '') or row.get('Ground_Truth', '')
        prompt = f"[INST] {row['Query']} [/INST] {ground_truth}"
        return {"text": prompt}
    
    train_texts = [format_example(row)["text"] for row in train_rows]
    eval_texts = [format_example(row)["text"] for row in eval_rows]
    
    def tokenize_fn(examples):
        tokens = tokenizer(
            examples["text"],
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors=None,
        )
        # Set labels to input_ids (standard for causal LM)
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens
    
    train_dataset = Dataset.from_dict({"text": train_texts})
    eval_dataset = Dataset.from_dict({"text": eval_texts})
    
    train_dataset = train_dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
    eval_dataset = eval_dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
    
    # Remove input_ids from eval dataset labels if needed
    train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    eval_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    
    return train_dataset, eval_dataset


def finetune_mistral(
    model_name: str = Config.HF_MODEL_ID,
    benchmark_csv: str = DEFAULT_BENCHMARK_CSV,
    output_dir: str = "mistral_lora_checkpoint",
    num_epochs: int = 3,
    per_device_batch_size: int = 1,
    sample_limit: int = 200,
    train_split: float = DEFAULT_TRAIN_SPLIT,
    save_total_limit: int = 2,
    learning_rate: float = 2e-4,
    gradient_accumulation_steps: int = 8,
    warmup_ratio: float = 0.03,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    eval_strategy: str = "epoch",
    logging_steps: int = 10,
    lr_scheduler_type: str = "cosine",
    seed: int = 42,
    sequence_length: int = 512,
):
    """Fine-tune Mistral 7B with LoRA on benchmark dataset."""
    
    print("""
╔════════════════════════════════════════════════════════════════╗
║     🚀 Fine-tuning TinyLlama 1.1B with LoRA on NIT JSR Q&A    ║
╚════════════════════════════════════════════════════════════════╝
    """)
    
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print("✅ Using GPU (faster training)")
        print("   Expected time: 3-8 minutes\n")
        torch_dtype = torch.float16
    elif device == "mps":
        print("✅ Using Apple MPS (faster training)")
        print("   Expected time: 20-60 minutes depending on sample size\n")
        torch_dtype = torch.float16
    else:
        print("⚠️  Using CPU (slow). GPU recommended.")
        print("   Expected time: 15-30 minutes\n")
        torch_dtype = torch.float32
    
    print("1️⃣  Loading TinyLlama 1.1B...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, 
        trust_remote_code=True,
        cache_dir="./huggingface_cache",
    )
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load model with optimized settings
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        cache_dir="./huggingface_cache",
    )
    # Move model to device
    model = model.to(device)
    print(f"   ✅ Loaded {model_name}\n")
    
    print("2️⃣  Loading training data...")
    benchmark_csv = Path(benchmark_csv)
    if not benchmark_csv.is_absolute():
        benchmark_csv = (Path(__file__).parent / benchmark_csv).resolve()
    train_data, eval_data = load_benchmark_data(
        str(benchmark_csv),
        sample_limit=sample_limit,
        train_split=train_split,
    )
    train_dataset, eval_dataset = create_datasets(
        train_data,
        eval_data,
        tokenizer,
        max_length=sequence_length,
    )
    print(f"   ✅ Dataset: {benchmark_csv}")
    print(f"   ✅ Train/Eval split: {train_split:.0%}/{(1 - train_split):.0%}")
    print(f"   ✅ Train samples: {len(train_dataset)}")
    print(f"   ✅ Eval samples: {len(eval_dataset)}\n")
    
    print("3️⃣  Setting up LoRA adapter...")
    target_modules = infer_lora_target_modules(model)
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   ✅ LoRA target modules: {target_modules}")
    print(f"   ✅ Trainable params: {trainable_params:,} / {total_params:,}")
    print(f"   ✅ Trainable %: {100 * trainable_params / total_params:.2f}%\n")
    
    print("4️⃣  Setting up training...")
    effective_batch_size = per_device_batch_size * max(1, gradient_accumulation_steps)
    training_kwargs = {
        "output_dir": output_dir,
        "num_train_epochs": num_epochs,
        "per_device_train_batch_size": per_device_batch_size,
        "per_device_eval_batch_size": 8,
        "learning_rate": learning_rate,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
        "logging_steps": logging_steps,
        "save_strategy": "epoch",
        "save_total_limit": save_total_limit,
        "lr_scheduler_type": lr_scheduler_type,
        "fp16": (device == "cuda"),
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "max_grad_norm": max_grad_norm,
        "load_best_model_at_end": eval_strategy != "no",
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "seed": seed,
        "data_seed": seed,
        "report_to": [],
    }
    arg_params = inspect.signature(TrainingArguments.__init__).parameters
    if "evaluation_strategy" in arg_params:
        training_kwargs["evaluation_strategy"] = eval_strategy
    else:
        training_kwargs["eval_strategy"] = eval_strategy

    if "gradient_checkpointing" in arg_params:
        training_kwargs["gradient_checkpointing"] = True

    training_args = TrainingArguments(**training_kwargs)
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    print("   ✅ Trainer ready\n")
    
    print("5️⃣  Starting fine-tuning...")
    print(
        f"   Epochs: {num_epochs} | Batch size: {per_device_batch_size} | "
        f"Effective batch: {effective_batch_size} | LR: {learning_rate}\n"
    )
    
    try:
        trainer.train()
        print("\n✅ Fine-tuning complete!")
        
        # Save final model
        trainer.model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(f"   Adapter saved: {output_dir}/")
        
        # Save summary
        summary = {
            "model": model_name,
            "benchmark_csv": str(benchmark_csv),
            "sample_limit": sample_limit,
            "train_split": train_split,
            "epochs": num_epochs,
            "batch_size": per_device_batch_size,
            "effective_batch_size": effective_batch_size,
            "learning_rate": learning_rate,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "warmup_ratio": warmup_ratio,
            "weight_decay": weight_decay,
            "max_grad_norm": max_grad_norm,
            "eval_strategy": eval_strategy,
            "lr_scheduler_type": lr_scheduler_type,
            "seed": seed,
            "sequence_length": sequence_length,
            "adapter_path": output_dir,
            "device": device,
            "status": "completed"
        }
        with open(f"{output_dir}/training_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        
        print("   ✅ Training summary saved\n")
        print("🎉 Ready for evaluation!")
        print(f"   python evaluate_local_model.py --limit 50")
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Mistral 7B with LoRA")
    parser.add_argument("--model", default=Config.HF_MODEL_ID)
    parser.add_argument("--benchmark-csv", default=DEFAULT_BENCHMARK_CSV)
    parser.add_argument("--output-dir", default="mistral_lora_checkpoint")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sample-limit", type=int, default=0)
    parser.add_argument(
        "--train-split",
        type=float,
        default=DEFAULT_TRAIN_SPLIT,
        help="Fraction of dataset used for training; rest used for evaluation (default: 0.8)",
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=2,
        help="Maximum number of checkpoints to keep (default: 2)",
    )
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-strategy", default="epoch", choices=["no", "epoch", "steps"])
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sequence-length", type=int, default=512)
    
    args = parser.parse_args()
    
    finetune_mistral(
        model_name=args.model,
        benchmark_csv=args.benchmark_csv,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        per_device_batch_size=args.batch_size,
        sample_limit=args.sample_limit,
        train_split=args.train_split,
        save_total_limit=args.save_total_limit,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        eval_strategy=args.eval_strategy,
        logging_steps=args.logging_steps,
        lr_scheduler_type=args.lr_scheduler_type,
        seed=args.seed,
        sequence_length=args.sequence_length,
    )
