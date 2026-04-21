#!/usr/bin/env python
"""Pre-download TinyLlama model to cache directory"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
cache_dir = "./huggingface_cache"

print(f"Downloading {model_name}...")
print(f"Cache directory: {cache_dir}\n")

# Download tokenizer
print("1. Downloading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True,
    cache_dir=cache_dir
)
print("   ✅ Tokenizer cached\n")

# Download model
print("2. Downloading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    dtype=torch.float16,
    trust_remote_code=True,
    cache_dir=cache_dir
)
print("   ✅ Model cached\n")

print("✅ All files ready for fine-tuning!")
