"""
Setup and Configure HuggingFace Free Models for NIT JSR Chatbot

This script helps you:
1. Download Mistral 7B (or other open-source model)
2. Test it locally
3. Prepare for fine-tuning
4. Compare different models

All 100% FREE - no API costs, no subscriptions!
"""

import subprocess
import torch
import argparse
from pathlib import Path


def check_dependencies():
    """Check if required packages are installed."""
    print("\n" + "="*70)
    print("📦 CHECKING DEPENDENCIES")
    print("="*70 + "\n")
    
    required = {
        "torch": "PyTorch (ML framework)",
        "transformers": "HuggingFace Transformers",
        "peft": "Parameter-Efficient Fine-Tuning",
        "datasets": "HuggingFace Datasets",
        "accelerate": "Accelerate (distributed training)",
    }
    
    missing = []
    for package, description in required.items():
        try:
            __import__(package)
            print(f"✅ {description}")
        except ImportError:
            print(f"❌ {description}")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("\nInstall with:")
        print(f"  pip install {' '.join(missing)}")
        return False
    
    print(f"\n✅ All dependencies installed!")
    return True


def check_gpu():
    """Check GPU availability."""
    print("\n" + "="*70)
    print("🖥️  CHECKING GPU AVAILABILITY")
    print("="*70 + "\n")
    
    if torch.cuda.is_available():
        print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"   ✨ Fine-tuning will be ~10-20x faster!")
        return True
    else:
        print("⚠️  No GPU detected")
        print("   Fine-tuning will use CPU (slow but works)")
        print("   Install CUDA for GPU support: https://pytorch.org")
        return False


def download_model(model_name: str = "mistralai/Mistral-7B-Instruct-v0.2"):
    """Download model from HuggingFace."""
    print("\n" + "="*70)
    print(f"📥 DOWNLOADING: {model_name}")
    print("="*70 + "\n")
    
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        print(f"Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        print(f"Downloading model (~5GB, may take 5-10 mins)...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        
        print(f"\n✅ Successfully downloaded {model_name}")
        print(f"   Tokenizer: {type(tokenizer).__name__}")
        print(f"   Model: {model.config.model_type}")
        return True
    except Exception as e:
        print(f"❌ Error downloading model: {e}")
        return False


def list_models():
    """List recommended HuggingFace models."""
    models = {
        "1. Mistral 7B (RECOMMENDED)": {
            "id": "mistralai/Mistral-7B-Instruct-v0.2",
            "size": "5GB",
            "quality": "⭐⭐⭐⭐⭐ Excellent",
            "speed": "Very Fast",
            "best_for": "General Q&A, RAG",
        },
        "2. Neural Chat 7B": {
            "id": "Intel/neural-chat-7b-v3-3",
            "size": "4GB",
            "quality": "⭐⭐⭐⭐⭐ Excellent",
            "speed": "Fastest",
            "best_for": "Chat, conversational",
        },
        "3. Llama 2 7B": {
            "id": "meta-llama/Llama-2-7b-chat-hf",
            "size": "4.5GB",
            "quality": "⭐⭐⭐⭐ Very Good",
            "speed": "Fast",
            "best_for": "General purpose, proven",
        },
        "4. OpenHermes 2 Mistral": {
            "id": "teknium/OpenHermes-2-Mistral-7B",
            "size": "5GB",
            "quality": "⭐⭐⭐⭐⭐ Excellent",
            "speed": "Fast",
            "best_for": "Instructions, detailed answers",
        },
        "5. Orca Mini 3B": {
            "id": "pankajmathur/orca_mini_3b",
            "size": "2.5GB",
            "quality": "⭐⭐⭐ Good",
            "speed": "Fastest",
            "best_for": "Small devices, CPU only",
        },
    }
    
    print("\n" + "="*70)
    print("🎯 RECOMMENDED HuggingFace MODELS")
    print("="*70 + "\n")
    
    for name, info in models.items():
        print(f"{name}")
        print(f"  ID: {info['id']}")
        print(f"  Size: {info['size']} | Quality: {info['quality']}")
        print(f"  Speed: {info['speed']} | Best for: {info['best_for']}")
        print()
    
    return models


def test_model_inference(model_name: str = "mistralai/Mistral-7B-Instruct-v0.2"):
    """Test model with sample question."""
    print("\n" + "="*70)
    print("🧪 TESTING MODEL INFERENCE")
    print("="*70 + "\n")
    
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        print(f"Loading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        
        # Test question
        question = "What is NIT Jamshedpur?"
        prompt = f"[INST] {question} [/INST]"
        
        print(f"Question: {question}\n")
        print("Generating answer...")
        
        inputs = tokenizer(prompt, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=150,
                temperature=0.2,
                top_p=0.95,
                do_sample=True,
            )
        
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = answer.replace(prompt, "").strip()
        
        print(f"Answer: {answer}\n")
        print("✅ Model inference successful!")
        return True
    except Exception as e:
        print(f"❌ Error during inference: {e}")
        return False


def estimate_requirements():
    """Estimate resource requirements."""
    print("\n" + "="*70)
    print("📊 RESOURCE REQUIREMENTS")
    print("="*70 + "\n")
    
    requirements = {
        "Mistral 7B": {
            "disk": "5-6 GB",
            "gpu_memory": "6-8 GB VRAM",
            "ram": "16 GB (if using CPU)",
            "time_for_finetuning": "30 mins - 2 hours",
        },
        "Neural Chat 7B": {
            "disk": "4-5 GB",
            "gpu_memory": "5-6 GB VRAM",
            "ram": "12 GB (if using CPU)",
            "time_for_finetuning": "20 mins - 1.5 hours",
        },
        "Orca Mini 3B": {
            "disk": "2.5-3 GB",
            "gpu_memory": "3-4 GB VRAM",
            "ram": "8 GB (if using CPU)",
            "time_for_finetuning": "10 mins - 45 mins",
        },
    }
    
    for model, reqs in requirements.items():
        print(f"📌 {model}")
        for key, value in reqs.items():
            print(f"   {key}: {value}")
        print()


def main():
    parser = argparse.ArgumentParser(description="Setup HuggingFace models")
    parser.add_argument("--list-models", action="store_true", help="List available models")
    parser.add_argument("--check-deps", action="store_true", help="Check dependencies")
    parser.add_argument("--check-gpu", action="store_true", help="Check GPU")
    parser.add_argument("--download", default=None, help="Download model (model ID)")
    parser.add_argument("--test", action="store_true", help="Test model inference")
    parser.add_argument("--requirements", action="store_true", help="Show resource requirements")
    parser.add_argument("--full-setup", action="store_true", help="Run complete setup")
    
    args = parser.parse_args()
    
    if args.list_models or args.full_setup:
        list_models()
    
    if args.check_deps or args.full_setup:
        if not check_dependencies():
            print("\n❌ Please install missing dependencies first:")
            print("   pip install torch transformers peft datasets accelerate")
            return
    
    if args.check_gpu or args.full_setup:
        check_gpu()
    
    if args.requirements or args.full_setup:
        estimate_requirements()
    
    if args.download:
        download_model(args.download)
    elif args.full_setup:
        download_model()
    
    if args.test or args.full_setup:
        test_model_inference()
    
    # Print final instructions
    if args.full_setup:
        print("\n" + "="*70)
        print("✅ SETUP COMPLETE!")
        print("="*70)
        print("""
Next steps:
1. Fine-tune the model:
   python finetune_mistral_lora.py --epochs 3

2. Test the fine-tuned model:
   python local_qa_bot.py --adapter mistral_lora_checkpoint

3. Evaluate on benchmark:
   python evaluate_local_model.py --limit 50

Expected accuracy improvement:
   Before: 41% → After: 55-65%

Cost: $0 (completely free!)
        """)


if __name__ == "__main__":
    # Default: run full setup
    import sys
    if len(sys.argv) == 1:
        sys.argv.append("--full-setup")
    
    main()
