"""
Evaluate local fine-tuned Mistral model on benchmark dataset.

Outputs:
1) detailed CSV with model answer, correctness flags
2) summary JSON with accuracy, hallucination rate, recall@k, trust/correctness correlation
"""

import argparse
import csv
import json
import math
import os
import re
from datetime import datetime
from pathlib import Path
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from embed_data import save_to_vector_db
from qa_bot import rerank_docs_by_source


SCRAPED_DATA_DIR = Path(__file__).resolve().parent / "scraped_data"


def resolve_scraped_data_path(filename: str) -> Path:
    new_path = SCRAPED_DATA_DIR / filename
    if new_path.exists():
        return new_path
    legacy_path = Path(__file__).resolve().parent / filename
    if legacy_path.exists():
        return legacy_path
    return new_path


def _tokens(text: str):
    return set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", (text or "").lower()))


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _pearson(xs, ys):
    if not xs or not ys or len(xs) != len(ys):
        return 0.0
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0 or den_y == 0:
        return 0.0
    return num / (den_x * den_y)


class LocalMistralQA:
    def __init__(self, adapter_path: str = ""):
        """Load fine-tuned Mistral model."""
        if not adapter_path:
            raise ValueError("adapter_path is required for evaluation")
        print("Loading Mistral 7B base model...")
        self.tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            "mistralai/Mistral-7B-Instruct-v0.2",
            device_map="auto",
            torch_dtype=torch.float16,
        )
        
        print(f"Loading LoRA adapter from: {adapter_path}")
        self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        
        self.device = next(self.model.parameters()).device
        print(f"✅ Model ready on {self.device}\n")
    
    def answer_question(self, question: str, context: str = "") -> str:
        """Generate answer using fine-tuned Mistral."""
        if context:
            prompt = f"[INST] {context}\n\nQuestion: {question} [/INST]"
        else:
            prompt = f"[INST] {question} [/INST]"
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=200,
                temperature=0.2,
                top_p=0.95,
                do_sample=True,
            )
        
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = answer.replace(prompt, "").strip()
        return answer


def evaluate(dataset_csv: str, out_dir: str, adapter_path: str, limit: int = 0):
    with open(dataset_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if limit > 0:
        rows = rows[:limit]

    print(f"Loading vector database...")
    with open(resolve_scraped_data_path("combined_scraped_data.json"), "r", encoding="utf-8") as f:
        import json
        scraped_data = json.load(f)

    vectordb = save_to_vector_db(scraped_data)
    retriever = vectordb.as_retriever(search_kwargs={"k": 7})
    
    print(f"Loading fine-tuned Mistral model...")
    qa_bot = LocalMistralQA(adapter_path=adapter_path)

    results = []
    correct_flags = []
    trust_scores = []

    for i, row in enumerate(rows, start=1):
        query = row["Query"]
        gt = row.get("Ground Truth", "") or row.get("Ground_Truth", "")

        # Retrieve context
        docs = retriever.invoke(query)
        docs = rerank_docs_by_source(docs, query)
        
        # Build context
        context_parts = []
        for j, doc in enumerate(docs[:5], 1):
            content = doc.page_content[:600]
            context_parts.append(f"Source {j}: {content}")
        context = "\n\n".join(context_parts)
        
        # Generate answer
        answer = qa_bot.answer_question(query, context)
        
        # Score
        sim = _jaccard(answer, gt)
        
        # Simple correctness detection
        is_correct = 1 if sim >= 0.20 else 0
        is_hallucinated = 1 if sim < 0.10 else 0
        
        # Store results
        detailed = {
            "ID": i,
            "Query": query[:100],
            "Ground Truth": gt[:100],
            "Model Answer": answer[:150],
            "Correct": is_correct,
            "Hallucinated": is_hallucinated,
            "GT-Answer Similarity": round(sim, 4),
        }
        results.append(detailed)
        correct_flags.append(is_correct)
        trust_scores.append(sim)
        
        if i % 10 == 0:
            print(f"Processed {i}/{len(rows)} queries...")

    total = len(results)
    accuracy = sum(r["Correct"] for r in results) / max(1, total)
    hallucination_rate = sum(r["Hallucinated"] for r in results) / max(1, total)
    
    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_queries": total,
        "accuracy": round(accuracy, 4),
        "hallucination_rate": round(hallucination_rate, 4),
        "model": "Mistral 7B (Fine-tuned)",
    }
    
    # Save results
    os.makedirs(out_dir, exist_ok=True)
    
    csv_file = os.path.join(out_dir, f"local_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    
    json_file = os.path.join(out_dir, f"local_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nEvaluation complete")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate local model on benchmark")
    parser.add_argument("--dataset-csv", default="../data/nit_jsr_training_dataset.csv")
    parser.add_argument("--out-dir", default="../evaluation_results")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--limit", type=int, default=50)
    
    args = parser.parse_args()
    evaluate(args.dataset_csv, args.out_dir, args.adapter, args.limit)
