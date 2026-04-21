import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List

# Avoid Windows cp1252 print issues from existing config logs.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from local_qa_bot import LocalMistralQABot

try:
    from deep_translator import GoogleTranslator
except Exception:
    GoogleTranslator = None


def _tokens(text: str):
    return set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", (text or "").lower()))


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _parse_languages(raw: str) -> List[str]:
    if not raw:
        return []
    langs = [x.strip().lower() for x in raw.split(",") if x.strip()]
    # De-duplicate while preserving order.
    unique = []
    seen = set()
    for lang in langs:
        if lang in seen:
            continue
        seen.add(lang)
        unique.append(lang)
    return unique


def _translate_query(query: str, target_lang: str) -> str:
    if not query or GoogleTranslator is None:
        return ""
    try:
        translated = GoogleTranslator(source="en", target=target_lang).translate(query)
        return translated or ""
    except Exception:
        return ""


def _translate_to_english(query: str, source_lang: str) -> str:
    if not query or GoogleTranslator is None:
        return ""
    try:
        translated = GoogleTranslator(source=source_lang, target="en").translate(query)
        return translated or ""
    except Exception:
        return ""


def evaluate(
    dataset_csv: Path,
    out_dir: Path,
    adapter_path: str,
    limit: int,
    threshold: float,
    model_only: bool,
    multilingual_langs_raw: str,
):
    with open(dataset_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if limit > 0:
        rows = rows[:limit]

    multilingual_langs = _parse_languages(multilingual_langs_raw)

    eval_rows = []
    for row in rows:
        query = row.get("Query", "")
        ground_truth = row.get("Ground Truth", "") or row.get("Ground_Truth", "")
        eval_rows.append(
            {
                "query": query,
                "ground_truth": ground_truth,
                "language": "en",
                "original_query": query,
            }
        )

        for lang in multilingual_langs:
            translated_query = _translate_query(query, lang)
            if translated_query and translated_query.strip() and translated_query.strip() != query.strip():
                eval_rows.append(
                    {
                        "query": translated_query,
                        "ground_truth": ground_truth,
                        "language": lang,
                        "original_query": query,
                    }
                )

    start_time = time.time()
    bot = LocalMistralQABot(adapter_path=adapter_path, model_only=model_only)

    details = []
    sims = []
    correct = 0

    total = len(eval_rows)
    for i, row in enumerate(eval_rows, start=1):
        query = row.get("query", "")
        ground_truth = row.get("ground_truth", "")
        language = row.get("language", "en")
        original_query = row.get("original_query", "")

        # Simulate app chatbox behavior: non-English user text is translated to English before QA.
        model_input_query = query
        if language != "en":
            translated_back = _translate_to_english(query, language)
            if translated_back:
                model_input_query = translated_back

        answer = bot.answer_question(model_input_query)
        sim = _jaccard(answer, ground_truth)
        is_correct = 1 if sim >= threshold else 0

        details.append(
            {
                "ID": i,
                "Language": language,
                "Query": query,
                "Original Query": original_query,
                "Model Input Query": model_input_query,
                "Ground Truth": ground_truth,
                "Model Answer": answer,
                "Jaccard Similarity": round(sim, 4),
                "Correct": is_correct,
            }
        )
        sims.append(sim)
        correct += is_correct

        if i % 20 == 0 or i == total:
            print(f"Processed {i}/{total}")

    accuracy = correct / max(1, total)
    avg_similarity = sum(sims) / max(1, total)

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    detailed_csv = out_dir / f"local_accuracy_detailed_{stamp}.csv"
    summary_json = out_dir / f"local_accuracy_summary_{stamp}.json"

    with open(detailed_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0].keys()) if details else [])
        if details:
            writer.writeheader()
            writer.writerows(details)

    summary = {
        "timestamp": datetime.now().isoformat(),
        "dataset": str(dataset_csv.resolve()),
        "adapter": adapter_path,
        "model_only": model_only,
        "samples_evaluated": total,
        "base_samples": len(rows),
        "multilingual_langs": multilingual_langs,
        "correct_threshold": threshold,
        "accuracy": round(accuracy, 4),
        "avg_jaccard_similarity": round(avg_similarity, 4),
        "runtime_seconds": round(time.time() - start_time, 2),
        "detailed_csv": str(detailed_csv.resolve()),
    }

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nEvaluation complete")
    print(json.dumps(summary, indent=2))
    print(f"Summary file: {summary_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check local model accuracy")
    parser.add_argument(
        "--dataset",
        default=str((Path(__file__).parent.parent / "data" / "nit_jsr_training_dataset.csv").resolve()),
        help="Path to CSV with Query and Ground Truth columns",
    )
    parser.add_argument(
        "--out-dir",
        default=str((Path(__file__).parent.parent / "evaluation_results").resolve()),
        help="Directory to write evaluation outputs",
    )
    parser.add_argument("--adapter", default="", help="LoRA adapter path")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of samples. 0 means all")
    parser.add_argument("--threshold", type=float, default=0.20, help="Jaccard threshold for correctness")
    parser.add_argument(
        "--multilingual-langs",
        default="",
        help="Comma-separated language codes for augmented queries (example: hi,bn,te).",
    )
    parser.add_argument(
        "--model-only",
        action="store_true",
        help="Disable deterministic lookup shortcuts and evaluate generation path only",
    )

    args = parser.parse_args()
    evaluate(
        dataset_csv=Path(args.dataset),
        out_dir=Path(args.out_dir),
        adapter_path=args.adapter,
        limit=args.limit,
        threshold=args.threshold,
        model_only=args.model_only,
        multilingual_langs_raw=args.multilingual_langs,
    )
