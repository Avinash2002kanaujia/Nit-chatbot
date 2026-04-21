"""
Build a benchmark query dataset (default: 400 queries) with:
ID | Query | Language | Category | Difficulty | Ground Truth | Source

This script follows the query construction guide by:
- using category-wise quotas
- generating from templates (fast)
- assigning difficulty labels
- adding multilingual queries
- auto-attaching grounded source URL and a concise ground-truth snippet from retrieval
"""

import argparse
import csv
import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List

from embed_data import save_to_vector_db


SCRAPED_DATA_DIR = Path(__file__).resolve().parent / "scraped_data"


def resolve_scraped_data_path(filename: str) -> Path:
    new_path = SCRAPED_DATA_DIR / filename
    if new_path.exists():
        return new_path
    legacy_path = Path(__file__).resolve().parent / filename
    if legacy_path.exists():
        return legacy_path
    return new_path


def rerank_docs_by_source(docs):
    """Lightweight source-first reranker for dataset generation."""
    def _priority(doc):
        url = (doc.metadata.get("url", "") or "").lower()
        if "nitjsr.ac.in" in url or ("nit" in url and "jamshedpur" in url):
            return 3
        if ".edu" in url or ".ac.in" in url:
            return 2
        if "quora" in url or "reddit" in url:
            return 1
        return 0

    sorted_docs = sorted(docs, key=_priority, reverse=True)

    deduped = []
    seen = set()
    for doc in sorted_docs:
        sig = (doc.page_content or "")[:200]
        if sig not in seen:
            deduped.append(doc)
            seen.add(sig)
    return deduped


RANDOM_SEED = 42

CATEGORY_COUNTS = {
    "Admissions": 60,
    "Fees": 40,
    "Placements": 60,
    "Academics": 50,
    "Hostel & Facilities": 40,
    "Campus / Distance": 30,
    "Faculty / Departments": 30,
    "General / Ambiguous": 40,
    "Multilingual": 50,
}


TEMPLATES = {
    "Admissions": {
        "easy": [
            "What is the admission process for {program} at NIT Jamshedpur?",
            "How can I apply for {program} in NIT Jamshedpur?",
            "What are the eligibility criteria for {program}?",
        ],
        "medium": [
            "Explain the admission steps for {program} through {route}.",
            "What documents are needed for {program} admission at NIT Jamshedpur?",
        ],
        "hard": [
            "Compare admission process for {program1} and {program2} at NIT Jamshedpur.",
            "How do eligibility and counseling differ for {program} across categories?",
        ],
        "vars": {
            "program": ["B.Tech", "M.Tech", "PhD", "MCA"],
            "program1": ["B.Tech", "M.Tech"],
            "program2": ["M.Tech", "PhD"],
            "route": ["JoSAA", "CCMT", "institute process"],
        },
    },
    "Fees": {
        "easy": [
            "What is the tuition fee for {program} at NIT Jamshedpur?",
            "What is the hostel fee at NIT Jamshedpur?",
        ],
        "medium": [
            "What are the fee components for {program} in {year}?",
            "Is there any fee waiver at NIT Jamshedpur?",
        ],
        "hard": [
            "Compare tuition fee and hostel fee for first-year {program} students.",
            "How does total yearly cost change for {program} with hostel and mess?",
        ],
        "vars": {
            "program": ["B.Tech", "M.Tech", "MCA", "PhD"],
            "year": ["2024", "2025", "2026"],
        },
    },
    "Placements": {
        "easy": [
            "What is the average placement package of {branch} at NIT Jamshedpur?",
            "Which companies visit NIT Jamshedpur for placements?",
        ],
        "medium": [
            "What was the highest package for {branch} in recent placements?",
            "What is the placement percentage for {branch}?",
        ],
        "hard": [
            "Compare average and highest package trends for {branch} over recent years.",
            "How do placement outcomes differ between {branch1} and {branch2}?",
        ],
        "vars": {
            "branch": ["CSE", "ECE", "EE", "ME", "CE"],
            "branch1": ["CSE", "ECE", "EE"],
            "branch2": ["EE", "ME", "CE"],
        },
    },
    "Academics": {
        "easy": [
            "Which courses are offered at NIT Jamshedpur?",
            "What departments are available at NIT Jamshedpur?",
        ],
        "medium": [
            "What is the curriculum structure for {program}?",
            "How does academic calendar work at NIT Jamshedpur?",
        ],
        "hard": [
            "Compare core and elective structure in {program1} and {program2}.",
            "How do credits and lab components vary across semesters in {program}?",
        ],
        "vars": {
            "program": ["B.Tech CSE", "B.Tech ECE", "M.Tech", "MCA"],
            "program1": ["B.Tech CSE", "B.Tech ECE"],
            "program2": ["B.Tech EE", "B.Tech ME"],
        },
    },
    "Hostel & Facilities": {
        "easy": [
            "Is hostel facility available for {student_type} students?",
            "What facilities are available in hostels at NIT Jamshedpur?",
        ],
        "medium": [
            "What are the library timings and facilities?",
            "How are sports facilities at NIT Jamshedpur campus?",
        ],
        "hard": [
            "Compare hostel, library, and sports facilities for first-year students.",
            "How do hostel allotment and facility access work for new students?",
        ],
        "vars": {
            "student_type": ["B.Tech", "M.Tech", "PhD", "first-year"],
        },
    },
    "Campus / Distance": {
        "easy": [
            "How far is {place1} from {place2} in NIT Jamshedpur campus?",
            "What is the distance from {place1} to {place2}?",
        ],
        "medium": [
            "How much time does it take to walk from {place1} to {place2}?",
            "Which route is best from {place1} to {place2} inside campus?",
        ],
        "hard": [
            "Compare shortest path options between {place1} and {place2} during peak hours.",
            "If I have classes at {place1}, how should I plan movement to {place2}?",
        ],
        "vars": {
            "place1": ["Main Gate", "Academic Block", "CSE Department", "Library", "Hostel"],
            "place2": ["Library", "Hostel", "Admin Block", "ECE Department", "Canteen"],
        },
    },
    "Faculty / Departments": {
        "easy": [
            "Who are the faculty members in {dept} department?",
            "Tell me about {dept} department at NIT Jamshedpur.",
        ],
        "medium": [
            "What are the research areas of faculty in {dept}?",
            "How can I contact faculty from {dept} department?",
        ],
        "hard": [
            "Compare research focus across faculty in {dept1} and {dept2}.",
            "Which faculty in {dept} work on AI, data science, or optimization?",
        ],
        "vars": {
            "dept": ["CSE", "ECE", "EE", "ME", "Civil Engineering"],
            "dept1": ["CSE", "ECE"],
            "dept2": ["EE", "ME"],
        },
    },
    "General / Ambiguous": {
        "easy": [
            "How is NIT Jamshedpur overall?",
            "Is NIT Jamshedpur good for engineering?",
        ],
        "medium": [
            "Should I choose NIT Jamshedpur for {program}?",
            "What are pros and cons of studying at NIT Jamshedpur?",
        ],
        "hard": [
            "Compare NIT Jamshedpur with other NITs for {program} considering placements and academics.",
            "How should I decide between NIT Jamshedpur and private colleges for {program}?",
        ],
        "vars": {
            "program": ["CSE", "ECE", "Mechanical", "MCA"],
        },
    },
}


MULTILINGUAL_TARGET_LANGS = [
    ("hi", "HI"),
    ("bn", "BN"),
    ("te", "TE"),
    ("ta", "TA"),
    ("mr", "MR"),
]


def _fill_template(template: str, var_map: Dict[str, List[str]]) -> str:
    query = template
    keys = re.findall(r"{(.*?)}", template)
    for k in keys:
        values = var_map.get(k, [k])
        query = query.replace("{" + k + "}", random.choice(values))
    return query


def _generate_category_queries(category: str, count: int) -> List[Dict[str, str]]:
    spec = TEMPLATES[category]
    rows = []

    # Difficulty split: 40% easy, 40% medium, 20% hard.
    diff_sequence = (
        ["Easy"] * int(count * 0.4)
        + ["Medium"] * int(count * 0.4)
        + ["Hard"] * (count - int(count * 0.4) - int(count * 0.4))
    )
    random.shuffle(diff_sequence)

    for difficulty in diff_sequence:
        pool_key = difficulty.lower()
        template = random.choice(spec[pool_key])
        query = _fill_template(template, spec.get("vars", {}))
        rows.append(
            {
                "Query": query,
                "Language": "EN",
                "Category": category,
                "Difficulty": difficulty,
            }
        )

    return rows


def _safe_translate(text: str, target_lang: str) -> str:
    try:
        from deep_translator import GoogleTranslator

        return GoogleTranslator(source="en", target=target_lang).translate(text)
    except Exception:
        # Fallback keeps pipeline runnable when translation API/network is unavailable.
        return text


def _build_ground_truth_and_source(vectordb, query: str) -> Dict[str, str]:
    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 7})
    docs = retriever.invoke(query)
    docs = rerank_docs_by_source(docs)

    if not docs:
        return {
            "Ground Truth": "Information not available in retrieved sources.",
            "Source": "N/A",
        }

    top = docs[0]
    top_text = (top.page_content or "").strip().replace("\n", " ")
    top_text = re.sub(r"\s+", " ", top_text)

    # Keep concise GT sentence so the dataset is easy to audit.
    gt = top_text[:220].strip()
    if len(top_text) > 220:
        gt += "..."

    src = top.metadata.get("url", "N/A")
    return {
        "Ground Truth": gt if gt else "Information not available in top chunk.",
        "Source": src,
    }


def build_dataset(total_multilingual: int, output_csv: str, output_json: str):
    random.seed(RANDOM_SEED)

    data_path = resolve_scraped_data_path("combined_scraped_data.json")
    with open(data_path, "r", encoding="utf-8") as f:
        scraped_data = json.load(f)

    vectordb = save_to_vector_db(scraped_data)

    rows: List[Dict[str, str]] = []

    for category, count in CATEGORY_COUNTS.items():
        if category == "Multilingual":
            continue
        rows.extend(_generate_category_queries(category, count))

    # Create multilingual queries by translating sampled English queries.
    base_for_translation = random.sample(rows, k=min(total_multilingual, len(rows)))
    for idx, base_row in enumerate(base_for_translation):
        lang_code, lang_label = MULTILINGUAL_TARGET_LANGS[idx % len(MULTILINGUAL_TARGET_LANGS)]
        translated = _safe_translate(base_row["Query"], lang_code)
        rows.append(
            {
                "Query": translated,
                "Language": lang_label,
                "Category": "Multilingual",
                "Difficulty": base_row["Difficulty"],
            }
        )

    # Attach ground truth + source.
    for i, row in enumerate(rows, start=1):
        gt_src = _build_ground_truth_and_source(vectordb, row["Query"])
        row["ID"] = i
        row["Ground Truth"] = gt_src["Ground Truth"]
        row["Source"] = gt_src["Source"]

    rows = sorted(rows, key=lambda r: r["ID"])

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    fieldnames = [
        "ID",
        "Query",
        "Language",
        "Category",
        "Difficulty",
        "Ground Truth",
        "Source",
    ]

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "total_queries": len(rows),
        "category_counts": {},
        "language_counts": {},
        "output_csv": output_csv,
    }

    for r in rows:
        summary["category_counts"][r["Category"]] = summary["category_counts"].get(r["Category"], 0) + 1
        summary["language_counts"][r["Language"]] = summary["language_counts"].get(r["Language"], 0) + 1

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Dataset created: {output_csv}")
    print(f"Summary created: {output_json}")
    print(f"Total queries: {len(rows)}")


def parse_args():
    parser = argparse.ArgumentParser(description="Build query benchmark dataset.")
    parser.add_argument(
        "--multilingual-count",
        type=int,
        default=CATEGORY_COUNTS["Multilingual"],
        help="Number of multilingual queries to add.",
    )
    parser.add_argument(
        "--output-csv",
        default=os.path.join(os.path.dirname(__file__), "..", "data", "query_benchmark_400.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--output-json",
        default=os.path.join(os.path.dirname(__file__), "..", "data", "query_benchmark_400_summary.json"),
        help="Output summary JSON path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_dataset(
        total_multilingual=args.multilingual_count,
        output_csv=os.path.abspath(args.output_csv),
        output_json=os.path.abspath(args.output_json),
    )
