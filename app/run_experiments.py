"""
Run Experimental Evaluation for Research Paper
Execute this script to generate all metrics and results
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from embed_data import save_to_vector_db
from qa_bot import create_qa_bot
from experimental_evaluation import run_evaluation, SAMPLE_TEST_QUESTIONS
import json
from data_paths import resolve_scraped_data_path


def main():
    print("\n" + "="*80)
    print("🔬 MULTILINGUAL RAG-BASED CHATBOT - EXPERIMENTAL EVALUATION")
    print("="*80)
    
    print("\n📚 Loading scraped data...")
    with open(resolve_scraped_data_path("combined_scraped_data.json"), "r", encoding="utf-8") as f:
        scraped_data = json.load(f)
    
    print(f"   ✓ Loaded {len(scraped_data)} documents")
    
    print("\n🧮 Creating vector database...")
    vectordb = save_to_vector_db(scraped_data)
    print("   ✓ Vector database created")
    
    print("\n🤖 Initializing QA bot with RAG + Trust Scoring...")
    qa_bot = create_qa_bot(vectordb)
    print("   ✓ QA bot initialized")
    
    print("\n" + "="*80)
    print("Running Experimental Evaluation...")
    print("="*80)
    
    # Run evaluation
    metrics, evaluator = run_evaluation(qa_bot, output_dir="../evaluation_results")
    
    # Print paper-ready statistics
    print("\n" + "="*80)
    print("📄 PAPER-READY STATISTICS")
    print("="*80)
    
    print("\n### Table 1: System Performance Metrics")
    print("-" * 50)
    perf = metrics['performance']
    print(f"Average Query Latency:      {perf['avg_latency_ms']:.1f} ms")
    print(f"Median Query Latency:       {perf['median_latency_ms']:.1f} ms")
    print(f"95th Percentile Latency:    {perf['p95_latency_ms']:.1f} ms")
    print(f"Latency Std Dev:            {perf['std_latency_ms']:.1f} ms")
    
    print("\n### Table 2: Trust Score Statistics")
    print("-" * 50)
    trust = metrics['trust_scores']
    print(f"Mean Trust Score:           {trust['mean']:.3f}")
    print(f"Median Trust Score:         {trust['median']:.3f}")
    print(f"Standard Deviation:         {trust['std']:.3f}")
    print(f"Min Trust Score:            {trust['min']:.3f}")
    print(f"Max Trust Score:            {trust['max']:.3f}")
    
    print("\n### Table 3: Trust Score Distribution")
    print("-" * 50)
    dist = metrics['trust_distribution']
    dist_pct = metrics['trust_distribution_pct']
    print(f"Very High (>0.8):           {dist['very_high']:3d} ({dist_pct['very_high']:.1f}%)")
    print(f"High (0.65-0.8):            {dist['high']:3d} ({dist_pct['high']:.1f}%)")
    print(f"Medium (0.5-0.65):          {dist['medium']:3d} ({dist_pct['medium']:.1f}%)")
    print(f"Low (<0.5):                 {dist['low']:3d} ({dist_pct['low']:.1f}%)")
    
    print("\n### Table 4: Source Contribution")
    print("-" * 50)
    src = metrics['source_usage']
    print(f"Official Website:           {src['official_website_pct']:.1f}%")
    print(f"Quora:                      {src['quora_pct']:.1f}%")
    
    print("\n### Table 5: Category-wise Performance")
    print("-" * 50)
    cat_metrics = evaluator.evaluate_by_category()
    print(f"{'Category':<15} {'Count':>7} {'Avg Trust':>12} {'Avg Latency':>14}")
    print("-" * 50)
    for category, data in sorted(cat_metrics.items()):
        print(f"{category.title():<15} {data['count']:>7} "
              f"{data['avg_trust_score']:>12.3f} "
              f"{data['avg_latency']:>11.1f} ms")
    
    print("\n" + "="*80)
    print("✅ Evaluation Complete!")
    print("="*80)
    print("\n📁 Results saved in: ../evaluation_results/")
    print("   • evaluation_YYYYMMDD_HHMMSS.json  (detailed results)")
    print("   • evaluation_YYYYMMDD_HHMMSS.csv   (tabular data)")
    print("\n💡 Use these metrics for your research paper!")
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
