"""
RAG with Trust Scoring - System Architecture Visualization

This module demonstrates the complete flow of the RAG system with trust scoring.
"""

def print_architecture():
    """
    Visual representation of the RAG + Trust Scoring architecture
    """
    
    architecture = """
    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║                    RAG WITH TRUST SCORING SYSTEM                          ║
    ╚═══════════════════════════════════════════════════════════════════════════╝
    
    ┌─────────────────────────────────────────────────────────────────────────┐
    │  PHASE 1: DATA PREPARATION (Offline)                                    │
    └─────────────────────────────────────────────────────────────────────────┘
    
         Scraped Data (JSON)
         ├── Official Website (nitjsr.ac.in)
         └── Community Sources (Quora)
                  ↓
         ┌──────────────────┐
         │ Chunk & Process  │
         └──────────────────┘
                  ↓
         ┌──────────────────┐
         │ OpenAI Embedding │ (text-embedding-ada-002)
         └──────────────────┘
                  ↓
         ┌──────────────────┐
         │   ChromaDB       │ (Vector Database)
         │  Storage         │
         └──────────────────┘
    
    ┌─────────────────────────────────────────────────────────────────────────┐
    │  PHASE 2: QUERY PROCESSING (Online)                                     │
    └─────────────────────────────────────────────────────────────────────────┘
    
         User Question
              ↓
         ┌──────────────────┐
         │  Language        │
         │  Detection       │
         └──────────────────┘
              ↓
         ┌──────────────────┐
         │  Translation     │ (if needed → English)
         │  to English      │
         └──────────────────┘
              ↓
         ┌──────────────────┐
         │  Embed Query     │ (OpenAI Embeddings)
         └──────────────────┘
              ↓
         ┌──────────────────┐
         │  Vector Search   │ (Cosine Similarity)
         │  ChromaDB        │
         └──────────────────┘
              ↓
         ┌──────────────────┐
         │  Retrieve Top 5  │ Documents with Metadata
         │  Most Similar    │
         └──────────────────┘
              ↓
         ┌──────────────────┐
         │  Build RAG       │ Context + Question
         │  Prompt          │
         └──────────────────┘
              ↓
         ┌──────────────────┐
         │  GPT-4o-mini     │ (Temperature=0)
         │  Generation      │
         └──────────────────┘
              ↓
         ┌──────────────────┐
         │  Calculate       │ Multi-factor Trust Score
         │  Trust Metrics   │
         └──────────────────┘
              ↓
         ┌──────────────────┐
         │  Translation     │ (if needed → target language)
         │  to User Lang    │
         └──────────────────┘
              ↓
         Answer + Trust Score + Metrics
    
    ┌─────────────────────────────────────────────────────────────────────────┐
    │  PHASE 3: TRUST SCORING CALCULATION                                     │
    └─────────────────────────────────────────────────────────────────────────┘
    
    ┌─────────────────────────────────────────────────────────────────────────┐
    │  1. RETRIEVAL QUALITY (35% weight)                                      │
    │     ├── Embed question                                                  │
    │     ├── Embed each retrieved document                                   │
    │     ├── Calculate cosine similarity                                     │
    │     └── Weighted average (0.5, 0.3, 0.2 for top 3)                     │
    └─────────────────────────────────────────────────────────────────────────┘
              ↓
    ┌─────────────────────────────────────────────────────────────────────────┐
    │  2. SOURCE RELIABILITY (30% weight)                                     │
    │     ├── Official (nitjsr.ac.in) → 1.0                                  │
    │     ├── Educational (.edu, Quora) → 0.7                                │
    │     └── Other sources → 0.5                                            │
    │     └── Average across all sources                                      │
    └─────────────────────────────────────────────────────────────────────────┘
              ↓
    ┌─────────────────────────────────────────────────────────────────────────┐
    │  3. ANSWER CONSISTENCY (35% weight)                                     │
    │     ├── Embed generated answer                                          │
    │     ├── Embed combined retrieved context                                │
    │     └── Calculate cosine similarity                                     │
    └─────────────────────────────────────────────────────────────────────────┘
              ↓
    ┌─────────────────────────────────────────────────────────────────────────┐
    │  4. OVERALL SCORE                                                       │
    │     = 0.35 × Retrieval + 0.30 × Source + 0.35 × Consistency           │
    └─────────────────────────────────────────────────────────────────────────┘
              ↓
    ┌─────────────────────────────────────────────────────────────────────────┐
    │  5. CONFIDENCE LEVEL MAPPING                                            │
    │     ├── 0.8-1.0   → Very High 🟢                                       │
    │     ├── 0.65-0.8  → High 🔵                                            │
    │     ├── 0.5-0.65  → Medium 🟡                                          │
    │     ├── 0.35-0.5  → Low 🟠                                             │
    │     └── <0.35     → Very Low 🔴                                        │
    └─────────────────────────────────────────────────────────────────────────┘
    
    ┌─────────────────────────────────────────────────────────────────────────┐
    │  PHASE 4: UI DISPLAY                                                    │
    └─────────────────────────────────────────────────────────────────────────┘
    
         Display Answer
              ↓
         ┌──────────────────────────────────────────────────────┐
         │  Trust Score Dashboard                               │
         │  ┌────────────────────────────────────────────────┐  │
         │  │  🎯 Trust Score: 0.87 (Very High)             │  │
         │  └────────────────────────────────────────────────┘  │
         │  ┌────────┬────────┬────────┬────────┐              │
         │  │Retrieval│Source  │Answer  │Sources│              │
         │  │  0.92  │  1.0   │  0.85  │   5   │              │
         │  └────────┴────────┴────────┴────────┘              │
         │  ████████████████████████████████████░░░░ 87%       │
         │                                                      │
         │  ℹ️ What does this mean? [Expandable]              │
         └──────────────────────────────────────────────────────┘
    
    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║  KEY DIFFERENCES: Pure LLM vs RAG                                         ║
    ╠═══════════════════════════════════════════════════════════════════════════╣
    ║                                                                           ║
    ║  PURE LLM                          RAG (Our Implementation)              ║
    ║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
    ║  ❌ Can hallucinate facts         ✅ Grounded in actual data             ║
    ║  ❌ No source attribution         ✅ Sources tracked & scored            ║
    ║  ❌ Static training cutoff        ✅ Uses latest scraped data            ║
    ║  ❌ No confidence metrics         ✅ Multi-factor trust scoring          ║
    ║  ❌ Black box                     ✅ Transparent retrieval               ║
    ║  ❌ General knowledge only        ✅ Domain-specific (NIT JSR)           ║
    ║                                                                           ║
    ╚═══════════════════════════════════════════════════════════════════════════╝
    
    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║  EXAMPLE FLOW                                                             ║
    ╚═══════════════════════════════════════════════════════════════════════════╝
    
    User: "What are the admission requirements for B.Tech?"
    
    1. Query embedded → [0.123, 0.456, ..., 0.789]
    
    2. Vector search finds:
       📄 Doc 1: "B.Tech admission criteria..." (similarity: 0.94)
       📄 Doc 2: "Entrance exam details..." (similarity: 0.89)
       📄 Doc 3: "Fee structure for B.Tech..." (similarity: 0.76)
       📄 Doc 4: "Important dates..." (similarity: 0.71)
       📄 Doc 5: "Eligibility requirements..." (similarity: 0.68)
    
    3. RAG prompt built:
       "Based on the following context [5 docs]...
        Question: What are admission requirements?
        Answer strictly from context..."
    
    4. LLM generates: "To get admission to B.Tech at NIT Jamshedpur..."
    
    5. Trust calculated:
       ├── Retrieval Quality: 0.88 (high similarity)
       ├── Source Reliability: 1.0 (nitjsr.ac.in)
       └── Answer Consistency: 0.82 (well-aligned)
       = Overall: 0.89 (Very High Confidence)
    
    6. Displayed with trust dashboard showing 89% confidence
    
    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║  BENEFITS ACHIEVED                                                        ║
    ╠═══════════════════════════════════════════════════════════════════════════╣
    ║  ✅ Factual Accuracy - No hallucinations                                  ║
    ║  ✅ Transparency - See what influenced the answer                         ║
    ║  ✅ Trust Metrics - Know reliability of each response                     ║
    ║  ✅ Source Quality - Weighted by official vs community sources           ║
    ║  ✅ Consistency Checks - Answer matches retrieved context                ║
    ║  ✅ Multi-dimensional Scoring - 4 independent factors                    ║
    ║  ✅ User Confidence - Clear indicators for decision-making               ║
    ╚═══════════════════════════════════════════════════════════════════════════╝
    """
    
    print(architecture)


if __name__ == "__main__":
    print_architecture()
