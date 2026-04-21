try:
    from langchain_openai import ChatOpenAI
except Exception:
    ChatOpenAI = None
import numpy as np
import re
import os
import json
from pathlib import Path

from data_paths import resolve_scraped_data_path
from config import Config
from local_qa_bot import LocalMistralQABot


_DISTANCE_INDEX = None


def _normalize_location_name(name):
    """Normalize location names for robust distance matching."""
    if not name:
        return ""
    cleaned = name.lower()
    cleaned = cleaned.replace("nit jamshedpur", "")
    cleaned = cleaned.replace("nit jsr", "")
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Keep canonical abbreviation variants aligned (AB-1, AB 1, ab1)
    cleaned = cleaned.replace("ab ", "ab")
    return cleaned


def _parse_distance_line(line):
    """Parse a line like '- A to B: 500 meters' into (A, B, distance_text)."""
    if not line or ":" not in line:
        return None

    left, right = line.split(":", 1)
    distance_text = right.strip().strip("-")
    left = left.strip().lstrip("-").strip()
    if not distance_text:
        return None

    # Pattern 1: Distance from A to B
    m_from = re.match(r"(?:distance\s+from\s+)(.+?)\s+to\s+(.+)$", left, flags=re.I)
    if m_from:
        src = m_from.group(1).strip()
        dst = m_from.group(2).strip()
        if src and dst:
            return src, dst, distance_text

    # Pattern 2: A to B
    m_to = re.match(r"(.+?)\s+to\s+(.+)$", left, flags=re.I)
    if m_to:
        src = m_to.group(1).strip()
        dst = m_to.group(2).strip()
        if src and dst:
            return src, dst, distance_text

    return None


def _load_distance_index():
    """Build and cache a distance index from local curated files."""
    global _DISTANCE_INDEX
    if _DISTANCE_INDEX is not None:
        return _DISTANCE_INDEX

    base_dir = os.path.dirname(__file__)
    files = [
        resolve_scraped_data_path("nit_jsr_distance_facts.json"),
        resolve_scraped_data_path("campus_distances.json"),
        resolve_scraped_data_path("distance_data.json"),
    ]

    pair_map = {}
    known_locations = {}

    for file_path in files:
        if not os.path.exists(file_path):
            continue
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            continue

        if isinstance(payload, dict):
            records = [payload]
        elif isinstance(payload, list):
            records = payload
        else:
            records = []

        for rec in records:
            if not isinstance(rec, dict):
                continue
            text = rec.get("text", "")
            source = rec.get("source", "curated_facts")
            if not text:
                continue

            for raw_line in text.splitlines():
                parsed = _parse_distance_line(raw_line.strip())
                if not parsed:
                    continue
                src, dst, distance_text = parsed

                src_norm = _normalize_location_name(src)
                dst_norm = _normalize_location_name(dst)
                if not src_norm or not dst_norm:
                    continue

                known_locations[src_norm] = src
                known_locations[dst_norm] = dst

                # Store as undirected pair for flexible query direction
                key = tuple(sorted([src_norm, dst_norm]))
                if key not in pair_map:
                    pair_map[key] = {
                        "from_display": src,
                        "to_display": dst,
                        "distance": distance_text,
                        "source": source,
                    }

    _DISTANCE_INDEX = {
        "pairs": pair_map,
        "locations": known_locations,
    }
    return _DISTANCE_INDEX


def _extract_distance_locations(question):
    """Extract source and destination locations from distance queries."""
    q = question.strip()

    # Normalize common shorthand/typo variants so extraction stays robust.
    q = re.sub(r"\b(?:dist|distance)\s+b\s+wtween\b", "distance between", q, flags=re.I)
    q = re.sub(r"\bb\s*[/\\-]\s*w\b", "between", q, flags=re.I)
    q = re.sub(r"\b(?:btw|btwn|betwn|betwen|btween|bwtween|bwtwn)\b", "between", q, flags=re.I)
    q = re.sub(r"\s+", " ", q).strip()

    def _clean_loc(text):
        loc = (text or "").strip()
        # Remove filler tokens often present in natural chat phrasing.
        loc = re.sub(r"^(?:from|to|between|the|about)\s+", "", loc, flags=re.I)
        loc = re.sub(r"\s+(?:in\s+campus|at\s+nit\s+jamshedpur|at\s+nit\s+jsr)$", "", loc, flags=re.I)
        loc = re.sub(r"\s+", " ", loc).strip(" .,-")
        return loc

    # Supports phrasing like: "distance between from X to Y" and "distance from X to Y".
    p1 = re.search(r"distance\s+(?:between\s+)?(?:from\s+)?(.+?)\s+to\s+(.+?)(?:\?|$)", q, flags=re.I)
    if p1:
        return _clean_loc(p1.group(1)), _clean_loc(p1.group(2))

    # Supports phrasing like: "distance between X and Y" and "distance between X to Y".
    p_between = re.search(r"distance\s+between\s+(.+?)\s+(?:and|&|to)\s+(.+?)(?:\?|$)", q, flags=re.I)
    if p_between:
        return _clean_loc(p_between.group(1)), _clean_loc(p_between.group(2))

    p2 = re.search(r"how\s+far\s+is\s+(.+?)\s+from\s+(.+?)(?:\?|$)", q, flags=re.I)
    if p2:
        return _clean_loc(p2.group(2)), _clean_loc(p2.group(1))

    p3 = re.search(r"(.+?)\s+to\s+(.+?)\s+distance(?:\?|$)", q, flags=re.I)
    if p3:
        return _clean_loc(p3.group(1)), _clean_loc(p3.group(2))

    # Broad fallback: any "from X to Y" fragment inside the question.
    p4 = re.search(r"from\s+(.+?)\s+to\s+(.+?)(?:\?|$)", q, flags=re.I)
    if p4:
        return _clean_loc(p4.group(1)), _clean_loc(p4.group(2))

    return None, None


def _resolve_location(raw_name, known_locations):
    """Resolve raw location string to nearest known location key."""
    norm = _normalize_location_name(raw_name)
    if not norm:
        return None

    # Canonical aliases used frequently in chat-style distance queries.
    alias_map = {
        "cc": "computer center",
        "computer centre": "computer center",
        "comp center": "computer center",
        "comp centre": "computer center",
        "cl": "central library",
        "lib": "central library",
        "admin block": "administrative block",
        "ab": "academic block 1",
        "ab1": "academic block 1",
        "ab 1": "academic block 1",
        "ab2": "academic block 2",
        "ab 2": "academic block 2",
        "ab3": "academic block 3",
        "ab 3": "academic block 3",
    }

    if norm in alias_map:
        alias_norm = _normalize_location_name(alias_map[norm])
        if alias_norm in known_locations:
            return alias_norm

    # Map hostel-letter shorthand to available hostel distance anchors.
    m_hostel_letter = re.search(r"\bhostel\s+([a-z])\b", norm)
    if m_hostel_letter:
        letter = m_hostel_letter.group(1).lower()
        girls_letters = {"a", "b", "c", "d"}
        boys_letters = {"e", "f", "g", "h", "i", "j", "k"}
        if letter in girls_letters:
            if "girls hostel" in known_locations:
                return "girls hostel"
        elif letter in boys_letters:
            if "shivalik hostel" in known_locations:
                return "shivalik hostel"
            # Secondary fallback if shivalik naming is absent in future data.
            if "boys hostel" in known_locations:
                return "boys hostel"

    if norm in known_locations:
        return norm

    # Fallback: substring containment matching
    candidates = []
    for known in known_locations:
        if norm in known or known in norm:
            candidates.append(known)

    if not candidates:
        return None

    # Prefer closest-length match
    return sorted(candidates, key=lambda x: abs(len(x) - len(norm)))[0]


def get_direct_distance_answer(question):
    """Return direct building-to-building distance answer if query format matches."""
    query_lower = question.lower()
    if "distance" not in query_lower and "how far" not in query_lower:
        return None

    src_raw, dst_raw = _extract_distance_locations(question)
    if not src_raw or not dst_raw:
        return None

    index = _load_distance_index()
    known_locations = index.get("locations", {})
    pairs = index.get("pairs", {})
    if not known_locations or not pairs:
        return None

    src_key = _resolve_location(src_raw, known_locations)
    dst_key = _resolve_location(dst_raw, known_locations)
    if not src_key or not dst_key:
        return None

    pair_key = tuple(sorted([src_key, dst_key]))
    match = pairs.get(pair_key)
    if not match:
        return None

    source = match.get("source", "curated_facts")
    is_official_like = source == "official_website"

    answer = (
        f"The approximate distance from {known_locations[src_key]} to {known_locations[dst_key]} "
        f"is {match.get('distance', 'not available')}."
    )

    trust_metrics = {
        "overall_score": 0.93,
        "semantic_relevance": 0.98,
        "source_reliability": 0.90 if is_official_like else 0.86,
        "content_quality": 0.90,
        "source_diversity": 0.60,
        "answer_consistency": 0.98,
        "confidence_level": "Very High",
        "num_sources": 1,
        "official_sources": 1 if is_official_like else 0,
        "source_breakdown": {
            "official": 1 if is_official_like else 0,
            "educational": 0,
            "community": 0,
            "other": 0 if is_official_like else 1,
        },
        "breakdown": "Direct distance lookup from local curated data",
    }

    return {
        "answer": answer,
        "context": [],
        "trust_score": trust_metrics["overall_score"],
        "trust_score_percentage": round(trust_metrics["overall_score"] * 100, 1),
        "confidence_level": trust_metrics["confidence_level"],
        "trust_metrics": trust_metrics,
    }


def clean_faculty_text(text):
    """Strip boilerplate navigation/footer from raw scraped faculty profile text."""
    if not text:
        return text
    # Remove breadcrumb: "Name Home / People / Faculty / Name / Preview Name"
    text = re.sub(
        r'^.*?Home\s*/\s*People\s*/\s*Faculty\s*/.*?/\s*Preview\s+',
        '', text, flags=re.DOTALL | re.IGNORECASE
    )
    # Remove footer starting from NIT address or Facebook links
    text = re.sub(
        r'National Institute of Technology Jamshedpur\s+Adityapur.*$',
        '', text, flags=re.DOTALL | re.IGNORECASE
    )
    text = re.sub(r'Facebook Link.*$', '', text, flags=re.DOTALL | re.IGNORECASE)
    # Replace section-tab labels with a clean separator
    text = re.sub(
        r'\s*Research Area\s+Teachings\s+Research Publications\s+Responsibilities\s+Thesis Supervised\s+Other Academic Achievements\s+Contact\s*',
        '\n\nResearch Areas: ',
        text, flags=re.IGNORECASE
    )
    return text.strip()


def calculate_semantic_relevance(question, docs, embeddings_model):
    """
    Calculate semantic similarity between question and retrieved documents
    Fast mode: Uses simple heuristics to avoid expensive API calls
    """
    try:
        # OPTIMIZATION: Skip expensive embeddings calculation for speed
        # Use fast heuristic-based relevance instead
        if not docs:
            return 0.0
        
        # Fast heuristic: keyword overlap and document count
        question_lower = question.lower()
        question_words = set(re.findall(r'\b\w{4,}\b', question_lower))
        
        relevance_scores = []
        for doc in docs[:5]:  # Only check top 5 docs for speed
            doc_lower = doc.page_content.lower()
            doc_words = set(re.findall(r'\b\w{4,}\b', doc_lower))
            
            # Calculate word overlap
            if question_words:
                overlap = len(question_words & doc_words) / len(question_words)
                relevance_scores.append(overlap)
        
        base_score = np.mean(relevance_scores) if relevance_scores else 0.5
        
        # Bonus for having multiple relevant documents
        doc_count_bonus = min(0.2, len(docs) * 0.03)
        
        # Bonus for substantial content
        avg_length = np.mean([len(doc.page_content) for doc in docs])
        length_bonus = 0.1 if avg_length > 300 else 0.05 if avg_length > 150 else 0.0
        
        return min(1.0, base_score + doc_count_bonus + length_bonus)
        
    except Exception as e:
        # Fallback to neutral score
        return 0.7


def calculate_content_quality(docs):
    """
    Assess quality of retrieved content based on length, structure, and completeness
    """
    if not docs:
        return 0.0
    
    quality_scores = []
    for doc in docs:
        content = doc.page_content
        score = 0.0
        
        # Length indicator (optimal range 200-2000 chars)
        length = len(content)
        if 200 <= length <= 2000:
            score += 0.4
        elif 100 <= length < 200 or 2000 < length <= 3000:
            score += 0.25
        elif length > 100:
            score += 0.15
        
        # Structure indicators (headings, paragraphs, lists)
        if re.search(r'\n\n', content):  # Multiple paragraphs
            score += 0.15
        if re.search(r'(?:^|\n)[A-Z][^.!?\n]{10,}(?:\n|$)', content):  # Likely headings
            score += 0.15
        if re.search(r'(?:•|\*|-|\d+\.)\s+', content):  # Lists
            score += 0.1
        
        # Information density (keywords, specific terms)
        if re.search(r'\b(?:email|contact|phone|address)\b', content, re.I):
            score += 0.1
        if re.search(r'\b(?:professor|department|research|phd|degree)\b', content, re.I):
            score += 0.1
        
        quality_scores.append(min(score, 1.0))
    
    return np.mean(quality_scores)


def calculate_source_diversity(docs):
    """
    Calculate diversity of sources to ensure comprehensive coverage
    """
    if not docs:
        return 0.0
    
    unique_sources = set()
    for doc in docs:
        url = doc.metadata.get('url', '')
        # Extract domain/subdomain as source identifier
        domain_match = re.search(r'(?:https?://)?([^/]+)', url)
        if domain_match:
            unique_sources.add(domain_match.group(1))
    
    # More unique sources = better, but diminishing returns
    diversity_score = min(1.0, len(unique_sources) / 5.0)
    return diversity_score


def calculate_answer_consistency(answer, docs):
    """
    Check if generated answer is well-grounded in retrieved context
    Helps detect hallucinations or unsupported claims
    OPTIMIZED: Fast word-overlap checking
    """
    if not answer or not docs:
        return 0.5
    
    try:
        # Combine document content (limit for speed)
        context_text = " ".join([doc.page_content[:1500] for doc in docs[:5]]).lower()
        answer_lower = answer.lower()
        
        # Fast check: extract key words from answer
        answer_words = set(re.findall(r'\b\w{4,}\b', answer_lower))
        context_words = set(re.findall(r'\b\w{4,}\b', context_text))
        
        if not answer_words:
            return 0.5
        
        # Calculate word overlap ratio
        overlap = len(answer_words & context_words) / len(answer_words)
        
        # High overlap = well-grounded answer
        # Boost score slightly if overlap is good
        if overlap >= 0.7:
            return min(1.0, overlap + 0.1)
        elif overlap >= 0.5:
            return overlap
        else:
            # Low overlap might indicate hallucination
            return max(0.3, overlap)
            
    except Exception:
        return 0.6  # Neutral score if consistency check fails


def calculate_query_coverage(question, docs):
    """
    Measure how much of the user's key intent is covered by retrieved context.
    """
    if not question or not docs:
        return 0.0

    question_tokens = set(re.findall(r'\b[a-zA-Z][a-zA-Z0-9]{3,}\b', question.lower()))
    stop_terms = {
        "what", "when", "where", "which", "who", "whom", "whose", "how",
        "about", "there", "their", "from", "with", "this", "that", "these",
        "those", "have", "has", "had", "does", "did", "been", "into", "your",
        "please", "tell", "give", "information", "details", "nit", "jamshedpur"
    }
    query_terms = {t for t in question_tokens if t not in stop_terms}
    if not query_terms:
        return 0.7

    context_text = " ".join([doc.page_content[:1800].lower() for doc in docs[:7]])
    covered = sum(1 for term in query_terms if term in context_text)
    return min(1.0, covered / len(query_terms))


def calculate_source_consensus(docs):
    """
    Estimate agreement across retrieved documents using lightweight token overlap.
    """
    if not docs or len(docs) == 1:
        return 0.7

    token_sets = []
    for doc in docs[:6]:
        tokens = set(re.findall(r'\b[a-zA-Z][a-zA-Z0-9]{4,}\b', doc.page_content.lower()))
        token_sets.append(tokens)

    overlaps = []
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            union = token_sets[i] | token_sets[j]
            if not union:
                continue
            overlap = len(token_sets[i] & token_sets[j]) / len(union)
            overlaps.append(overlap)

    if not overlaps:
        return 0.5

    avg_overlap = float(np.mean(overlaps))
    # Overlap tends to be naturally low for long text; scale to useful confidence range.
    return min(1.0, max(0.0, avg_overlap * 3.2))


def calculate_claim_support(answer, docs):
    """
    Estimate factual support for answer claims using lightweight lexical grounding.
    Treats each sentence as a claim and checks if key tokens appear in context.
    """
    if not answer or not docs:
        return 0.5

    context_text = " ".join([doc.page_content[:2000].lower() for doc in docs[:7]])
    if not context_text.strip():
        return 0.5

    sentences = [s.strip() for s in re.split(r'[.!?]+', answer) if len(s.strip()) >= 20]
    if not sentences:
        return 0.6

    stop_terms = {
        "this", "that", "these", "those", "there", "their", "with", "from", "about",
        "into", "have", "has", "been", "were", "will", "would", "could", "should",
        "where", "when", "which", "what", "whom", "whose", "such", "than", "then",
        "also", "very", "more", "most", "many", "some", "information", "details"
    }

    claim_scores = []
    for sentence in sentences[:10]:
        tokens = set(re.findall(r'\b[a-zA-Z][a-zA-Z0-9]{3,}\b', sentence.lower()))
        key_tokens = {t for t in tokens if t not in stop_terms}
        if not key_tokens:
            continue

        matched = sum(1 for token in key_tokens if token in context_text)
        support = matched / len(key_tokens)

        # Numeric statements need stronger support to reduce overconfident counts/dates.
        if re.search(r'\b\d+(?:\.\d+)?\b', sentence):
            support = max(0.0, support - 0.05)

        claim_scores.append(max(0.0, min(1.0, support)))

    if not claim_scores:
        return 0.55

    return float(np.mean(claim_scores))


def calculate_evidence_sufficiency(docs, answer):
    """
    Measure whether available context is sufficient for confident answering.
    Combines doc count, coverage length, and answer-to-context proportion.
    """
    if not docs:
        return 0.0

    total_context_chars = sum(len(doc.page_content or "") for doc in docs[:8])
    answer_len = len(answer or "")

    # Evidence quantity from number of docs and total context available.
    doc_factor = min(1.0, len(docs) / 6.0)
    context_factor = min(1.0, total_context_chars / 7000.0)

    # Penalize long answers generated from very small evidence pools.
    if answer_len <= 0:
        ratio_factor = 0.7
    else:
        ratio = total_context_chars / max(1, answer_len)
        ratio_factor = min(1.0, ratio / 10.0)

    return float(max(0.0, min(1.0, 0.35 * doc_factor + 0.40 * context_factor + 0.25 * ratio_factor)))


def _calibrate_confidence(overall_score, official_count, source_reliability, answer_consistency, claim_support, evidence_sufficiency):
    """
    Post-score calibration that prevents overconfidence under weak grounding.
    """
    calibrated = float(overall_score)

    # Hard safety caps for weak support.
    if claim_support < 0.38:
        calibrated = min(calibrated, 0.50)
    if evidence_sufficiency < 0.35:
        calibrated = min(calibrated, 0.52)
    if answer_consistency < 0.42:
        calibrated = min(calibrated, 0.54)

    # Soft adjustments with stronger preference for official NIT JSR evidence.
    if official_count == 0:
        calibrated *= 0.90
        calibrated = min(calibrated, 0.64)
    elif official_count == 1:
        calibrated *= 0.97

    if official_count == 0 and source_reliability < 0.70:
        calibrated *= 0.95
    if claim_support >= 0.75 and evidence_sufficiency >= 0.65 and answer_consistency >= 0.70:
        calibrated = min(1.0, calibrated * 1.03)

    return float(max(0.0, min(1.0, calibrated)))


def is_high_stakes_query(question):
    """
    Detect policy-sensitive queries where we should be more conservative.
    """
    if not question:
        return False
    q = question.lower()
    risk_terms = [
        "admission", "eligibility", "cutoff", "fees", "fee", "placement", "salary",
        "scholarship", "deadline", "last date", "hostel", "rules", "policy", "ranking"
    ]
    return any(term in q for term in risk_terms)


def is_placement_query(question):
    """Detect placement-focused queries for routing/retrieval calibration."""
    if not question:
        return False
    q = question.lower()
    placement_terms = [
        "placement", "placements", "ctc", "package", "salary", "recruiter",
        "recruiters", "job", "internship", "internships", "ppo", "training and placement"
    ]
    return any(term in q for term in placement_terms)


def is_admission_or_fee_query(question):
    """Detect admission/eligibility/fee-focused queries for routing calibration."""
    if not question:
        return False
    q = question.lower()
    terms = [
        "admission", "admissions", "eligibility", "criteria", "josaa", "ccmt",
        "jee", "gate", "counselling", "counseling", "mca", "mtech", "btech", "phd",
        "fee", "fees", "tuition", "hostel fee", "fee structure", "waiver", "scholarship"
    ]
    return any(term in q for term in terms)


def calculate_fast_trust_score(docs, question, answer=None, embeddings_model=None):
    """
    Enhanced trust scoring with multi-dimensional analysis:
    - Semantic relevance between query and documents
    - Source reliability with heavy preference for official NIT Jamshedpur sources  
    - Content quality assessment
    - Source diversity
    - Answer consistency (grounding in context)
    """
    if not docs:
        return {
            "overall_score": 0.0,
            "semantic_relevance": 0.0,
            "source_reliability": 0.0,
            "content_quality": 0.0,
            "source_diversity": 0.0,
            "answer_consistency": 0.0,
            "query_coverage": 0.0,
            "source_consensus": 0.0,
            "claim_support": 0.0,
            "evidence_sufficiency": 0.0,
            "confidence_level": "Very Low",
            "num_sources": 0,
            "official_sources": 0,
            "breakdown": "No documents retrieved"
        }
    
    # 1. Semantic Relevance (25% weight) - how well docs match the query
    if embeddings_model:
        semantic_relevance = calculate_semantic_relevance(question, docs, embeddings_model)
    else:
        # Fallback: simpler relevance based on document count and length
        semantic_relevance = min(1.0, len(docs) / 5.0)
        avg_length = np.mean([len(doc.page_content) for doc in docs])
        if avg_length > 200:
            semantic_relevance = min(1.0, semantic_relevance * 1.1)
    
    # 2. Source Reliability - very strong preference for official NIT JSR sources
    source_scores = []
    official_count = 0
    strict_official_count = 0
    source_categories = {
        'official': 0,
        'educational': 0,
        'community': 0,
        'other': 0
    }
    
    for doc in docs:
        url = doc.metadata.get('url', '').lower()
        # Official NIT Jamshedpur website - HIGHEST priority
        if 'nitjsr.ac.in' in url:
            source_scores.append(1.0)
            official_count += 1
            strict_official_count += 1
            source_categories['official'] += 1
        # Other NIT Jamshedpur references
        elif 'nit' in url and 'jamshedpur' in url:
            source_scores.append(0.85)
            official_count += 1
            source_categories['official'] += 1
        # General educational/academic sources
        elif '.edu' in url or '.ac.in' in url or 'edu' in url:
            source_scores.append(0.75)
            source_categories['educational'] += 1
        # Reputable community sources
        elif 'quora' in url or 'stackoverflow' in url or 'reddit' in url:
            source_scores.append(0.50)
            source_categories['community'] += 1
        # Wikipedia and reference sites
        elif 'wikipedia' in url or 'wiki' in url:
            source_scores.append(0.65)
            source_categories['educational'] += 1
        # Other sources - LOWEST priority
        else:
            source_scores.append(0.35)
            source_categories['other'] += 1
    
    source_reliability = np.mean(source_scores) if source_scores else 0.35
    
    # Significant bonus for official sources, with extra credit for strict nitjsr.ac.in links.
    official_bonus = min(0.24, official_count * 0.06 + strict_official_count * 0.03)
    source_reliability = min(1.0, source_reliability + official_bonus)

    # Strong penalty if no official sources are present at all.
    if official_count == 0:
        source_reliability = min(source_reliability, 0.62)
    
    # 3. Content Quality (15% weight) - assess completeness and structure
    content_quality = calculate_content_quality(docs)
    
    # 4. Source Diversity (10% weight) - ensure broad coverage
    source_diversity = calculate_source_diversity(docs)
    
    # 5. Answer Consistency (15% weight) - check answer is grounded in context
    if answer:
        answer_consistency = calculate_answer_consistency(answer, docs)
    else:
        answer_consistency = 0.7  # Neutral if no answer provided yet

    # 6. Additional robustness signals
    query_coverage = calculate_query_coverage(question, docs)
    source_consensus = calculate_source_consensus(docs)
    claim_support = calculate_claim_support(answer, docs) if answer else 0.6
    evidence_sufficiency = calculate_evidence_sufficiency(docs, answer)
    
    # 7. Calculate Overall Score with weighted components
    overall_score = (
        0.16 * semantic_relevance +      # How well docs match query
        0.33 * source_reliability +      # Strong preference for official sources
        0.10 * content_quality +         # Completeness of information
        0.07 * source_diversity +        # Breadth of coverage
        0.14 * answer_consistency +      # Answer grounded in context
        0.08 * query_coverage +          # Intent term coverage in context
        0.06 * source_consensus +        # Agreement between sources
        0.06 * claim_support +           # Per-claim support in context
        0.04 * evidence_sufficiency      # Enough evidence for answer depth
    )
    
    # Boost for having multiple official sources
    if official_count >= 3:
        overall_score = min(1.0, overall_score * 1.08)
    elif official_count >= 2:
        overall_score = min(1.0, overall_score * 1.05)

    # Extra boost for multiple strict official domain hits.
    if strict_official_count >= 2:
        overall_score = min(1.0, overall_score * 1.04)

    # Conservative calibration: weak evidence should cap confidence even with good source labels.
    if answer_consistency < 0.45:
        overall_score = min(overall_score, 0.55)
    if semantic_relevance < 0.35:
        overall_score = min(overall_score, 0.50)
    if query_coverage < 0.40:
        overall_score = min(overall_score, 0.52)
    if source_reliability < 0.45:
        overall_score = min(overall_score, 0.56)

    # High-stakes questions demand stronger evidence from official sources.
    if is_high_stakes_query(question) and strict_official_count == 0:
        overall_score *= 0.82

    # General penalty when strict official domain is missing.
    if strict_official_count == 0:
        overall_score *= 0.93

    # Final calibration to avoid overconfident scores under sparse evidence.
    overall_score = _calibrate_confidence(
        overall_score=overall_score,
        official_count=official_count,
        source_reliability=source_reliability,
        answer_consistency=answer_consistency,
        claim_support=claim_support,
        evidence_sufficiency=evidence_sufficiency,
    )
    
    # 8. Determine Confidence Level
    if overall_score >= 0.85:
        confidence_level = "Very High"
    elif overall_score >= 0.70:
        confidence_level = "High"
    elif overall_score >= 0.55:
        confidence_level = "Medium"
    elif overall_score >= 0.40:
        confidence_level = "Low"
    else:
        confidence_level = "Very Low"
    
    # 9. Generate detailed breakdown
    breakdown = (
        f"Official: {source_categories['official']}, "
        f"OfficialDomain: {strict_official_count}, "
        f"Edu: {source_categories['educational']}, "
        f"Community: {source_categories['community']}, "
        f"Other: {source_categories['other']}, "
        f"Coverage: {query_coverage:.2f}, Consensus: {source_consensus:.2f}, "
        f"ClaimSupport: {claim_support:.2f}, Evidence: {evidence_sufficiency:.2f}"
    )
    
    return {
        "overall_score": round(overall_score, 3),
            "overall_score_percentage": round(overall_score * 100, 1),
        "semantic_relevance": round(semantic_relevance, 3),
        "source_reliability": round(source_reliability, 3),
        "content_quality": round(content_quality, 3),
        "source_diversity": round(source_diversity, 3),
        "answer_consistency": round(answer_consistency, 3),
        "query_coverage": round(query_coverage, 3),
        "source_consensus": round(source_consensus, 3),
        "claim_support": round(claim_support, 3),
        "evidence_sufficiency": round(evidence_sufficiency, 3),
        "confidence_level": confidence_level,
        "num_sources": len(docs),
        "official_sources": official_count,
        "source_breakdown": source_categories,
        "breakdown": breakdown
    }

def _compute_enhanced_ranking_score(doc, question, source_priority):
    """
    Compute multi-factor re-ranking score for each document.
    Combines:
    1. Source authority (official > edu > community > other)
    2. Content quality (length, structure)
    3. Query relevance (keyword overlap)
    """
    url = doc.metadata.get('url', '').lower()
    content = doc.page_content.lower()
    question_lower = question.lower()
    
    # 1. Source Priority Score (0-3)
    source_score = source_priority.get(url, 0)
    
    # 2. Content Quality Score (0-2)
    # Prefer longer, more structured content
    content_length_score = min(2.0, len(doc.page_content) / 1000)
    
    # 3. Query Relevance Score (0-2)
    # Count keyword matches
    question_tokens = set(question_lower.split())
    content_tokens = set(content.split())
    keyword_overlap = len(question_tokens & content_tokens) / max(1, len(question_tokens))
    relevance_score = min(2.0, keyword_overlap * 4)
    
    # 4. Structural signals (0-1)
    # Penalize very short snippets, reward structured content
    structural_score = 1.0 if len(doc.page_content) > 300 else 0.3
    
    # Combined score (weighted)
    total_score = (
        source_score * 0.5 +      # 50% weight on source authority
        relevance_score * 0.3 +    # 30% weight on query relevance
        content_length_score * 0.15 + # 15% weight on content quality
        structural_score * 0.05    # 5% weight on structure
    )

    # Placement-aware boosting improves precision for package/recruiter queries.
    if is_placement_query(question):
        placement_url_markers = [
            "students/placements",
            "placement_stats",
            "our_recruiters",
            "top_recruiter",
            "placement_procedure",
            "placement_brochure",
            "summer_internship",
            "training_and_placement",
            "placement",
        ]
        if any(marker in url for marker in placement_url_markers):
            total_score += 1.25

        placement_content_markers = [
            "placement", "package", "ctc", "recruiter", "recruiters",
            "internship", "training and placement"
        ]
        marker_hits = sum(1 for marker in placement_content_markers if marker in content)
        total_score += min(0.75, marker_hits * 0.12)

    if is_admission_or_fee_query(question):
        admissions_url_markers = [
            "/academic/admissions",
            "/academic/fee_structure",
            "academic/admissions",
            "academic/fee_structure",
            "admission",
            "fee",
        ]
        if any(marker in url for marker in admissions_url_markers):
            total_score += 1.20

        admissions_content_markers = [
            "admission", "eligibility", "jee", "josaa", "ccmt", "gate",
            "fee", "fees", "tuition", "hostel fee", "fee structure", "scholarship", "waiver"
        ]
        marker_hits = sum(1 for marker in admissions_content_markers if marker in content)
        total_score += min(0.70, marker_hits * 0.10)
    
    return total_score


def rerank_docs_by_source(docs, question=""):
    """
    ENHANCED re-ranking with multi-factor scoring.
    Prioritizes: official sources > educational > community > others
    """
    # Build source priority map
    source_priority_map = {}
    for doc in docs:
        url = doc.metadata.get('url', '').lower()
        if 'nitjsr.ac.in' in url or ('nit' in url and 'jamshedpur' in url):
            source_priority_map[url] = 3  # Official
        elif '.edu' in url or '.ac.in' in url:
            source_priority_map[url] = 2  # Educational
        elif 'quora' in url or 'reddit' in url:
            source_priority_map[url] = 1  # Community
        else:
            source_priority_map[url] = 0.5  # Other
    
    # Score and sort all documents
    scored_docs = []
    for doc in docs:
        url = doc.metadata.get('url', '').lower()
        score = _compute_enhanced_ranking_score(doc, question, source_priority_map)
        scored_docs.append((score, doc))
    
    # Sort by score descending (highest first)
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    
    # Return sorted documents
    reranked = [doc for score, doc in scored_docs]
    
    # Remove near-duplicates to avoid redundancy
    final_docs = []
    seen_content_hashes = set()
    for doc in reranked:
        # Simple hash of first 200 chars to detect duplicates
        content_hash = hash(doc.page_content[:200])
        if content_hash not in seen_content_hashes:
            final_docs.append(doc)
            seen_content_hashes.add(content_hash)
    
    return final_docs


def rerank_docs_by_source_legacy(docs):
    """
    LEGACY re-ranking with multi-factor scoring.
    Prioritizes: official sources > educational > community > others
    """
    official_docs = []
    edu_docs = []
    community_docs = []
    other_docs = []
    
    for doc in docs:
        url = doc.metadata.get('url', '').lower()
        if 'nitjsr.ac.in' in url:
            official_docs.append(doc)
        elif 'nit' in url and 'jamshedpur' in url:
            official_docs.append(doc)
        elif '.edu' in url or '.ac.in' in url:
            edu_docs.append(doc)
        elif 'quora' in url:
            community_docs.append(doc)
        else:
            other_docs.append(doc)
    
    # Prioritize official sources first
    return official_docs + edu_docs + community_docs + other_docs

def create_qa_bot(vectordb):
    # OPTIMIZATION: Skip embeddings model initialization for speed
    # Trust scoring will use fast heuristics instead
    embeddings_model = None  # Set to None to skip expensive embedding calculations
    
    # Use simple similarity search for speed
    retriever = vectordb.as_retriever(
        search_type="similarity",  # Fast search type
        search_kwargs={
            "k": 10  # Increased to 10 for better context coverage
        }
    )

    use_local_model = (Config.MODEL_TYPE == "local") or (not Config.OPENAI_API_KEY) or (ChatOpenAI is None)

    llm = None
    local_bot = None
    if use_local_model:
        if Config.LOCAL_ADAPTER_PATH:
            adapter_path = Config.LOCAL_ADAPTER_PATH
        else:
            adapter_candidates = sorted(
                Path(__file__).resolve().parent.glob("mistral_lora_checkpoint*"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            selected = None
            for candidate in adapter_candidates:
                if (candidate / "adapter_model.safetensors").exists() or (candidate / "adapter_model.bin").exists():
                    selected = candidate
                    break
            if selected is None:
                selected = Path(__file__).resolve().parent / "mistral_lora_checkpoint_fresh"
            adapter_path = str(selected.resolve())
        print(f"Using local QA model (adapter: {adapter_path})")
        local_bot = LocalMistralQABot(adapter_path=adapter_path)
    else:
        llm = ChatOpenAI(
            model=Config.OPENAI_MODEL,
            temperature=Config.OPENAI_TEMPERATURE,
            max_tokens=Config.OPENAI_MAX_TOKENS,
        )

    MIN_TRUST_TO_ANSWER = float(os.getenv("MIN_TRUST_TO_ANSWER", "0.65"))
    HIGH_STAKES_MIN_TRUST_TO_ANSWER = float(os.getenv("HIGH_STAKES_MIN_TRUST_TO_ANSWER", "0.78"))
    PLACEMENT_MIN_TRUST_TO_ANSWER = float(os.getenv("PLACEMENT_MIN_TRUST_TO_ANSWER", "0.54"))
    ADMISSION_FEE_MIN_TRUST_TO_ANSWER = float(os.getenv("ADMISSION_FEE_MIN_TRUST_TO_ANSWER", "0.50"))

    def qa_chain(question):
        # Fast path for building-to-building distance queries
        direct_distance_response = get_direct_distance_answer(question)
        if direct_distance_response is not None:
            return direct_distance_response

        # 1) Retrieve documents (RAG)
        docs = retriever.invoke(question)
        if is_placement_query(question):
            # Expand placement intent retrieval so stats/recruiter pages are less likely to be missed.
            placement_expanded_query = (
                f"{question} NIT Jamshedpur placements package CTC recruiters "
                f"placement statistics training and placement"
            )
            try:
                docs += retriever.invoke(placement_expanded_query)
            except Exception:
                pass
        if is_admission_or_fee_query(question):
            admission_expanded_query = (
                f"{question} NIT Jamshedpur admissions eligibility criteria JEE JoSAA CCMT "
                f"fee structure tuition hostel fee scholarship waiver"
            )
            try:
                docs += retriever.invoke(admission_expanded_query)
            except Exception:
                pass
        
        # 2) ENHANCED Re-ranking: query-aware + source priority + deduplication
        docs = rerank_docs_by_source(docs, question)

        if not docs:
            trust_metrics = calculate_fast_trust_score([], question, None, embeddings_model)
            return {
                "answer": "I don't have enough information to answer this question about NIT Jamshedpur. Please try rephrasing or ask a different question.",
                "context": [],
                "trust_score": 0.0,
                "trust_score_percentage": 0.0,
                "confidence_level": "Very Low",
                "trust_metrics": trust_metrics
            }

        # 3) SMART CONTEXT BUILD: Adaptive relevance filtering
        # Keep only most relevant content, avoid information overload
        context_parts = []
        max_context_length = 6000  # Limit total context to avoid token bloat
        current_length = 0
        
        for i, doc in enumerate(docs[:8], 1):  # Use top 8 (was 10) - enhanced re-ranking is more accurate
            source_url = doc.metadata.get('url', 'Unknown source')
            cleaned_content = clean_faculty_text(doc.page_content)
            
            # Adaptive truncation: longer if relevant, shorter if less relevant
            # Start with 1200 chars, reduce if low relevancy signal
            doc_length = min(1200, len(cleaned_content))
            truncated_content = cleaned_content[:doc_length]
            
            # Extract domain for metadata
            source_domain = source_url.split('/')[2] if '://' in source_url else 'Unknown'
            
            # Smart source labeling
            if 'nitjsr.ac.in' in source_url.lower():
                source_label = f"[OFFICIAL {i}] (NIT JSR)"
                is_official = True
            else:
                source_label = f"[Source {i}] ({source_domain})"
                is_official = False
            
            # Format with clear structure
            formatted_doc = f"{source_label}\n{'-'*40}\n{truncated_content}"
            content_to_add = formatted_doc + "\n"
            
            # Break if exceeding max context
            if current_length + len(content_to_add) > max_context_length:
                break
            
            context_parts.append(formatted_doc)
            current_length += len(content_to_add)
        
        context = "\n\n".join(context_parts)
        
        # If context is still too short, it suggests poor retrieval
        if len(context) < 500:
            # Fallback: try broader retrieval
            docs = retriever.invoke(question)
            docs = rerank_docs_by_source(docs, question)
            context_parts = []
            for i, doc in enumerate(docs[:5], 1):
                cleaned = clean_faculty_text(doc.page_content)[:1000]
                context_parts.append(f"[Source {i}]\n{cleaned}")
            context = "\n\n".join(context_parts)

        # 4) OPTIMIZED PROMPT: Direct extraction + verification (shorter = more focused)
        prompt = f"""You are a factual NIT Jamshedpur assistant answering based on provided sources.

QUESTION: {question}

CONTEXT SOURCES:
{context}

INSTRUCTIONS:
1. Answer directly from the context above ONLY
2. If the answer is NOT in the context, respond: "This information is not available in the provided sources"
3. Cite the source ([OFFICIAL N] or [Source N]) that supports your answer
4. Keep answer concise and factual - no external knowledge
5. If multiple sources agree, mention it (e.g., "According to multiple sources...")
6. For faculty queries where multiple professors have the same name, use department cues in the question/context to choose the correct person
7. If the faculty name is ambiguous and no department cue is present, ask a brief clarification instead of guessing

ANSWER:"""

        # 5) Generate answer using gpt-4o with low temperature for accuracy
        local_match_confidence = 0.0
        if local_bot is not None:
            answer = local_bot.answer_question(question, context).strip()
            local_match_confidence = float(getattr(local_bot, "last_match_confidence", 0.0) or 0.0)
        else:
            result = llm.invoke(prompt)
            answer = result.content.strip()
        
        # 6) Calculate comprehensive trust score with all dimensions
        trust_metrics = calculate_fast_trust_score(
            docs=docs,
            question=question,
            answer=answer,
            embeddings_model=None  # Use fast heuristics instead of embeddings
        )

        # When local semantic matcher is very confident, honor that signal.
        if local_match_confidence > trust_metrics.get("overall_score", 0.0):
            trust_metrics["overall_score"] = local_match_confidence
            trust_metrics["overall_score_percentage"] = round(local_match_confidence * 100, 1)
            if local_match_confidence >= 0.90:
                trust_metrics["confidence_level"] = "Very High"
            elif local_match_confidence >= 0.75:
                trust_metrics["confidence_level"] = "High"

        overall_score = trust_metrics.get("overall_score", 0.0)

        if is_placement_query(question):
            required_trust = PLACEMENT_MIN_TRUST_TO_ANSWER
        elif is_admission_or_fee_query(question):
            required_trust = ADMISSION_FEE_MIN_TRUST_TO_ANSWER
        else:
            required_trust = HIGH_STAKES_MIN_TRUST_TO_ANSWER if is_high_stakes_query(question) else MIN_TRUST_TO_ANSWER

        # Confidence fallback: abstain or ask clarification for low-trust generations.
        if overall_score < required_trust:
            if is_placement_query(question):
                abstain_answer = (
                    "I am not confident enough to provide a reliable placement answer from the current sources. "
                    "Please include specific details like branch, batch year, metric (highest/average package, CTC, recruiter list, or placement percentage)."
                )
            elif is_admission_or_fee_query(question):
                abstain_answer = (
                    "I am not confident enough to provide a reliable admissions/fees answer from the current sources. "
                    "Please include specific details like program (B.Tech/M.Tech/MCA/PhD), admission route (JEE/JoSAA/CCMT/GATE), and metric (eligibility, fee type, or year)."
                )
            else:
                abstain_answer = (
                    "I am not confident enough to provide a reliable answer from the current sources. "
                    "Please share a more specific query (program, year, department, or full faculty name) "
                    "and I will answer with stronger evidence."
                )
            return {
                "answer": abstain_answer,
                "context": docs,
                "trust_score": overall_score,
                "trust_score_percentage": trust_metrics.get("overall_score_percentage", round(overall_score * 100, 1)),
                "confidence_level": "Low",
                "trust_metrics": trust_metrics,
            }

        return {
            "answer": answer,
            "context": docs,
            "trust_score": trust_metrics["overall_score"],
            "trust_score_percentage": trust_metrics.get("overall_score_percentage", round(trust_metrics["overall_score"] * 100, 1)),
            "confidence_level": trust_metrics["confidence_level"],
            "trust_metrics": trust_metrics
        }

    return qa_chain
